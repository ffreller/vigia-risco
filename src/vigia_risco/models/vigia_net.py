"""VigIA-Net: Cross-Resolution & Terrain-Gated Siamese SAM 2.1 Hiera-Small Change Detector."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from vigia_risco.models.lora import inject_lora_into_backbone
from vigia_risco.models.sima_adapter import SIMAAdapter
from vigia_risco.models.tl_cmg_gate import TLCMGGate


class CBERSHighFreqStem(nn.Module):
    """Extracts 2.5 m (512->256->128) high-frequency roof & slope-cut texture features from CBERS-4A WPM."""

    def __init__(self, in_channels: int = 4, mid_channels: int = 48, out_channels: int = 96) -> None:
        super().__init__()
        # 512x512 -> 256x256 (stride 2)
        self.stage_half = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, mid_channels),
            nn.GELU(),
        )
        # 256x256 -> 128x128 (stride 4, exact 10m alignment)
        self.stage_quarter = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, cbers_4ch: torch.Tensor, avail_flag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode CBERS-4A WPM (B, 4, 512, 512), zero-gated per sample by avail_flag (B,)."""
        mask = avail_flag.view(-1, 1, 1, 1).to(dtype=cbers_4ch.dtype)
        f_256 = self.stage_half(cbers_4ch) * mask
        f_128 = self.stage_quarter(f_256) * mask
        return f_256, f_128


class BiTemporalDifferenceBlock(nn.Module):
    """Multi-scale bi-temporal comparison combining |F2 - F1|, cosine dissimilarity, and context."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # Concatenates: F1 (C), F2 (C), |F2 - F1| (C), 1 - cos(F1, F2) (1) -> 3C + 1
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels * 3 + 1, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(f2 - f1)
        cos_dis = 1.0 - F.cosine_similarity(f1, f2, dim=1, eps=1e-6).unsqueeze(1)
        return self.proj(torch.cat([f1, f2, diff, cos_dis], dim=1))


class VigIANet(nn.Module):
    """Siamese SAM 2.1 Hiera-Small + Rank-16 LoRA + SIMA + TL-CMG + CBERS-4A 2.5m Dual-Res Fusion."""

    def __init__(
        self,
        backbone_name: str = "sam2_hiera_small",
        pretrained_backbone: bool = True,
        num_classes: int = 4,
        s2_in_channels: int = 14,
        cbers_in_channels: int = 4,
        s1_in_channels: int = 3,
        meta_channels: int = 5,
        decoder_channels: int = 128,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        s2_rgb_only: bool = False,
        use_sima: bool = True,
        use_s1: bool = True,
        use_tl_cmg: bool = True,
        use_cbers: bool = True,
        use_distill: bool = True,
    ) -> None:
        super().__init__()
        self.use_s1 = use_s1
        self.use_cbers = use_cbers
        self.use_distill = use_distill

        # 1. SIMA 14-channel multispectral & physical-index adapter
        self.sima = SIMAAdapter(
            in_channels=s2_in_channels,
            bypass_channels=64,
            rgb_only=s2_rgb_only,
            use_sima=use_sima,
        )

        # 2. Frozen SAM 2.1 Hiera-Small pyramid ([96, 192, 384, 768] @ [128, 64, 32, 16]) + Rank-16 LoRA
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained_backbone,
            features_only=True,
        )
        self.num_lora_layers = inject_lora_into_backbone(
            self.backbone,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_substrings=("qkv", "proj"),
        )
        feat_chs = self.backbone.feature_info.channels()  # [96, 192, 384, 768]
        c0, c1, c2, c3 = feat_chs[0], feat_chs[1], feat_chs[2], feat_chs[3]

        # Fuse Stage-0 (96 ch @ 128x128) with SIMA SWIR/Red-Edge bypass (64 ch @ 128x128)
        self.stage0_spectral_fuse = nn.Sequential(
            nn.Conv2d(c0 + 64, c0, kernel_size=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.GELU(),
        )

        # 3. TL-CMG Physics-informed Terrain & Layover SAR Gate @ 128x128 (10m exact grid)
        if self.use_s1:
            self.tl_cmg = TLCMGGate(
                opt_channels=c0,
                s1_in_channels=s1_in_channels,
                meta_channels=meta_channels,
                use_tl_cmg=use_tl_cmg,
            )

        # 4. CBERS-4A WPM 2.5m High-Frequency Spatial Branch
        if self.use_cbers:
            self.cbers_stem = CBERSHighFreqStem(
                in_channels=cbers_in_channels,
                mid_channels=48,
                out_channels=c0,
            )
            self.cbers_stage0_fuse = nn.Sequential(
                nn.Conv2d(c0 * 2, c0, kernel_size=1, bias=False),
                nn.GroupNorm(8, c0),
                nn.GELU(),
            )
            self.cbers_half_diff = BiTemporalDifferenceBlock(48, 48)

        # 5. Multi-Scale Bi-Temporal Difference Pyramid
        self.diff_blocks = nn.ModuleList(
            [
                BiTemporalDifferenceBlock(c0, decoder_channels),
                BiTemporalDifferenceBlock(c1, decoder_channels),
                BiTemporalDifferenceBlock(c2, decoder_channels),
                BiTemporalDifferenceBlock(c3, decoder_channels),
            ]
        )

        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(decoder_channels * 4, decoder_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, decoder_channels),
            nn.GELU(),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, decoder_channels),
            nn.GELU(),
        )

        # 128x128 -> 256x256 -> 512x512 (2.5m GSD) refinement decoder
        up1_in = decoder_channels + (48 if self.use_cbers else 0)
        self.up_256 = nn.Sequential(
            nn.Conv2d(up1_in, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        self.up_512 = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )

        # Decoupled Heads @ 2.5m (512x512)
        self.binary_head = nn.Conv2d(64, 1, kernel_size=1)
        self.semantic_head = nn.Conv2d(64, num_classes, kernel_size=1)

        # Privileged High-Res CBERS-4A Edge Reconstruction Teacher Head (active during training)
        if self.use_distill:
            self.aux_edge_head = nn.Sequential(
                nn.Conv2d(decoder_channels, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )

    def _encode_single_epoch(
        self,
        s2: torch.Tensor,
        s1: torch.Tensor | None,
        meta: torch.Tensor | None,
        cbers: torch.Tensor | None,
        cbers_avail_epoch: torch.Tensor | None,
        high_hw: tuple[int, int],
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        img_3ch, spec_bypass = self.sima(s2, backbone_hw=high_hw)
        feats = list(self.backbone(img_3ch))  # [128x128, 64x64, 32x32, 16x16]

        # Inject 14-band SWIR/Red-Edge bypass at exact 1:1 10m grid (128x128)
        f0 = self.stage0_spectral_fuse(torch.cat([feats[0], spec_bypass], dim=1))

        sar_gate_map = None
        if self.use_s1 and s1 is not None and meta is not None:
            f0, sar_gate_map = self.tl_cmg(f0, s1, meta)

        cb_256 = None
        if self.use_cbers and cbers is not None and cbers_avail_epoch is not None:
            cb_256, cb_128 = self.cbers_stem(cbers, cbers_avail_epoch)
            f0 = self.cbers_stage0_fuse(torch.cat([f0, cb_128], dim=1))

        feats[0] = f0
        return feats, cb_256, sar_gate_map

    def forward(
        self,
        s2_t1: torch.Tensor,
        s2_t2: torch.Tensor,
        s1_t1: torch.Tensor | None = None,
        s1_t2: torch.Tensor | None = None,
        meta_t1: torch.Tensor | None = None,
        meta_t2: torch.Tensor | None = None,
        cbers_t1: torch.Tensor | None = None,
        cbers_t2: torch.Tensor | None = None,
        cbers_avail: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        high_hw = (s2_t1.shape[-2] * 4, s2_t1.shape[-1] * 4)  # (512, 512)
        half_hw = (high_hw[0] // 2, high_hw[1] // 2)          # (256, 256)

        if cbers_avail is None:
            cbers_avail = torch.ones((s2_t1.shape[0], 2), device=s2_t1.device, dtype=s2_t1.dtype)

        feats_1, cb1_256, _ = self._encode_single_epoch(
            s2_t1, s1_t1, meta_t1, cbers_t1, cbers_avail[:, 0], high_hw
        )
        feats_2, cb2_256, sar_gate_t2 = self._encode_single_epoch(
            s2_t2, s1_t2, meta_t2, cbers_t2, cbers_avail[:, 1], high_hw
        )

        target_128 = feats_1[0].shape[-2:]
        pyramid_diffs = []
        for idx, dblock in enumerate(self.diff_blocks):
            d_i = dblock(feats_1[idx], feats_2[idx])
            if d_i.shape[-2:] != target_128:
                d_i = F.interpolate(d_i, size=target_128, mode="bilinear", align_corners=False)
            pyramid_diffs.append(d_i)

        fused_128 = self.fpn_fuse(torch.cat(pyramid_diffs, dim=1))
        up_256 = F.interpolate(fused_128, size=half_hw, mode="bilinear", align_corners=False)

        if self.use_cbers and cb1_256 is not None and cb2_256 is not None:
            both_cb = (cbers_avail[:, 0] * cbers_avail[:, 1]).view(-1, 1, 1, 1)
            cb_diff_256 = self.cbers_half_diff(cb1_256, cb2_256) * both_cb
            up_256 = torch.cat([up_256, cb_diff_256], dim=1)

        dec_256 = self.up_256(up_256)
        dec_512 = self.up_512(F.interpolate(dec_256, size=high_hw, mode="bilinear", align_corners=False))

        binary_logits = self.binary_head(dec_512)
        semantic_logits = self.semantic_head(dec_512)

        out: dict[str, torch.Tensor] = {
            "binary_logits": binary_logits,
            "semantic_logits": semantic_logits,
        }
        if sar_gate_t2 is not None:
            out["sar_gate_t2"] = sar_gate_t2
        if self.use_distill and self.training:
            # Train S2/S1 128x128 features to predict 2.5m structural edges even when CBERS-4A is dropped out
            aux_128 = self.aux_edge_head(
                F.interpolate(feats_2[0], size=high_hw, mode="bilinear", align_corners=False)
                if feats_2[0].shape[1] == self.aux_edge_head[0].in_channels
                else F.interpolate(fused_128, size=high_hw, mode="bilinear", align_corners=False)
            )
            out["aux_edge_pred"] = aux_128
        return out
