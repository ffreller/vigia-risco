"""Comparison Baselines (B0 Spectral-RF, B1 Siamese SegFormer-style Hierarchical ViT, B2 26M EO ViT) & Model Factory."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from vigia_risco.models.vigia_net import BiTemporalDifferenceBlock, VigIANet


class SiameseHierarchicalBaseline(nn.Module):
    """B1 Baseline: Siamese Multi-Scale Hierarchical Encoder (SegFormer/ConvFormer-style) on 14-ch Sentinel-2."""

    def __init__(
        self,
        backbone_name: str = "convnext_small.fb_in22k",
        pretrained: bool = False,
        s2_in_channels: int = 14,
        num_classes: int = 4,
        decoder_channels: int = 128,
    ) -> None:
        super().__init__()
        self.stem_proj = nn.Conv2d(s2_in_channels, 3, kernel_size=1)
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
        )
        chs = self.encoder.feature_info.channels()
        self.diffs = nn.ModuleList([BiTemporalDifferenceBlock(c, decoder_channels) for c in chs])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_channels * len(chs), decoder_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, decoder_channels),
            nn.GELU(),
        )
        self.binary_head = nn.Conv2d(decoder_channels, 1, kernel_size=1)
        self.semantic_head = nn.Conv2d(decoder_channels, num_classes, kernel_size=1)

    def _encode(self, s2: torch.Tensor, target_hw: tuple[int, int]) -> list[torch.Tensor]:
        x = F.interpolate(self.stem_proj(s2), size=(256, 256), mode="bilinear", align_corners=False)
        return list(self.encoder(x))

    def forward(self, s2_t1: torch.Tensor, s2_t2: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
        high_hw = (s2_t1.shape[-2] * 4, s2_t1.shape[-1] * 4)
        f1 = self._encode(s2_t1, high_hw)
        f2 = self._encode(s2_t2, high_hw)
        ref_hw = f1[0].shape[-2:]
        ds = [
            F.interpolate(self.diffs[i](f1[i], f2[i]), size=ref_hw, mode="bilinear", align_corners=False)
            for i in range(len(f1))
        ]
        fused = F.interpolate(self.fuse(torch.cat(ds, dim=1)), size=high_hw, mode="bilinear", align_corners=False)
        return {
            "binary_logits": self.binary_head(fused),
            "semantic_logits": self.semantic_head(fused),
        }


class SiameseViTEOBaseline(nn.Module):
    """B2 Baseline: 26M Wavelength-Adapted ViT-Small (Clay-v1.5-class architecture) + Bi-Temporal UPerNet Head."""

    def __init__(
        self,
        pretrained: bool = False,
        s2_in_channels: int = 14,
        s1_in_channels: int = 3,
        use_s1: bool = True,
        num_classes: int = 4,
        decoder_channels: int = 128,
    ) -> None:
        super().__init__()
        self.use_s1 = use_s1
        total_in = s2_in_channels + (s1_in_channels if use_s1 else 0)
        self.wavelength_adapter = nn.Sequential(
            nn.Conv2d(total_in, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 3, kernel_size=1),
        )
        self.vit = timm.create_model(
            "vit_small_patch16_224",
            pretrained=pretrained,
            dynamic_img_size=True,
        )
        embed_dim = self.vit.embed_dim  # 384 (~22M backbone + adapter/head ~25M total)
        self.diff_head = BiTemporalDifferenceBlock(embed_dim, decoder_channels)
        self.refine = nn.Sequential(
            nn.Conv2d(decoder_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.binary_head = nn.Conv2d(64, 1, kernel_size=1)
        self.semantic_head = nn.Conv2d(64, num_classes, kernel_size=1)

    def _encode_tokens(self, s2: torch.Tensor, s1: torch.Tensor | None) -> torch.Tensor:
        x_in = torch.cat([s2, s1], dim=1) if (self.use_s1 and s1 is not None) else s2
        x_256 = F.interpolate(self.wavelength_adapter(x_in), size=(256, 256), mode="bilinear", align_corners=False)
        tokens = self.vit.forward_features(x_256)
        # Strip CLS/prefix tokens -> (B, 16*16, 384) -> (B, 384, 16, 16)
        n_prefix = getattr(self.vit, "num_prefix_tokens", 1)
        spatial = tokens[:, n_prefix:, :]
        b, n, c = spatial.shape
        side = int(n**0.5)
        return spatial.transpose(1, 2).reshape(b, c, side, side)

    def forward(
        self,
        s2_t1: torch.Tensor,
        s2_t2: torch.Tensor,
        s1_t1: torch.Tensor | None = None,
        s1_t2: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        high_hw = (s2_t1.shape[-2] * 4, s2_t1.shape[-1] * 4)
        f1 = self._encode_tokens(s2_t1, s1_t1)
        f2 = self._encode_tokens(s2_t2, s1_t2)
        d = self.diff_head(f1, f2)
        up = self.refine(F.interpolate(d, size=high_hw, mode="bilinear", align_corners=False))
        return {
            "binary_logits": self.binary_head(up),
            "semantic_logits": self.semantic_head(up),
        }


class SpectralIndexRFBaseline:
    """B0 Classical Baseline: Pixel-wise Random Forest on bi-temporal Sentinel-2 indices + DEM slope/TWI."""

    def __init__(self, n_estimators: int = 100, max_samples_per_chip: int = 2048, seed: int = 42) -> None:
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=16,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        self.max_samples_per_chip = max_samples_per_chip
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def extract_pixel_features(s2_t1: np.ndarray, s2_t2: np.ndarray, meta_t2: np.ndarray) -> np.ndarray:
        """Build (H_low * W_low, F) feature matrix from 10m S2 + deltas + terrain priors."""
        delta = s2_t2 - s2_t1
        terrain = meta_t2[3:5]  # sin(slope), norm_twi
        stack = np.concatenate([s2_t1, s2_t2, delta, terrain], axis=0)  # (44, 128, 128)
        return stack.reshape(stack.shape[0], -1).T

    def fit_chips(self, chips: list[dict[str, np.ndarray]]) -> None:
        xs, ys = [], []
        for item in chips:
            feats = self.extract_pixel_features(item["s2_t1"], item["s2_t2"], item["meta_t2"])
            # Downsample 512x512 label to 128x128 mode/max
            lbl_128 = item["semantic_label"].reshape(128, 4, 128, 4).max(axis=(1, 3)).reshape(-1)
            idx = self.rng.choice(len(lbl_128), size=min(self.max_samples_per_chip, len(lbl_128)), replace=False)
            xs.append(feats[idx])
            ys.append(lbl_128[idx])
        self.clf.fit(np.concatenate(xs, axis=0), np.concatenate(ys, axis=0))

    def predict_chip_512(self, s2_t1: np.ndarray, s2_t2: np.ndarray, meta_t2: np.ndarray) -> np.ndarray:
        feats = self.extract_pixel_features(s2_t1, s2_t2, meta_t2)
        pred_128 = self.clf.predict(feats).reshape(128, 128)
        return np.repeat(np.repeat(pred_128, 4, axis=0), 4, axis=1).astype(np.int64)


def build_experiment_model(exp_cfg: dict[str, Any], pretrained: bool = True) -> nn.Module:
    """Instantiate any neural baseline (B1, B2) or VigIA-Net ablation (A1..A4) from YAML config."""
    mtype = exp_cfg.get("type", "vigia_net")
    if mtype == "vigia_net":
        return VigIANet(
            pretrained_backbone=pretrained,
            s2_rgb_only=bool(exp_cfg.get("s2_rgb_only", False)),
            use_sima=bool(exp_cfg.get("use_sima", True)),
            use_s1=bool(exp_cfg.get("use_s1", True)),
            use_tl_cmg=bool(exp_cfg.get("use_tl_cmg", True)),
            use_cbers=bool(exp_cfg.get("use_cbers", True)),
            use_distill=bool(exp_cfg.get("use_distill", True)),
        )
    if mtype == "siamese_segformer":
        return SiameseHierarchicalBaseline(pretrained=pretrained)
    if mtype == "siamese_vit_eo":
        return SiameseViTEOBaseline(pretrained=pretrained, use_s1=bool(exp_cfg.get("use_s1", True)))
    raise ValueError(f"Unsupported neural model type: {mtype}")
