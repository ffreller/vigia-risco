"""TL-CMG: Physics-Informed Terrain- & Layover-Aware Optical/SAR Cross-Modal Gate."""

from __future__ import annotations

import torch
import torch.nn as nn


class TLCMGGate(nn.Module):
    """Fuses optical features with Sentinel-1 RTC SAR while suppressing steep-slope radar layover/shadow.

    Metadata channels (5, 128, 128):
        0: p_cloud (Sen2Cor cloud/shadow probability in [0, 1])
        1: m_ls (Sentinel-1 RTC layover_shadow_mask in {0, 1})
        2: cos(theta_inc) (local radar incidence angle cosine)
        3: sin(slope) (hillside steepness)
        4: norm_twi (Topographic Wetness Index)
    """

    def __init__(
        self,
        opt_channels: int,
        s1_in_channels: int = 3,
        meta_channels: int = 5,
        use_tl_cmg: bool = True,
    ) -> None:
        super().__init__()
        self.use_tl_cmg = use_tl_cmg

        self.sar_encoder = nn.Sequential(
            nn.Conv2d(s1_in_channels, opt_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, opt_channels),
            nn.GELU(),
            nn.Conv2d(opt_channels, opt_channels, kernel_size=3, padding=1, groups=opt_channels, bias=False),
            nn.Conv2d(opt_channels, opt_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, opt_channels),
            nn.GELU(),
        )

        if self.use_tl_cmg:
            self.gate_mlp = nn.Sequential(
                nn.Conv2d(meta_channels, 16, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(16, opt_channels, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
            # Ablation A3a: naive channel concatenation projection ignoring layover & cloud physics
            self.naive_proj = nn.Sequential(
                nn.Conv2d(opt_channels * 2, opt_channels, kernel_size=1, bias=False),
                nn.GroupNorm(8, opt_channels),
                nn.GELU(),
            )

    def forward(
        self,
        f_opt: torch.Tensor,
        s1_rtc: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse optical and SAR tensors at (B, C, 128, 128), returning (f_fused, sar_weight_map)."""
        f_sar = self.sar_encoder(s1_rtc)
        if not self.use_tl_cmg:
            fused = self.naive_proj(torch.cat([f_opt, f_sar], dim=1))
            dummy_gate = torch.full_like(meta[:, :1], 0.5)
            return fused, dummy_gate

        g = self.gate_mlp(meta)  # (B, C, 128, 128) in (0, 1)
        m_layover = meta[:, 1:2, :, :].clamp(0.0, 1.0)
        valid_sar_gate = g * (1.0 - m_layover)
        f_fused = (1.0 - valid_sar_gate) * f_opt + valid_sar_gate * f_sar
        return f_fused, valid_sar_gate.mean(dim=1, keepdim=True)
