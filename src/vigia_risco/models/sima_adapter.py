"""SIMA: Spectral-Index & Multispectral Adapter for 14-channel Sentinel-2 inputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard ImageNet / SAM 2 RGB normalization moments
SAM2_RGB_MEAN = (0.485, 0.456, 0.406)
SAM2_RGB_STD = (0.229, 0.224, 0.225)


class SpectralSEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention re-weighting VNIR, Red-Edge, SWIR, and physical indices."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SIMAAdapter(nn.Module):
    """Adapts 14-ch Sentinel-2 (128x128 @ 10m) into both:
    1) A 3-ch spectrally-enriched tensor for SAM 2.1 Hiera's pretrained RGB patch stem, and
    2) A high-dimensional 128x128 bypass feature tensor preserving full SWIR/Red-Edge discrimination.
    """

    def __init__(
        self,
        in_channels: int = 14,
        bypass_channels: int = 64,
        rgb_only: bool = False,
        use_sima: bool = True,
    ) -> None:
        super().__init__()
        self.rgb_only = rgb_only
        self.use_sima = use_sima and (not rgb_only)

        self.register_buffer("rgb_mean", torch.tensor(SAM2_RGB_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(SAM2_RGB_STD).view(1, 3, 1, 1), persistent=False)

        if self.use_sima:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, bypass_channels, kernel_size=1, bias=False),
                nn.GroupNorm(8, bypass_channels),
                nn.GELU(),
                nn.Conv2d(
                    bypass_channels,
                    bypass_channels,
                    kernel_size=3,
                    padding=1,
                    groups=bypass_channels,
                    bias=False,
                ),
                nn.Conv2d(bypass_channels, bypass_channels, kernel_size=1, bias=False),
                nn.GroupNorm(8, bypass_channels),
                nn.GELU(),
                SpectralSEBlock(bypass_channels),
            )
            self.to_pseudo_rgb = nn.Conv2d(bypass_channels, 3, kernel_size=1)
            # Zero-init residual gate so training starts from exact pretrained SAM 2 RGB behavior
            self.rgb_gate = nn.Parameter(torch.zeros(1, 3, 1, 1))
        else:
            self.bypass_fallback = nn.Sequential(
                nn.Conv2d(3, bypass_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, bypass_channels),
                nn.GELU(),
            )

    def forward(
        self,
        s2_14ch: torch.Tensor,
        backbone_hw: tuple[int, int] = (512, 512),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (adapted_3ch_for_hiera @ backbone_hw, spectral_bypass @ 128x128)."""
        # True RGB from Sentinel-2 SR: B04(idx 2), B03(idx 1), B02(idx 0), contrast-stretched from ~[0, 0.35] -> [0, 1]
        rgb_10m = torch.clamp(s2_14ch[:, [2, 1, 0], :, :] * 2.8, 0.0, 1.0)

        if self.use_sima:
            spec_feat = self.stem(s2_14ch)  # (B, bypass_channels, 128, 128)
            delta_rgb = torch.tanh(self.to_pseudo_rgb(spec_feat))
            enriched_10m = torch.clamp(rgb_10m + torch.tanh(self.rgb_gate) * delta_rgb, 0.0, 1.0)
        else:
            enriched_10m = rgb_10m
            spec_feat = self.bypass_fallback(rgb_10m)

        up_3ch = F.interpolate(enriched_10m, size=backbone_hw, mode="bilinear", align_corners=False)
        norm_3ch = (up_3ch - self.rgb_mean) / self.rgb_std
        return norm_3ch, spec_feat
