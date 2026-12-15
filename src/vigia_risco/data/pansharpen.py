"""Gram-Schmidt & Brovey pan-sharpening for INPE CBERS-4A WPM (2 m Pan + 8 m BGR-NIR -> 2.5 m)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import sobel, zoom

# CBERS-4A WPM BAND0 spans 0.45-0.90 um (covering Blue, Green, Red, and NIR)
CBERS4A_WPM_PAN_WEIGHTS = np.array([0.18, 0.26, 0.26, 0.30], dtype=np.float32)


def upsample_ms_to_pan(ms_bands: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bicubic-upsample (C, H_low, W_low) multispectral bands to (C, H_high, W_high)."""
    if ms_bands.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) array, got shape {ms_bands.shape}")
    c, h, w = ms_bands.shape
    th, tw = target_hw
    if (h, w) == (th, tw):
        return ms_bands.astype(np.float32, copy=False)
    zy, zx = th / float(h), tw / float(w)
    out = np.empty((c, th, tw), dtype=np.float32)
    for idx in range(c):
        out[idx] = zoom(ms_bands[idx].astype(np.float32), (zy, zx), order=3, mode="nearest")
    return np.clip(out, 0.0, None)


def gram_schmidt_pansharpen(
    pan_high: np.ndarray,
    ms_bands: np.ndarray,
    weights: np.ndarray = CBERS4A_WPM_PAN_WEIGHTS,
    eps: float = 1e-6,
) -> np.ndarray:
    """Pan-sharpen 4-band (B, G, R, NIR) CBERS-4A WPM imagery using Gram-Schmidt orthogonalization.

    Args:
        pan_high: 2D array (H_high, W_high) from CBERS-4A WPM BAND0 resampled to 2.5 m grid.
        ms_bands: 3D array (4, H_ms, W_ms) or (4, H_high, W_high) containing [BAND1..BAND4].
        weights: Spectral response overlap weights for simulating low-res panchromatic intensity.

    Returns:
        Sharpened 4-band float32 array of shape (4, H_high, W_high) normalized to [0, 1] if inputs are [0, 1],
        or preserving input radiometric scale.
    """
    if pan_high.ndim != 2:
        raise ValueError(f"pan_high must be 2D (H, W), got {pan_high.shape}")
    pan = pan_high.astype(np.float32)
    ms_up = upsample_ms_to_pan(ms_bands, pan.shape)
    c = ms_up.shape[0]
    w = np.asarray(weights[:c], dtype=np.float32)
    w = w / (np.sum(w) + eps)

    # Simulated low-spatial-resolution panchromatic intensity I0
    sim_pan = np.tensordot(w, ms_up, axes=([0], [0]))  # (H, W)
    sim_mean = float(np.mean(sim_pan))
    sim_std = float(np.std(sim_pan)) + eps

    # Histogram-match high-res PAN to simulated PAN moments to prevent spectral drift
    pan_mean = float(np.mean(pan))
    pan_std = float(np.std(pan)) + eps
    pan_matched = (pan - pan_mean) * (sim_std / pan_std) + sim_mean

    delta = pan_matched - sim_pan
    sim_var = sim_std * sim_std

    sharpened = np.empty_like(ms_up, dtype=np.float32)
    sim_centered = sim_pan - sim_mean
    for i in range(c):
        band = ms_up[i]
        band_centered = band - float(np.mean(band))
        cov = float(np.mean(band_centered * sim_centered))
        gain = cov / (sim_var + eps)
        sharpened[i] = band + gain * delta

    min_val = float(min(np.min(ms_up), 0.0))
    max_val = float(max(np.max(ms_up), np.max(pan_matched), 1.0))
    return np.clip(sharpened, min_val, max_val)


def normalize_cbers_dn(cbers_4ch: np.ndarray, bit_depth: int = 10) -> np.ndarray:
    """Robustly normalize 10-bit CBERS-4A WPM Digital Numbers (or 8-bit PCA-FUSED) to [0, 1]."""
    arr = cbers_4ch.astype(np.float32)
    max_raw = float(np.nanmax(arr)) if arr.size > 0 else 1.0
    if max_raw <= 1.5:
        return np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0)
    scale = float((1 << bit_depth) - 1) if max_raw > 255.0 else 255.0
    p99 = float(np.nanpercentile(arr, 99.5))
    denom = max(min(p99 * 1.05, scale), 1.0)
    return np.clip(np.nan_to_num(arr, nan=0.0) / denom, 0.0, 1.0)


def compute_sobel_edge_prior(cbers_norm: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Extract 2.5 m structural edge magnitude target (1, H, W) in [0, 1] for Privileged Teacher distillation."""
    if cbers_norm.ndim != 3:
        raise ValueError(f"Expected (C, H, W) normalized CBERS tensor, got {cbers_norm.shape}")
    # Combine visible luminance and NIR (if 4-band) to highlight both roofs and vegetation cuts
    if cbers_norm.shape[0] >= 4:
        lum = 0.20 * cbers_norm[0] + 0.30 * cbers_norm[1] + 0.25 * cbers_norm[2] + 0.25 * cbers_norm[3]
    else:
        lum = np.mean(cbers_norm, axis=0)

    gx = sobel(lum.astype(np.float32), axis=1, mode="nearest")
    gy = sobel(lum.astype(np.float32), axis=0, mode="nearest")
    mag = np.hypot(gx, gy)
    p98 = float(np.percentile(mag, 98.0)) + eps
    edge = np.clip(mag / p98, 0.0, 1.0)
    return edge[np.newaxis, :, :].astype(np.float32)
