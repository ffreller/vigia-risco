"""Multispectral physical indices, SCL cloud probability, SAR features, and DEM terrain priors."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def normalize_s2_reflectance(s2_10ch: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-2 L2A surface reflectance (DN 0..10000 or BOA offset) to [0, 1]."""
    arr = np.nan_to_num(s2_10ch.astype(np.float32), nan=0.0)
    if arr.ndim != 3 or arr.shape[0] != 10:
        raise ValueError(f"Expected (10, H, W) Sentinel-2 array, got {arr.shape}")
    max_val = float(np.max(arr)) if arr.size else 1.0
    if max_val > 10.0:
        arr = arr / 10000.0
    return np.clip(arr, 0.0, 1.0)


def build_s2_14ch_tensor(s2_10ch: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Construct 14-channel Sentinel-2 tensor: 10 SR bands + [NDVI, NDBI, BSI, NDWI] mapped to [0, 1].

    Band order of input s2_10ch:
        0:B02(Blue), 1:B03(Green), 2:B04(Red), 3:B05(RE1), 4:B06(RE2),
        5:B07(RE3),  6:B08(NIR),   7:B8A(NIRn), 8:B11(SWIR1), 9:B12(SWIR2)
    """
    sr = normalize_s2_reflectance(s2_10ch)
    blue, green, red = sr[0], sr[1], sr[2]
    nir, swir1 = sr[6], sr[8]

    ndvi = (nir - red) / (nir + red + eps)
    ndbi = (swir1 - nir) / (swir1 + nir + eps)
    # Bare Soil Index separates red lateritic/saprolitic slope cuts from vegetation & dark water
    bsi = ((swir1 + red) - (nir + blue)) / ((swir1 + red) + (nir + blue) + eps)
    ndwi = (green - nir) / (green + nir + eps)

    # Shift normalized difference indices from [-1, 1] -> [0, 1] for stable float16 storage
    indices = np.stack(
        [
            0.5 * (np.clip(ndvi, -1.0, 1.0) + 1.0),
            0.5 * (np.clip(ndbi, -1.0, 1.0) + 1.0),
            0.5 * (np.clip(bsi, -1.0, 1.0) + 1.0),
            0.5 * (np.clip(ndwi, -1.0, 1.0) + 1.0),
        ],
        axis=0,
    ).astype(np.float32)
    return np.concatenate([sr, indices], axis=0)


def scl_to_cloud_probability(scl: np.ndarray) -> np.ndarray:
    """Convert Sen2Cor Scene Classification Layer (SCL) into soft cloud/shadow probability [0, 1]."""
    scl_i = np.rint(np.nan_to_num(scl, nan=0.0)).astype(np.int32)
    prob = np.zeros_like(scl_i, dtype=np.float32)
    prob[np.isin(scl_i, [0, 1])] = 0.85   # No-data / saturated
    prob[scl_i == 3] = 0.75               # Cloud shadow
    prob[scl_i == 7] = 0.35               # Unclassified / low-prob cloud
    prob[scl_i == 8] = 0.80               # Medium-prob cloud
    prob[scl_i == 9] = 1.00               # High-prob cloud
    prob[scl_i == 10] = 0.65              # Thin cirrus
    # Smooth 3x3 halo around cloud edges
    return np.clip(uniform_filter(prob, size=3, mode="nearest"), 0.0, 1.0).astype(np.float32)


def build_s1_rtc_tensor(gamma0_vv: np.ndarray, gamma0_vh: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Convert linear Sentinel-1 RTC Gamma0 VV & VH into normalized 3-channel [VV_dB, VH_dB, VV-VH_dB] in [0, 1]."""
    vv = np.clip(np.nan_to_num(gamma0_vv.astype(np.float32), nan=eps), eps, 10.0)
    vh = np.clip(np.nan_to_num(gamma0_vh.astype(np.float32), nan=eps), eps, 10.0)

    # Handle inputs already provided in dB (negative median) vs linear power
    if float(np.median(vv)) < 0.0:
        vv_db, vh_db = vv, vh
    else:
        vv_db = 10.0 * np.log10(vv)
        vh_db = 10.0 * np.log10(vh)

    ratio_db = vv_db - vh_db
    vv_norm = np.clip((vv_db + 25.0) / 25.0, 0.0, 1.0)
    vh_norm = np.clip((vh_db + 30.0) / 25.0, 0.0, 1.0)
    ratio_norm = np.clip(ratio_db / 18.0, 0.0, 1.0)
    return np.stack([vv_norm, vh_norm, ratio_norm], axis=0).astype(np.float32)


def compute_terrain_priors(dem_m: np.ndarray, gsd_m: float = 10.0, eps: float = 1e-4) -> dict[str, np.ndarray]:
    """Compute physical hillside hazard priors from a Digital Elevation Model (H, W) in meters.

    Returns dict with:
        slope_deg: (H, W) slope in degrees
        sin_slope: (H, W) sin(slope) in [0, 1]
        sin_aspect, cos_aspect: (H, W) aspect components in [-1, 1]
        norm_twi: (H, W) normalized Topographic Wetness Index in [0, 1]
    """
    elev = np.nan_to_num(dem_m.astype(np.float32), nan=float(np.nanmedian(dem_m)) if np.any(~np.isnan(dem_m)) else 0.0)
    dz_dy, dz_dx = np.gradient(elev, float(gsd_m), float(gsd_m))
    tan_slope = np.hypot(dz_dx, dz_dy)
    slope_rad = np.arctan(tan_slope)
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    sin_slope = np.sin(slope_rad).astype(np.float32)

    aspect_rad = np.arctan2(-dz_dx, dz_dy)
    sin_aspect = np.sin(aspect_rad).astype(np.float32)
    cos_aspect = np.cos(aspect_rad).astype(np.float32)

    # Local upslope contributing proxy: higher in concave convergent hollows / valley bottoms
    smooth_elev = uniform_filter(elev, size=9, mode="nearest")
    concavity = np.clip(smooth_elev - elev, 0.0, 50.0)
    specific_area = gsd_m * (1.0 + 3.0 * concavity)
    twi = np.log((specific_area + eps) / (tan_slope + 0.01))
    norm_twi = np.clip((twi - 2.0) / 10.0, 0.0, 1.0).astype(np.float32)

    return {
        "slope_deg": slope_deg,
        "sin_slope": sin_slope,
        "sin_aspect": sin_aspect,
        "cos_aspect": cos_aspect,
        "norm_twi": norm_twi,
    }


def build_tl_cmg_metadata(
    cloud_prob: np.ndarray,
    layover_shadow_mask: np.ndarray,
    local_incidence_deg: np.ndarray,
    sin_slope: np.ndarray,
    norm_twi: np.ndarray,
) -> np.ndarray:
    """Assemble the 5-channel physics reliability vector (5, H, W) for the TL-CMG gate.

    Channels: [p_cloud, m_layover_shadow, cos(theta_inc), sin(slope), norm_twi]
    """
    p_cloud = np.clip(cloud_prob.astype(np.float32), 0.0, 1.0)
    m_ls = (np.nan_to_num(layover_shadow_mask, nan=0.0) > 0).astype(np.float32)
    inc_rad = np.radians(np.clip(np.nan_to_num(local_incidence_deg.astype(np.float32), nan=38.0), 0.0, 89.0))
    cos_inc = np.cos(inc_rad).astype(np.float32)
    return np.stack([p_cloud, m_ls, cos_inc, sin_slope.astype(np.float32), norm_twi.astype(np.float32)], axis=0)
