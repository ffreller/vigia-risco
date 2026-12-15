"""Automated Silver weak-label generator combining spectral-topographic physics & building deltas."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_opening, zoom

from vigia_risco.data.stac_ingestor import MultiModalBiTemporalChip


def generate_silver_change_mask(
    chip: MultiModalBiTemporalChip,
    open_buildings_delta_512: np.ndarray | None = None,
    min_object_pixels: int = 6,
) -> np.ndarray:
    """Create 4-class Silver pseudo-labels @ 2.5 m (512, 512) for CPU-side pre-training warm-up.

    Uses Sentinel-2 14-channel index deltas (NDVI=ch10, NDBI=ch11, BSI=ch12, NDWI=ch13 in [0,1] -> [-1,1]),
    CBERS-4A 2.5 m NIR/visible contrast when available, Sentinel-1 VV double-bounce gain, and DEM slope.
    """
    high_h, high_w = chip.grid.high_res_shape
    low_h, low_w = chip.grid.low_res_shape
    scale_y, scale_x = high_h / float(low_h), high_w / float(low_w)

    # Convert [0, 1]-scaled indices back to [-1, 1] differences: T2 - T1
    dndvi_10 = 2.0 * (chip.s2_t2[10] - chip.s2_t1[10])
    dndbi_10 = 2.0 * (chip.s2_t2[11] - chip.s2_t1[11])
    dbsi_10 = 2.0 * (chip.s2_t2[12] - chip.s2_t1[12])
    dndwi_10 = 2.0 * (chip.s2_t2[13] - chip.s2_t1[13])
    dvv_10 = chip.s1_t2[0] - chip.s1_t1[0]

    dndvi = zoom(dndvi_10, (scale_y, scale_x), order=1)
    dndbi = zoom(dndbi_10, (scale_y, scale_x), order=1)
    dbsi = zoom(dbsi_10, (scale_y, scale_x), order=1)
    dndwi = zoom(dndwi_10, (scale_y, scale_x), order=1)
    dvv = zoom(dvv_10, (scale_y, scale_x), order=1)
    slope = zoom(chip.dem_slope_deg, (scale_y, scale_x), order=1)

    if chip.has_cbers_t1 and chip.has_cbers_t2:
        cb_ndvi_t1 = (chip.cbers_t1[3] - chip.cbers_t1[2]) / (chip.cbers_t1[3] + chip.cbers_t1[2] + 1e-6)
        cb_ndvi_t2 = (chip.cbers_t2[3] - chip.cbers_t2[2]) / (chip.cbers_t2[3] + chip.cbers_t2[2] + 1e-6)
        dndvi = 0.5 * dndvi + 0.5 * (cb_ndvi_t2 - cb_ndvi_t1)

    silver = np.zeros((high_h, high_w), dtype=np.int64)

    # Class 3: Active Geomorphic / Hydrological Scar (steep wet scar OR persistent new inundation)
    scar_mask = ((dndvi < -0.32) & (slope > 20.0) & (dbsi > 0.12) & (dndbi < 0.10)) | (dndwi > 0.28)

    # Class 2: Vegetation Suppression / Bare-Soil Slope Cut
    cut_mask = (dndvi < -0.22) & (dbsi > 0.16) & (~scar_mask)

    # Class 1: New Built-Up / Roof Encroachment (Open Buildings delta OR NDBI + SAR double-bounce)
    built_mask = ((dndbi > 0.16) & ((dndvi < -0.12) | (dvv > 0.08)))
    if open_buildings_delta_512 is not None:
        built_mask = built_mask | (open_buildings_delta_512 > 0.35)

    struct = np.ones((3, 3), dtype=bool)
    for cls_id, raw_mask in ((3, scar_mask), (2, cut_mask), (1, built_mask)):
        cleaned = binary_opening(raw_mask, structure=struct)
        if int(np.sum(cleaned)) >= min_object_pixels:
            silver[cleaned] = cls_id

    return silver
