"""Windowed Cloud-Optimized GeoTIFF (COG) STAC ingestor for INPE BDC & AWS Earth Search."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any
import warnings

import numpy as np
from pystac_client import Client
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

from vigia_risco.config import ChipGridSpec, S2_SR_BANDS
from vigia_risco.data.pansharpen import (
    compute_sobel_edge_prior,
    gram_schmidt_pansharpen,
    normalize_cbers_dn,
    upsample_ms_to_pan,
)
from vigia_risco.data.spectral_terrain import (
    build_s1_rtc_tensor,
    build_s2_14ch_tensor,
    build_tl_cmg_metadata,
    compute_terrain_priors,
    scl_to_cloud_probability,
)

INPE_STAC_URL = "https://data.inpe.br/bdc/stac/v1"
EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1"

# Map standard Sentinel-2 band names to AWS Earth Search v1 asset keys
EARTH_SEARCH_S2_ASSET_MAP: dict[str, str] = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B05": "rededge1",
    "B06": "rededge2",
    "B07": "rededge3",
    "B08": "nir",
    "B8A": "nir08",
    "B11": "swir16",
    "B12": "swir22",
    "SCL": "scl",
}

GDAL_COG_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.jp2",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_TIMEOUT": "12",
    "GDAL_HTTP_MAX_RETRY": "1",
    "AWS_NO_SIGN_REQUEST": "YES",
}


@dataclass
class MultiModalBiTemporalChip:
    """Complete co-registered bi-temporal multi-sensor chip ready for VigIA-Net or .npz storage."""

    sector_id: str
    grid: ChipGridSpec
    s2_t1: np.ndarray            # (14, 128, 128) float32 [0, 1]
    s2_t2: np.ndarray            # (14, 128, 128) float32 [0, 1]
    s1_t1: np.ndarray            # (3, 128, 128) float32 [0, 1]
    s1_t2: np.ndarray            # (3, 128, 128) float32 [0, 1]
    meta_t1: np.ndarray          # (5, 128, 128) float32 TL-CMG physics metadata
    meta_t2: np.ndarray          # (5, 128, 128) float32 TL-CMG physics metadata
    cbers_t1: np.ndarray         # (4, 512, 512) float32 [0, 1] pan-sharpened 2.5m
    cbers_t2: np.ndarray         # (4, 512, 512) float32 [0, 1] pan-sharpened 2.5m
    cbers_edge_t2: np.ndarray    # (1, 512, 512) float32 [0, 1] teacher target
    dem_slope_deg: np.ndarray    # (128, 128) float32
    dem_norm_twi: np.ndarray     # (128, 128) float32
    sector_mask: np.ndarray      # (512, 512) uint8
    buffer_mask: np.ndarray      # (512, 512) uint8
    has_cbers_t1: bool
    has_cbers_t2: bool
    has_s1: bool
    provenance: dict[str, str]


def read_cog_window_utm(
    href: str,
    grid: ChipGridSpec,
    target_hw: tuple[int, int],
    resampling: Resampling = Resampling.bilinear,
    band_index: int = 1,
) -> np.ndarray:
    """Stream only the intersecting UTM window from a remote Cloud-Optimized GeoTIFF via HTTP byte-ranges."""
    th, tw = target_hw
    dst_transform = from_bounds(grid.minx, grid.miny, grid.maxx, grid.maxy, tw, th)
    dst_crs = f"EPSG:{grid.crs_epsg}"
    with rasterio.Env(**GDAL_COG_ENV):
        with rasterio.open(href) as src:
            with WarpedVRT(
                src,
                crs=dst_crs,
                transform=dst_transform,
                width=tw,
                height=th,
                resampling=resampling,
            ) as vrt:
                data = vrt.read(band_index, out_dtype="float32")
    return np.nan_to_num(data, nan=0.0)


class WindowedSTACIngestor:
    """Queries INPE BDC & AWS Earth Search STAC catalogs and streams co-registered 10 m / 2.5 m windows."""

    def __init__(
        self,
        inpe_url: str = INPE_STAC_URL,
        earth_search_url: str = EARTH_SEARCH_STAC_URL,
    ) -> None:
        self.inpe_url = inpe_url
        self.earth_search_url = earth_search_url
        self._inpe_client: Client | None = None
        self._es_client: Client | None = None

    @property
    def inpe(self) -> Client:
        if self._inpe_client is None:
            self._inpe_client = Client.open(self.inpe_url)
        return self._inpe_client

    @property
    def earth_search(self) -> Client:
        if self._es_client is None:
            self._es_client = Client.open(self.earth_search_url)
        return self._es_client

    def fetch_s2_window(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        datetime_range: str,
        grid: ChipGridSpec,
        max_cloud: float = 40.0,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Fetch 14-ch Sentinel-2 tensor (14, 128, 128) and cloud prob (128, 128) from Earth Search or INPE BDC."""
        low_hw = grid.low_res_shape
        # Prefer Earth Search COGs for rapid global S2 L2A range-reads, with INPE BDC S2-16D-2 / S2_L2A-1 fallback
        item = self._search_best_item(
            client=self.earth_search,
            collections=["sentinel-2-c1-l2a", "sentinel-2-l2a"],
            bbox=bbox_wgs84,
            datetime_range=datetime_range,
            max_cloud=max_cloud,
        )
        use_es_keys = True
        if item is None:
            use_es_keys = False
            item = self._search_best_item(
                client=self.inpe,
                collections=["S2-16D-2", "S2_L2A-1"],
                bbox=bbox_wgs84,
                datetime_range=datetime_range,
                max_cloud=max_cloud,
            )
        if item is None:
            raise LookupError(f"No Sentinel-2 L2A item found for bbox={bbox_wgs84} in {datetime_range}")

        bands_10 = []
        for bname in S2_SR_BANDS:
            akey = EARTH_SEARCH_S2_ASSET_MAP[bname] if use_es_keys and EARTH_SEARCH_S2_ASSET_MAP[bname] in item.assets else bname
            href = item.assets[akey].href
            bands_10.append(read_cog_window_utm(href, grid, low_hw, Resampling.bilinear))

        s2_10ch = np.stack(bands_10, axis=0)
        s2_14ch = build_s2_14ch_tensor(s2_10ch)

        scl_key = "scl" if "scl" in item.assets else ("SCL" if "SCL" in item.assets else None)
        if scl_key:
            scl = read_cog_window_utm(item.assets[scl_key].href, grid, low_hw, Resampling.nearest)
            cloud_prob = scl_to_cloud_probability(scl)
        else:
            cloud_prob = np.zeros(low_hw, dtype=np.float32)

        return s2_14ch, cloud_prob, f"{item.collection_id}:{item.id}"

    def fetch_cbers4a_wpm_window(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        datetime_range: str,
        grid: ChipGridSpec,
        s2_nir_10m: np.ndarray | None = None,
        prefer_cog_fused: bool = True,
    ) -> tuple[np.ndarray | None, str]:
        """Fetch INPE CBERS-4A WPM 2 m imagery as (4, 512, 512) [B, G, R, NIR] @ 2.5 m.

        By default streams INPE's tiled Cloud-Optimized GeoTIFF (`CB4A-WPM-PCA-FUSED-1`, <2 s byte-range read)
        and Gram-Schmidt sharpens the NIR channel (`s2_nir_10m` or `BAND4`) using 2 m CBERS-4A luminance.
        """
        high_hw = grid.high_res_shape
        low_ms_hw = (high_hw[0] // 3, high_hw[1] // 3)

        if prefer_cog_fused:
            try:
                search_cog = self.inpe.search(
                    collections=["CB4A-WPM-PCA-FUSED-1"],
                    bbox=list(bbox_wgs84),
                    datetime=datetime_range,
                    method="GET",
                    max_items=4,
                )
                for item in search_cog.items():
                    asset_key = "tci" if "tci" in item.assets else ("rgb" if "rgb" in item.assets else None)
                    if asset_key is None:
                        continue
                    href = item.assets[asset_key].href
                    r = read_cog_window_utm(href, grid, high_hw, Resampling.bilinear, band_index=1)
                    if float(np.max(r)) <= 0.0:
                        continue
                    g = read_cog_window_utm(href, grid, high_hw, Resampling.bilinear, band_index=2)
                    b = read_cog_window_utm(href, grid, high_hw, Resampling.bilinear, band_index=3)
                    bgr_norm = normalize_cbers_dn(np.stack([b, g, r], axis=0), bit_depth=8)
                    pan_proxy = 0.20 * bgr_norm[0] + 0.42 * bgr_norm[1] + 0.38 * bgr_norm[2]
                    if s2_nir_10m is not None:
                        nir_up = upsample_ms_to_pan(s2_nir_10m[np.newaxis], high_hw)[0]
                        nir_sharp = gram_schmidt_pansharpen(
                            pan_proxy,
                            np.stack([bgr_norm[0], bgr_norm[1], bgr_norm[2], nir_up], axis=0),
                        )[3:4]
                    else:
                        nir_sharp = pan_proxy[np.newaxis, :, :]
                    return np.concatenate([bgr_norm, np.clip(nir_sharp, 0.0, 1.0)], axis=0), f"CB4A-WPM-PCA-FUSED-1:{item.id}"
            except Exception as exc:
                warnings.warn(f"INPE CB4A-WPM-PCA-FUSED-1 COG query skipped ({exc}).", stacklevel=2)
                return None, "missing"
            return None, "missing"

        try:
            search = self.inpe.search(
                collections=["CB4A-WPM-L4-DN-1"],
                bbox=list(bbox_wgs84),
                datetime=datetime_range,
                method="GET",
                max_items=4,
            )
            items = list(search.items())
        except Exception as exc:
            warnings.warn(f"INPE CBERS-4A STAC query failed ({exc}); falling back to modality dropout.", stacklevel=2)
            return None, "missing"

        for item in items:
            if all(k in item.assets for k in ("BAND0", "BAND1", "BAND2", "BAND3", "BAND4")):
                pan = read_cog_window_utm(item.assets["BAND0"].href, grid, high_hw, Resampling.bilinear)
                if float(np.max(pan)) <= 0.0:
                    continue
                ms = np.stack(
                    [
                        read_cog_window_utm(item.assets[f"BAND{b}"].href, grid, low_ms_hw, Resampling.bilinear)
                        for b in (1, 2, 3, 4)
                    ],
                    axis=0,
                )
                fused = gram_schmidt_pansharpen(pan, ms)
                return normalize_cbers_dn(fused), f"CB4A-WPM-L4-DN-1:{item.id}"
        return None, "missing"

    def fetch_s1_rtc_window(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        datetime_range: str,
        grid: ChipGridSpec,
        slope_deg: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, str]:
        """Fetch Sentinel-1 RTC Gamma0 VV/VH + layover_shadow_mask + local_incidence_angle @ 10 m.

        Uses Microsoft Planetary Computer `sentinel-1-rtc` (100% Brazil coverage, free public SAS signing)
        with INPE BDC `sentinel-1-rtc-1` fallback.
        """
        low_hw = grid.low_res_shape
        default_ls = (slope_deg > 38.0).astype(np.float32) if slope_deg is not None else np.zeros(low_hw, dtype=np.float32)
        default_inc = (
            np.clip(38.0 - 0.35 * slope_deg, 15.0, 65.0).astype(np.float32)
            if slope_deg is not None
            else np.full(low_hw, 38.0, dtype=np.float32)
        )

        # 1. Primary: Microsoft Planetary Computer sentinel-1-rtc (100% Brazil 6-12 day RTC coverage)
        try:
            import planetary_computer as pc

            mpc = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
            search_mpc = mpc.search(
                collections=["sentinel-1-rtc"],
                bbox=list(bbox_wgs84),
                datetime=datetime_range,
                max_items=4,
            )
            for item in search_mpc.items():
                if "vv" in item.assets and "vh" in item.assets:
                    try:
                        vv = read_cog_window_utm(item.assets["vv"].href, grid, low_hw, Resampling.bilinear)
                        vh = read_cog_window_utm(item.assets["vh"].href, grid, low_hw, Resampling.bilinear)
                    except Exception:
                        continue
                    if float(np.max(vv)) <= 0.0:
                        continue
                    return build_s1_rtc_tensor(vv, vh), default_ls, default_inc, f"mpc:sentinel-1-rtc:{item.id}"
        except Exception:
            pass

        # 2. Secondary: INPE BDC sentinel-1-rtc-1
        try:
            search = self.inpe.search(
                collections=["sentinel-1-rtc-1"],
                bbox=list(bbox_wgs84),
                datetime=datetime_range,
                method="GET",
                max_items=4,
            )
            items = list(search.items())
        except Exception:
            items = []

        for item in items:
            if "Gamma0_VV" in item.assets and "Gamma0_VH" in item.assets:
                try:
                    vv = read_cog_window_utm(item.assets["Gamma0_VV"].href, grid, low_hw, Resampling.bilinear)
                    vh = read_cog_window_utm(item.assets["Gamma0_VH"].href, grid, low_hw, Resampling.bilinear)
                except Exception:
                    continue
                if float(np.max(vv)) <= 0.0:
                    continue
                ls = (
                    read_cog_window_utm(item.assets["layover_shadow_mask"].href, grid, low_hw, Resampling.nearest)
                    if "layover_shadow_mask" in item.assets
                    else default_ls
                )
                inc = (
                    read_cog_window_utm(item.assets["local_incidence_angle"].href, grid, low_hw, Resampling.bilinear)
                    if "local_incidence_angle" in item.assets
                    else default_inc
                )
                return build_s1_rtc_tensor(vv, vh), ls, inc, f"sentinel-1-rtc-1:{item.id}"
        return None, default_ls, default_inc, "missing"

    def fetch_dem_window(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        grid: ChipGridSpec,
    ) -> tuple[np.ndarray, str]:
        """Fetch Copernicus GLO-30 DEM elevation (meters) resampled to 10 m UTM grid."""
        low_hw = grid.low_res_shape
        try:
            search = self.earth_search.search(
                collections=["cop-dem-glo-30"],
                bbox=list(bbox_wgs84),
                max_items=2,
            )
            items = list(search.items())
            if items and "data" in items[0].assets:
                dem = read_cog_window_utm(items[0].assets["data"].href, grid, low_hw, Resampling.bilinear)
                return dem, f"cop-dem-glo-30:{items[0].id}"
        except Exception as exc:
            warnings.warn(f"DEM STAC fetch failed ({exc}); using flat fallback DEM.", stacklevel=2)
        return np.zeros(low_hw, dtype=np.float32), "fallback_flat"

    def build_bitemporal_chip(
        self,
        sector_id: str,
        grid: ChipGridSpec,
        bbox_wgs84: tuple[float, float, float, float],
        sector_mask: np.ndarray,
        buffer_mask: np.ndarray,
        t1_range: str,
        t2_range: str,
        cbers_t1_range: str | None = None,
        cbers_t2_range: str | None = None,
    ) -> MultiModalBiTemporalChip:
        """Assemble a full co-registered bi-temporal multi-modal chip from live STAC endpoints."""
        low_hw = grid.low_res_shape
        high_hw = grid.high_res_shape

        s2_t1, cloud_t1, prov_s2_t1 = self.fetch_s2_window(bbox_wgs84, t1_range, grid)
        s2_t2, cloud_t2, prov_s2_t2 = self.fetch_s2_window(bbox_wgs84, t2_range, grid)

        dem, prov_dem = self.fetch_dem_window(bbox_wgs84, grid)
        terrain = compute_terrain_priors(dem, gsd_m=grid.low_res_gsd)

        s1_t1, ls_t1, inc_t1, prov_s1_t1 = self.fetch_s1_rtc_window(
            bbox_wgs84, t1_range, grid, slope_deg=terrain["slope_deg"]
        )
        s1_t2, ls_t2, inc_t2, prov_s1_t2 = self.fetch_s1_rtc_window(
            bbox_wgs84, t2_range, grid, slope_deg=terrain["slope_deg"]
        )
        has_s1 = s1_t1 is not None and s1_t2 is not None
        if s1_t1 is None:
            s1_t1 = np.zeros((3, *low_hw), dtype=np.float32)
        if s1_t2 is None:
            s1_t2 = np.zeros((3, *low_hw), dtype=np.float32)

        meta_t1 = build_tl_cmg_metadata(cloud_t1, ls_t1, inc_t1, terrain["sin_slope"], terrain["norm_twi"])
        meta_t2 = build_tl_cmg_metadata(cloud_t2, ls_t2, inc_t2, terrain["sin_slope"], terrain["norm_twi"])

        cbers_t1, prov_cb_t1 = self.fetch_cbers4a_wpm_window(
            bbox_wgs84, cbers_t1_range or t1_range, grid, s2_nir_10m=s2_t1[6]
        )
        cbers_t2, prov_cb_t2 = self.fetch_cbers4a_wpm_window(
            bbox_wgs84, cbers_t2_range or t2_range, grid, s2_nir_10m=s2_t2[6]
        )
        has_cb_t1 = cbers_t1 is not None
        has_cb_t2 = cbers_t2 is not None

        if cbers_t1 is None:
            cbers_t1 = np.zeros((4, *high_hw), dtype=np.float32)
        if cbers_t2 is None:
            cbers_t2 = np.zeros((4, *high_hw), dtype=np.float32)
            # Fall back to S2 BGR-NIR bicubic Sobel edges when CBERS-4A T2 is absent
            s2_bgrn = np.stack([s2_t2[0], s2_t2[1], s2_t2[2], s2_t2[6]], axis=0)
            from vigia_risco.data.pansharpen import upsample_ms_to_pan
            cbers_edge_t2 = compute_sobel_edge_prior(upsample_ms_to_pan(s2_bgrn, high_hw))
        else:
            cbers_edge_t2 = compute_sobel_edge_prior(cbers_t2)

        return MultiModalBiTemporalChip(
            sector_id=sector_id,
            grid=grid,
            s2_t1=s2_t1,
            s2_t2=s2_t2,
            s1_t1=s1_t1,
            s1_t2=s1_t2,
            meta_t1=meta_t1,
            meta_t2=meta_t2,
            cbers_t1=cbers_t1,
            cbers_t2=cbers_t2,
            cbers_edge_t2=cbers_edge_t2,
            dem_slope_deg=terrain["slope_deg"],
            dem_norm_twi=terrain["norm_twi"],
            sector_mask=sector_mask,
            buffer_mask=buffer_mask,
            has_cbers_t1=has_cb_t1,
            has_cbers_t2=has_cb_t2,
            has_s1=has_s1,
            provenance={
                "s2_t1": prov_s2_t1,
                "s2_t2": prov_s2_t2,
                "s1_t1": prov_s1_t1,
                "s1_t2": prov_s1_t2,
                "cbers_t1": prov_cb_t1,
                "cbers_t2": prov_cb_t2,
                "dem": prov_dem,
            },
        )

    @staticmethod
    def _search_best_item(
        client: Client,
        collections: list[str],
        bbox: tuple[float, float, float, float],
        datetime_range: str,
        max_cloud: float,
    ) -> Any | None:
        try:
            search = client.search(
                collections=collections,
                bbox=list(bbox),
                datetime=datetime_range,
                max_items=15,
            )
            items = list(search.items())
        except Exception:
            return None
        if not items:
            return None
        scored = []
        for it in items:
            cc = float(it.properties.get("eo:cloud_cover", 50.0))
            if cc <= max_cloud or len(items) == 1:
                scored.append((cc, it))
        if not scored:
            scored = [(float(it.properties.get("eo:cloud_cover", 50.0)), it) for it in items]
        scored.sort(key=lambda pair: pair[0])
        return scored[0][1]


def make_synthetic_bitemporal_chip(
    sector_id: str,
    grid: ChipGridSpec,
    sector_mask: np.ndarray,
    buffer_mask: np.ndarray,
    seed: int = 42,
) -> tuple[MultiModalBiTemporalChip, np.ndarray]:
    """Generate a physically realistic synthetic hillside bi-temporal chip + 4-class ground truth @ 2.5 m."""
    rng = np.random.default_rng(seed)
    low_h, low_w = grid.low_res_shape
    high_h, high_w = grid.high_res_shape

    # Sloping hillside DEM (15° to 38° gradient)
    yy, xx = np.meshgrid(np.linspace(0, 1, low_h), np.linspace(0, 1, low_w), indexing="ij")
    dem = (120.0 + 260.0 * yy + 35.0 * np.sin(3.5 * xx) + rng.normal(0, 1.5, (low_h, low_w))).astype(np.float32)
    terrain = compute_terrain_priors(dem, gsd_m=grid.low_res_gsd)

    # Vegetated baseline Sentinel-2 T1 (high NIR B08/B8A, low Red/SWIR)
    s2_10_t1 = np.zeros((10, low_h, low_w), dtype=np.float32)
    s2_10_t1[0:3] = rng.uniform(0.03, 0.08, (3, low_h, low_w))   # BGR
    s2_10_t1[3:6] = rng.uniform(0.10, 0.22, (3, low_h, low_w))   # Red-Edge
    s2_10_t1[6:8] = rng.uniform(0.28, 0.44, (2, low_h, low_w))   # NIR
    s2_10_t1[8:10] = rng.uniform(0.10, 0.18, (2, low_h, low_w))  # SWIR

    s2_10_t2 = s2_10_t1.copy() + rng.normal(0, 0.008, s2_10_t1.shape).astype(np.float32)

    # Ground-truth semantic change @ 2.5m: 1=+Edificacao, 2=+Corte/Solo, 3=+Cicatriz
    label_512 = np.zeros((high_h, high_w), dtype=np.int64)
    active_zone = (sector_mask > 0) | (buffer_mask > 0)
    ys, xs = np.where(active_zone)
    if len(ys) > 100:
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        cy, cx = high_h // 2, high_w // 2

    # Inject sub-hectare roof expansion blocks (Class 1)
    label_512[max(cy - 24, 0) : min(cy - 6, high_h), max(cx - 28, 0) : min(cx - 4, high_w)] = 1
    # Inject upslope bare-soil cut (Class 2)
    label_512[max(cy + 10, 0) : min(cy + 34, high_h), max(cx - 10, 0) : min(cx + 30, high_w)] = 2
    # Inject translational landslide scar strip (Class 3)
    label_512[max(cy - 18, 0) : min(cy + 18, high_h), max(cx + 34, 0) : min(cx + 46, high_w)] = 3

    # Project 2.5m changes onto 10m S2 T2 reflectance and 2.5m CBERS-4A WPM
    label_128 = label_512.reshape(low_h, 4, low_w, 4).max(axis=(1, 3))
    built_10 = label_128 == 1
    cut_10 = label_128 == 2
    scar_10 = label_128 == 3

    # Class 1 roofs: high visible + high SWIR1 (NDBI spike), low NIR
    s2_10_t2[0:3, built_10] = 0.24
    s2_10_t2[6:8, built_10] = 0.16
    s2_10_t2[8:10, built_10] = 0.34

    # Class 2 lateritic soil cut: elevated Red + SWIR (BSI spike), sharp NIR drop
    s2_10_t2[2, cut_10] = 0.26
    s2_10_t2[6:8, cut_10] = 0.13
    s2_10_t2[8:10, cut_10] = 0.31

    # Class 3 wet scar: bare saprolite/moisture
    s2_10_t2[1:3, scar_10] = 0.20
    s2_10_t2[6:8, scar_10] = 0.09
    s2_10_t2[8:10, scar_10] = 0.14

    s2_t1 = build_s2_14ch_tensor(np.clip(s2_10_t1, 0.01, 0.99))
    s2_t2 = build_s2_14ch_tensor(np.clip(s2_10_t2, 0.01, 0.99))

    # High-res 2.5m CBERS-4A WPM (B, G, R, NIR) with sharp roof & cut boundaries
    cbers_t1 = np.zeros((4, high_h, high_w), dtype=np.float32)
    cbers_t1[0:3] = rng.uniform(0.05, 0.11, (3, high_h, high_w))
    cbers_t1[3] = rng.uniform(0.32, 0.48, (high_h, high_w))
    cbers_t2 = cbers_t1.copy()
    cbers_t2[0:3, label_512 == 1] = 0.42
    cbers_t2[3, label_512 == 1] = 0.18
    cbers_t2[2, label_512 == 2] = 0.38
    cbers_t2[3, label_512 == 2] = 0.14
    cbers_t2[0:3, label_512 == 3] = 0.28
    cbers_t2[3, label_512 == 3] = 0.08
    cbers_edge_t2 = compute_sobel_edge_prior(cbers_t2)

    # Sentinel-1 RTC backscatter (double-bounce increase on new buildings, rough depolarized scar)
    vv_t1 = rng.uniform(0.06, 0.12, (low_h, low_w)).astype(np.float32)
    vh_t1 = rng.uniform(0.015, 0.035, (low_h, low_w)).astype(np.float32)
    vv_t2, vh_t2 = vv_t1.copy(), vh_t1.copy()
    vv_t2[built_10] *= 2.8
    vh_t2[cut_10 | scar_10] *= 0.55

    s1_t1 = build_s1_rtc_tensor(vv_t1, vh_t1)
    s1_t2 = build_s1_rtc_tensor(vv_t2, vh_t2)

    cloud_t1 = np.zeros((low_h, low_w), dtype=np.float32)
    cloud_t2 = np.clip(rng.uniform(0.0, 0.25, (low_h, low_w)), 0.0, 1.0).astype(np.float32)
    layover = (terrain["slope_deg"] > 40.0).astype(np.float32)
    inc_deg = (38.0 - 0.3 * terrain["slope_deg"]).astype(np.float32)

    meta_t1 = build_tl_cmg_metadata(cloud_t1, layover, inc_deg, terrain["sin_slope"], terrain["norm_twi"])
    meta_t2 = build_tl_cmg_metadata(cloud_t2, layover, inc_deg, terrain["sin_slope"], terrain["norm_twi"])

    chip = MultiModalBiTemporalChip(
        sector_id=sector_id,
        grid=grid,
        s2_t1=s2_t1,
        s2_t2=s2_t2,
        s1_t1=s1_t1,
        s1_t2=s1_t2,
        meta_t1=meta_t1,
        meta_t2=meta_t2,
        cbers_t1=cbers_t1,
        cbers_t2=cbers_t2,
        cbers_edge_t2=cbers_edge_t2,
        dem_slope_deg=terrain["slope_deg"],
        dem_norm_twi=terrain["norm_twi"],
        sector_mask=sector_mask,
        buffer_mask=buffer_mask,
        has_cbers_t1=True,
        has_cbers_t2=True,
        has_s1=True,
        provenance={"mode": "synthetic_benchmark_generator"},
    )
    return chip, label_512
