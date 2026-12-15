"""Live client for SGB/CPRM Official Geological & Hydrological Risk Sectors (18,936 R3/R4 polygons)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import ssl
import urllib.parse
import urllib.request
import warnings
from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform as shp_transform

from vigia_risco.config import ChipGridSpec

SGB_RISCO_URL = (
    "https://geoportal.sgb.gov.br/server/rest/services/gestaoterritorial/risco/FeatureServer/0"
)


def sirgas2000_utm_epsg(lon: float, lat: float) -> int:
    """Return SIRGAS 2000 UTM EPSG code (31978..31985 South or 31972..31976 North) for Brazil."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    if lat < 0:
        # SIRGAS 2000 / UTM zone 18S..25S -> EPSG:31978..31985
        if 18 <= zone <= 25:
            return 31960 + zone
        return 32700 + zone
    if 18 <= zone <= 22:
        return 31954 + zone
    return 32600 + zone


class SGBRiskClient:
    """Fetches and normalizes R3/R4 risk sectors from SGB's public ArcGIS REST FeatureServer."""

    def __init__(self, base_url: str = SGB_RISCO_URL, timeout: int = 20) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get_json(self, url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": "VigIA-Risco/0.1 (Research & Defesa Civil)"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            # SGB geoportal occasionally serves an ICP-Brasil intermediate cert missing from slim Linux bundles
            if "CERTIFICATE_VERIFY_FAILED" in str(exc):
                warnings.warn(
                    "ICP-Brasil/SGB TLS chain not in local bundle; retrying geoportal.sgb.gov.br with unverified context.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            raise

    def list_municipalities(self, uf: str) -> list[dict[str, Any]]:
        """List distinct SGB-mapped municipalities and risk-sector counts for a Brazilian state (UF)."""
        uf_clean = uf.strip().upper().replace("'", "")
        stats = json.dumps(
            [
                {
                    "statisticType": "count",
                    "onStatisticField": "objectid",
                    "outStatisticFieldName": "num_sectors",
                }
            ]
        )
        params = urllib.parse.urlencode(
            {
                "where": f"uf='{uf_clean}'",
                "groupByFieldsForStatistics": "municipio",
                "outStatistics": stats,
                "orderByFields": "num_sectors DESC",
                "f": "json",
            }
        )
        data = self._get_json(f"{self.base_url}/query?{params}")
        results = []
        for feat in data.get("features", []):
            attrs = feat.get("attributes", {})
            if attrs.get("municipio"):
                results.append(
                    {
                        "uf": uf_clean,
                        "municipio": attrs["municipio"],
                        "num_sectors": int(attrs.get("num_sectors", 0)),
                    }
                )
        return results

    def fetch_risk_sectors(
        self,
        uf: str | None = None,
        municipio: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        max_records: int = 200,
        reference_date: datetime | None = None,
    ) -> gpd.GeoDataFrame:
        """Fetch official SGB R3/R4 polygons as a normalized EPSG:4326 GeoDataFrame."""
        clauses = ["1=1"]
        if uf:
            uf_clean = uf.strip().upper().replace("'", "")
            clauses.append(f"UPPER(uf)='{uf_clean}'")
        if municipio:
            import unicodedata

            mun_base = municipio.strip().split("(")[0].strip().upper().replace("'", "''")
            mun_ascii = (
                "".join(c for c in unicodedata.normalize("NFKD", mun_base) if not unicodedata.combining(c))
                .strip()
            )
            if mun_ascii != mun_base:
                clauses.append(
                    f"(UPPER(municipio) LIKE '{mun_base}%' OR UPPER(municipio) LIKE '{mun_ascii}%')"
                )
            else:
                clauses.append(f"UPPER(municipio) LIKE '{mun_base}%'")

        query_params: dict[str, Any] = {
            "where": " AND ".join(clauses),
            "outFields": (
                "objectid,uf,municipio,num_setor,data_setor,local,"
                "tipolo_g1,tipolo_e1,cobrade_01,grau_vulne,grau_risco,"
                "num_edif,num_domi,num_pess,sug_interv"
            ),
            "outSR": "4326",
            "resultRecordCount": str(min(max_records, 1000)),
            "f": "geojson",
        }
        if bbox is not None:
            minx, miny, maxx, maxy = bbox
            query_params["geometry"] = f"{minx},{miny},{maxx},{maxy}"
            query_params["geometryType"] = "esriGeometryEnvelope"
            query_params["inSR"] = "4326"
            query_params["spatialRel"] = "esriSpatialRelIntersects"

        url = f"{self.base_url}/query?{urllib.parse.urlencode(query_params)}"
        geojson = self._get_json(url)
        features = geojson.get("features", [])
        if not features:
            return gpd.GeoDataFrame(columns=["sector_id", "geometry"], crs="EPSG:4326")

        rows = []
        ref_dt = reference_date or datetime.now(timezone.utc)
        for feat in features[:max_records]:
            geom_dict = feat.get("geometry")
            if not geom_dict:
                continue
            geom = shape(geom_dict)
            if geom.is_empty:
                continue
            props = feat.get("properties") or {}
            survey_dt = _parse_sgb_date(props.get("data_setor"))
            staleness_yrs = (
                max((ref_dt - survey_dt).days / 365.25, 0.0) if survey_dt is not None else 5.0
            )
            grau_raw = str(props.get("grau_risco") or "Alto").strip()
            risk_level = "R4" if "muito" in grau_raw.lower() or "r4" in grau_raw.lower() else "R3"
            cobrade = str(props.get("cobrade_01") or "11321").strip()
            hazard_family = "hydrological" if cobrade.startswith("12") else "mass_movement"
            uf_val = str(props.get("uf") or (uf or "BR")).upper()
            mun_val = str(props.get("municipio") or (municipio or "Unknown"))
            oid = props.get("objectid", len(rows) + 1)
            num_setor = str(props.get("num_setor") or f"SGB-{oid}")
            sector_id = f"{uf_val}_{oid}_{num_setor}".replace(" ", "_").replace("/", "-")

            rows.append(
                {
                    "sector_id": sector_id,
                    "objectid": oid,
                    "uf": uf_val,
                    "municipio": mun_val,
                    "num_setor": num_setor,
                    "local": str(props.get("local") or ""),
                    "survey_date": survey_dt.strftime("%Y-%m-%d") if survey_dt else "2020-01-01",
                    "staleness_years": round(staleness_yrs, 2),
                    "risk_level": risk_level,
                    "grau_risco": grau_raw,
                    "cobrade_01": cobrade,
                    "tipologia": str(props.get("tipolo_e1") or props.get("tipolo_g1") or ""),
                    "hazard_family": hazard_family,
                    "num_edif": _safe_int(props.get("num_edif")),
                    "num_domi": _safe_int(props.get("num_domi")),
                    "num_pess": _safe_int(props.get("num_pess")),
                    "sug_interv": str(props.get("sug_interv") or ""),
                    "geometry": geom,
                }
            )
        return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def build_sector_grid_and_masks(
    sector_geom_wgs84: Any,
    sector_id: str,
    extent_m: float = 1280.0,
    upslope_buffer_m: float = 100.0,
    low_res_gsd: float = 10.0,
    high_res_gsd: float = 2.5,
) -> tuple[ChipGridSpec, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Build exact 10 m-aligned UTM ChipGridSpec and rasterize 2.5 m sector + 100 m buffer masks.

    Returns:
        (grid_spec, sector_mask_512, buffer_mask_512, bbox_wgs84)
    """
    centroid = sector_geom_wgs84.centroid
    epsg = sirgas2000_utm_epsg(centroid.x, centroid.y)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

    geom_utm = shp_transform(to_utm.transform, sector_geom_wgs84)
    cx, cy = geom_utm.centroid.x, geom_utm.centroid.y
    half = extent_m / 2.0

    # Snap corner coordinates to exact multiples of low_res_gsd (10.0 m)
    minx = math.floor((cx - half) / low_res_gsd) * low_res_gsd
    miny = math.floor((cy - half) / low_res_gsd) * low_res_gsd
    maxx = minx + extent_m
    maxy = miny + extent_m

    grid = ChipGridSpec(
        sector_id=sector_id,
        crs_epsg=epsg,
        minx=minx,
        miny=miny,
        maxx=maxx,
        maxy=maxy,
        low_res_gsd=low_res_gsd,
        high_res_gsd=high_res_gsd,
    )

    high_h, high_w = grid.high_res_shape
    transform_high = from_bounds(minx, miny, maxx, maxy, high_w, high_h)
    buffered_utm = geom_utm.buffer(upslope_buffer_m)

    sector_mask = rasterize(
        [(geom_utm, 1)],
        out_shape=(high_h, high_w),
        transform=transform_high,
        fill=0,
        dtype=np.uint8,
    )
    ring_geom = buffered_utm.difference(geom_utm)
    buffer_mask = rasterize(
        [(ring_geom, 1)],
        out_shape=(high_h, high_w),
        transform=transform_high,
        fill=0,
        dtype=np.uint8,
    )

    utm_box = box(minx, miny, maxx, maxy)
    wgs_box = shp_transform(to_wgs.transform, utm_box).bounds
    return grid, sector_mask, buffer_mask, wgs_box


def make_demo_sectors() -> gpd.GeoDataFrame:
    """Create deterministic offline demo SGB sectors across the 4 Brazilian benchmark regions."""
    specs = [
        ("PE_DEMO_R4_01", "PE", "Recife", -34.9310, -8.1240, "R4", "11321", "Deslizamento planar em encosta", "2019-06-15", 64, 240),
        ("RJ_DEMO_R4_02", "RJ", "Petrópolis", -43.1825, -22.5120, "R4", "11321", "Escorregamento em talude íngreme", "2020-03-10", 52, 195),
        ("SP_DEMO_R4_03", "SP", "São Sebastião", -45.7280, -23.7760, "R4", "11331", "Corrida de massa / encosta Serra do Mar", "2021-09-20", 85, 310),
        ("MG_DEMO_R3_04", "MG", "Belo Horizonte", -43.9680, -19.9750, "R3", "11321", "Corte de talude em filito alterado", "2018-11-05", 41, 150),
    ]
    rows = []
    for sid, uf, mun, lon, lat, rlevel, cobrade, tip, sdate, nedif, npess in specs:
        d = 0.0014
        poly = Polygon(
            [
                (lon - d, lat - d * 0.7),
                (lon + d, lat - d * 0.5),
                (lon + d * 0.8, lat + d),
                (lon - d * 0.9, lat + d * 0.8),
            ]
        )
        rows.append(
            {
                "sector_id": sid,
                "objectid": len(rows) + 1,
                "uf": uf,
                "municipio": mun,
                "num_setor": sid,
                "local": f"Encosta {mun}",
                "survey_date": sdate,
                "staleness_years": 6.2,
                "risk_level": rlevel,
                "grau_risco": "Muito Alto" if rlevel == "R4" else "Alto",
                "cobrade_01": cobrade,
                "tipologia": tip,
                "hazard_family": "mass_movement",
                "num_edif": nedif,
                "num_domi": nedif,
                "num_pess": npess,
                "sug_interv": "Monitoramento contínuo, drenagem superficial e contenção de talude",
                "geometry": poly,
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def _parse_sgb_date(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        # ArcGIS REST timestamps are milliseconds since Unix epoch
        ts = float(val) / 1000.0 if abs(float(val)) > 1e10 else float(val)
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (ValueError, OSError):
            return None
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _safe_int(val: Any) -> int:
    try:
        return max(int(float(val)), 0)
    except (TypeError, ValueError):
        return 0
