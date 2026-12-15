"""Índice de Agravamento Pós-Vistoria (IAPV), 2.5m vectorization, and QField GeoPackage / Bulletin export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import from_bounds
from scipy.ndimage import zoom
from shapely.geometry import shape
from shapely import transform as shp_transform_coords

from vigia_risco.config import CLASS_NAMES, ChipGridSpec


@dataclass
class SectorAuditResult:
    """Actionable post-survey aggravation metrics for a single SGB R3/R4 risk sector."""

    sector_id: str
    uf: str
    municipio: str
    risk_level: str
    survey_date: str
    staleness_years: float
    hazard_family: str
    num_pess: int
    sector_area_m2: float
    new_built_m2: float
    upslope_cut_m2: float
    scar_m2: float
    mean_slope_deg: float
    iapv_score: float
    triage_tier: str


def classify_triage_tier(iapv_score: float) -> str:
    if iapv_score >= 65.0:
        return "CRÍTICO — Vistoria Imediata (<72h)"
    if iapv_score >= 40.0:
        return "ALTO — Vistoria Prioritária Pré-Chuva"
    if iapv_score >= 15.0:
        return "MODERADO — Monitoramento Remoto"
    return "ESTÁVEL — Sem Agravamento Relevante"


def compute_sector_iapv(
    pred_sem_512: np.ndarray,
    sector_mask_512: np.ndarray,
    buffer_mask_512: np.ndarray,
    dem_slope_deg_128: np.ndarray,
    dem_norm_twi_128: np.ndarray,
    sector_meta: dict[str, Any],
    gsd_m: float = 2.5,
    r4_mult: float = 1.35,
    r3_mult: float = 1.00,
    alpha_built: float = 3.2,
    alpha_cut: float = 3.8,
    alpha_scar: float = 4.5,
    staleness_beta: float = 0.35,
) -> SectorAuditResult:
    """Aggregate 2.5 m semantic change predictions inside a risk sector + 100 m buffer into IAPV in [0, 100]."""
    px_area = gsd_m * gsd_m  # 6.25 m2
    in_sec = sector_mask_512 > 0
    in_zone = in_sec | (buffer_mask_512 > 0)

    sector_area_m2 = max(float(in_sec.sum()) * px_area, 100.0)

    slope_512 = zoom(dem_slope_deg_128.astype(np.float32), (4.0, 4.0), order=1)
    twi_512 = zoom(dem_norm_twi_128.astype(np.float32), (4.0, 4.0), order=1)
    sin_slope_512 = np.sin(np.radians(np.clip(slope_512, 0.0, 85.0)))

    built_px = (pred_sem_512 == 1) & in_zone
    cut_px = (pred_sem_512 == 2) & in_zone
    scar_px = (pred_sem_512 == 3) & in_zone

    new_built_m2 = float(built_px.sum()) * px_area
    raw_cut_m2 = float(cut_px.sum()) * px_area
    # Weight slope cuts by local steepness (1.0 base + 1.5 * sin(slope))
    weighted_cut_m2 = float(np.sum(cut_px * (1.0 + 1.5 * sin_slope_512))) * px_area
    scar_m2 = float(scar_px.sum()) * px_area

    risk_level = str(sector_meta.get("risk_level", "R3")).upper()
    w_risco = r4_mult if risk_level == "R4" else r3_mult

    staleness = max(float(sector_meta.get("staleness_years", 3.0)), 0.0)
    staleness_factor = 1.0 + staleness_beta * math.log1p(staleness)

    hazard_family = str(sector_meta.get("hazard_family", "mass_movement"))
    mean_slope = float(np.mean(slope_512[in_zone])) if np.any(in_zone) else float(np.mean(slope_512))
    mean_twi = float(np.mean(twi_512[in_zone])) if np.any(in_zone) else float(np.mean(twi_512))

    if hazard_family == "hydrological":
        phi_topo = 0.85 + 0.65 * mean_twi
    else:
        phi_topo = 0.80 + 0.90 * min(mean_slope / 35.0, 1.3)

    change_term = (
        alpha_built * (new_built_m2 / sector_area_m2)
        + alpha_cut * (weighted_cut_m2 / sector_area_m2)
        + alpha_scar * (scar_m2 / sector_area_m2)
    )

    raw_score = 100.0 * min(max(w_risco * change_term * staleness_factor * phi_topo, 0.0), 1.0)
    score = round(raw_score, 1)

    return SectorAuditResult(
        sector_id=str(sector_meta.get("sector_id", "UNKNOWN")),
        uf=str(sector_meta.get("uf", "BR")),
        municipio=str(sector_meta.get("municipio", "")),
        risk_level=risk_level,
        survey_date=str(sector_meta.get("survey_date", "2020-01-01")),
        staleness_years=round(staleness, 2),
        hazard_family=hazard_family,
        num_pess=int(sector_meta.get("num_pess", 0)),
        sector_area_m2=round(sector_area_m2, 1),
        new_built_m2=round(new_built_m2, 1),
        upslope_cut_m2=round(raw_cut_m2, 1),
        scar_m2=round(scar_m2, 1),
        mean_slope_deg=round(mean_slope, 1),
        iapv_score=score,
        triage_tier=classify_triage_tier(score),
    )


def vectorize_change_mask_wgs84(
    pred_sem_512: np.ndarray,
    zone_mask_512: np.ndarray,
    grid: ChipGridSpec,
    sector_id: str,
    min_area_m2: float = 25.0,
) -> gpd.GeoDataFrame:
    """Convert 2.5 m semantic change raster (512x512) inside risk sector + buffer into EPSG:4326 polygons."""
    high_h, high_w = grid.high_res_shape
    transform_utm = from_bounds(grid.minx, grid.miny, grid.maxx, grid.maxy, high_w, high_h)
    masked = np.where(zone_mask_512 > 0, pred_sem_512, 0).astype(np.int32)

    to_wgs = Transformer.from_crs(f"EPSG:{grid.crs_epsg}", "EPSG:4326", always_xy=True)
    records = []
    for geom_dict, val in shapes(masked, mask=(masked > 0), transform=transform_utm):
        cls_id = int(val)
        poly_utm = shape(geom_dict)
        area_m2 = float(poly_utm.area)
        if area_m2 < min_area_m2:
            continue
        poly_wgs = shp_transform_coords(
            poly_utm,
            lambda coords: np.column_stack(to_wgs.transform(coords[:, 0], coords[:, 1])),
        )
        records.append(
            {
                "sector_id": sector_id,
                "change_class_id": cls_id,
                "change_class": CLASS_NAMES.get(cls_id, f"Class {cls_id}"),
                "area_m2": round(area_m2, 1),
                "geometry": poly_wgs,
            }
        )
    if not records:
        return gpd.GeoDataFrame(
            columns=["sector_id", "change_class_id", "change_class", "area_m2", "geometry"],
            crs="EPSG:4326",
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")


def export_audit_deliverables(
    out_dir: str | Path,
    sectors_gdf: gpd.GeoDataFrame,
    audit_results: list[SectorAuditResult],
    change_polygons: list[gpd.GeoDataFrame],
    t1_window: str,
    t2_window: str,
) -> dict[str, Path]:
    """Export QField-compatible multi-layer GeoPackage (.gpkg) and Portuguese Technical Triage Bulletin (.md)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = target_dir / "vigia_risco_auditoria_qfield.gpkg"
    bulletin_path = target_dir / "boletim_tecnico_defesa_civil.md"

    results_by_id = {r.sector_id: asdict(r) for r in audit_results}
    ranked_rows = []
    for _, row in sectors_gdf.iterrows():
        sid = row["sector_id"]
        if sid in results_by_id:
            merged = {**row.to_dict(), **results_by_id[sid]}
            ranked_rows.append(merged)

    ranked_gdf = gpd.GeoDataFrame(ranked_rows, geometry="geometry", crs="EPSG:4326")
    ranked_gdf = ranked_gdf.sort_values(by="iapv_score", ascending=False).reset_index(drop=True)
    ranked_gdf.to_file(gpkg_path, layer="setores_iapv_ranking", driver="GPKG")

    non_empty_polys = [g for g in change_polygons if len(g) > 0]
    if non_empty_polys:
        import pandas as pd

        all_changes = gpd.GeoDataFrame(
            pd.concat(non_empty_polys, ignore_index=True), geometry="geometry", crs="EPSG:4326"
        )
        all_changes.to_file(gpkg_path, layer="poligonos_mudanca_2m5", driver="GPKG")

    # Write Defesa Civil Markdown Inspection Bulletin
    sorted_res = sorted(audit_results, key=lambda r: r.iapv_score, reverse=True)
    if sorted_res:
        clean_mun = sorted_res[0].municipio.split("(")[0].strip()
        city_label = f"{clean_mun} ({sorted_res[0].uf})"
    else:
        city_label = "Município Auditado"
    lines = [
        f"# Boletim Técnico de Triagem Pós-Vistoria — {city_label}",
        "",
        f"- **Janela Baseline ($T_1$):** `{t1_window}` | **Janela Recente ($T_2$):** `{t2_window}`",
        f"- **Setores Oficiais SGB Auditados:** `{len(sorted_res)}` | **Resolução da Máscara:** `2.5 m` (`VigIA-Net`)",
        f"- **Pacote GIS Offline (QGIS / QField):** `{gpkg_path.name}`",
        "",
        "## Fila Prioritária de Vistoria em Campo (Ordenada por `IAPV`)",
        "",
        "| Prioridade | Setor SGB | Grau | Última Vistoria | +Edificação (m²) | +Corte/Solo (m²) | +Cicatriz (m²) | Decliv. Média | IAPV | Triagem Operacional |",
        "|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(sorted_res, start=1):
        lines.append(
            f"| {rank} | `{r.sector_id}` | **{r.risk_level}** | {r.survey_date} ({r.staleness_years:.1f}a) | "
            f"{r.new_built_m2:.0f} | {r.upslope_cut_m2:.0f} | {r.scar_m2:.0f} | "
            f"{r.mean_slope_deg:.1f}° | **{r.iapv_score:.1f}** | {r.triage_tier} |"
        )

    bulletin_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"gpkg": gpkg_path, "bulletin": bulletin_path}
