"""Unit tests for IAPV post-survey scoring, QField GeoPackage export, ONNX Runtime runner, and CLI."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np

from vigia_risco.cli import main as cli_main
from vigia_risco.data.sgb_client import build_sector_grid_and_masks, make_demo_sectors
from vigia_risco.data.stac_ingestor import make_synthetic_bitemporal_chip
from vigia_risco.export.onnx_runner import VigIAONNXRunner, export_vigia_to_onnx
from vigia_risco.models.vigia_net import VigIANet
from vigia_risco.scoring.iapv import compute_sector_iapv, vectorize_change_mask_wgs84


def test_iapv_monotonicity_and_vectorization() -> None:
    gdf = make_demo_sectors()
    row = gdf.iloc[0]
    grid, smask, bmask, _ = build_sector_grid_and_masks(row.geometry, row.sector_id)
    chip, gt = make_synthetic_bitemporal_chip(row.sector_id, grid, smask, bmask, seed=7)

    # Active encroachment inside R4 steep sector must yield higher IAPV than zero-change mask
    active_res = compute_sector_iapv(
        pred_sem_512=gt,
        sector_mask_512=smask,
        buffer_mask_512=bmask,
        dem_slope_deg_128=chip.dem_slope_deg,
        dem_norm_twi_128=chip.dem_norm_twi,
        sector_meta=row.to_dict(),
    )
    stable_res = compute_sector_iapv(
        pred_sem_512=np.zeros_like(gt),
        sector_mask_512=smask,
        buffer_mask_512=bmask,
        dem_slope_deg_128=chip.dem_slope_deg,
        dem_norm_twi_128=chip.dem_norm_twi,
        sector_meta=row.to_dict(),
    )
    assert active_res.iapv_score > 15.0
    assert stable_res.iapv_score == 0.0
    assert active_res.new_built_m2 > 0.0 and active_res.upslope_cut_m2 > 0.0

    polys = vectorize_change_mask_wgs84(gt, (smask > 0) | (bmask > 0), grid, row.sector_id)
    assert len(polys) >= 2
    assert set(polys["change_class_id"]).issubset({1, 2, 3})


def test_onnx_export_and_cpu_inference_runner(tmp_path: Path) -> None:
    # Use lightweight Tiny Hiera variant for fast unit-test ONNX graph export
    model = VigIANet(
        backbone_name="sam2_hiera_tiny",
        pretrained_backbone=False,
        decoder_channels=64,
        lora_rank=8,
    ).eval()

    onnx_file = export_vigia_to_onnx(model, tmp_path / "vigia_tiny.onnx", quantize_int8=False)
    assert onnx_file.exists()

    gdf = make_demo_sectors()
    row = gdf.iloc[0]
    grid, smask, bmask, _ = build_sector_grid_and_masks(row.geometry, row.sector_id)
    chip, _ = make_synthetic_bitemporal_chip(row.sector_id, grid, smask, bmask, seed=99)

    runner = VigIAONNXRunner(onnx_file)
    bin_prob, sem_pred = runner.predict_chip(chip)
    assert bin_prob.shape == (512, 512)
    assert sem_pred.shape == (512, 512)
    assert 0.0 <= float(bin_prob.min()) <= float(bin_prob.max()) <= 1.0


def test_cli_offline_audit_creates_qfield_geopackage_and_bulletin(tmp_path: Path) -> None:
    out_dir = tmp_path / "pe_audit"
    rc = cli_main(
        [
            "audit",
            "--uf",
            "PE",
            "--max-sectors",
            "2",
            "--offline-demo",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    gpkg = out_dir / "vigia_risco_auditoria_qfield.gpkg"
    bulletin = out_dir / "boletim_tecnico_defesa_civil.md"
    assert gpkg.exists() and bulletin.exists()

    ranked = gpd.read_file(gpkg, layer="setores_iapv_ranking")
    assert len(ranked) >= 1
    assert "iapv_score" in ranked.columns
    assert "Boletim Técnico de Triagem Pós-Vistoria" in bulletin.read_text(encoding="utf-8")
