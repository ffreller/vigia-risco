"""Command-line interface (`vigia-risco`) for municipal SGB + STAC auditing and ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

from vigia_risco.data.sgb_client import (
    SGBRiskClient,
    build_sector_grid_and_masks,
    make_demo_sectors,
)
from vigia_risco.data.silver_labels import generate_silver_change_mask
from vigia_risco.data.stac_ingestor import (
    WindowedSTACIngestor,
    make_synthetic_bitemporal_chip,
)
from vigia_risco.export.onnx_runner import VigIAONNXRunner, export_vigia_to_onnx
from vigia_risco.models.vigia_net import VigIANet
from vigia_risco.scoring.iapv import (
    SectorAuditResult,
    compute_sector_iapv,
    export_audit_deliverables,
    vectorize_change_mask_wgs84,
)


def run_municipal_audit(
    uf: str,
    municipio: str | None = None,
    t1_window: str = "2023-06-01/2023-10-31",
    t2_window: str = "2026-06-01/2026-11-30",
    max_sectors: int = 5,
    onnx_model_path: str | Path | None = None,
    out_dir: str | Path = "outputs/audit",
    offline_demo: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end SGB risk-sector audit using live STAC COGs (or offline demo) and export QField GeoPackage."""
    if offline_demo:
        sectors_gdf = make_demo_sectors()
        if uf:
            subset = sectors_gdf[sectors_gdf["uf"] == uf.upper()]
            if len(subset) > 0:
                sectors_gdf = subset.reset_index(drop=True)
    else:
        sgb = SGBRiskClient()
        sectors_gdf = sgb.fetch_risk_sectors(uf=uf, municipio=municipio, max_records=max_sectors)
        if len(sectors_gdf) == 0:
            raise LookupError(f"No SGB risk sectors found for uf={uf}, municipio={municipio}")

    sectors_gdf = sectors_gdf.iloc[:max_sectors].reset_index(drop=True)
    ingestor = None if offline_demo else WindowedSTACIngestor()
    onnx_runner = VigIAONNXRunner(onnx_model_path) if onnx_model_path is not None else None

    audit_results: list[SectorAuditResult] = []
    change_gdfs = []
    chips_cache = {}

    for idx, row in sectors_gdf.iterrows():
        sid = row["sector_id"]
        grid, smask, bmask, wgs_box = build_sector_grid_and_masks(row.geometry, sid)

        if offline_demo:
            chip, _ = make_synthetic_bitemporal_chip(sid, grid, smask, bmask, seed=42 + int(idx))
        else:
            assert ingestor is not None
            chip = ingestor.build_bitemporal_chip(
                sector_id=sid,
                grid=grid,
                bbox_wgs84=wgs_box,
                sector_mask=smask,
                buffer_mask=bmask,
                t1_range=t1_window,
                t2_range=t2_window,
            )

        if onnx_runner is not None:
            _, pred_sem = onnx_runner.predict_chip(chip)
        else:
            # Zero-shot physics-calibrated multi-sensor rule fallback when run prior to L4 checkpoint upload
            pred_sem = generate_silver_change_mask(chip)

        res = compute_sector_iapv(
            pred_sem_512=pred_sem,
            sector_mask_512=smask,
            buffer_mask_512=bmask,
            dem_slope_deg_128=chip.dem_slope_deg,
            dem_norm_twi_128=chip.dem_norm_twi,
            sector_meta=row.to_dict(),
        )
        audit_results.append(res)
        poly_gdf = vectorize_change_mask_wgs84(pred_sem, (smask > 0) | (bmask > 0), grid, sid)
        change_gdfs.append(poly_gdf)
        chips_cache[sid] = (chip, pred_sem)

    paths = export_audit_deliverables(
        out_dir=out_dir,
        sectors_gdf=sectors_gdf,
        audit_results=audit_results,
        change_polygons=change_gdfs,
        t1_window=t1_window,
        t2_window=t2_window,
    )
    return {
        "sectors_gdf": sectors_gdf,
        "results": sorted(audit_results, key=lambda r: r.iapv_score, reverse=True),
        "change_gdfs": change_gdfs,
        "chips_cache": chips_cache,
        "deliverables": paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vigia-risco",
        description="VigIA-Risco: Satellite Change Detection & IAPV Triage for Brazil's SGB Disaster Risk Zones",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-cities", help="List SGB-mapped municipalities in a Brazilian state (UF)")
    p_list.add_argument("--uf", required=True, help="2-letter Brazilian state code (e.g., PE, RJ, SP, MG, RS)")

    p_audit = sub.add_parser("audit", help="Run bi-temporal change audit on municipal SGB risk sectors")
    p_audit.add_argument("--uf", required=True, help="2-letter state UF (e.g. PE)")
    p_audit.add_argument("--municipio", default=None, help="Municipality name (e.g. 'Jaboatão dos Guararapes')")
    p_audit.add_argument("--t1", default="2023-07-01/2023-11-30", help="Baseline STAC datetime interval")
    p_audit.add_argument("--t2", default="2026-07-01/2026-11-30", help="Recent STAC datetime interval")
    p_audit.add_argument("--max-sectors", type=int, default=4, help="Maximum risk sectors to audit")
    p_audit.add_argument("--onnx", default=None, help="Optional trained VigIA-Net ONNX model path")
    p_audit.add_argument("--out-dir", default="outputs/audit", help="Output directory for QField GeoPackage & bulletin")
    p_audit.add_argument("--offline-demo", action="store_true", help="Run deterministic offline demo without network")

    p_onnx = sub.add_parser("export-onnx", help="Merge LoRA layers and export a trained VigIA-Net checkpoint to ONNX")
    p_onnx.add_argument("--checkpoint", default=None, help="Path to PyTorch .pt checkpoint (omit for fresh export test)")
    p_onnx.add_argument("--out", default="outputs/vigia_net.onnx", help="Destination .onnx path")
    p_onnx.add_argument("--quantize-int8", action="store_true", help="Apply dynamic QUInt8 weight quantization")

    args = parser.parse_args(argv)

    if args.command == "list-cities":
        cities = SGBRiskClient().list_municipalities(args.uf)
        print(json.dumps(cities[:25], ensure_ascii=False, indent=2))
        return 0

    if args.command == "audit":
        summary = run_municipal_audit(
            uf=args.uf,
            municipio=args.municipio,
            t1_window=args.t1,
            t2_window=args.t2,
            max_sectors=args.max_sectors,
            onnx_model_path=args.onnx,
            out_dir=args.out_dir,
            offline_demo=args.offline_demo,
        )
        for r in summary["results"]:
            print(
                f"[{r.risk_level}] {r.sector_id} | IAPV={r.iapv_score:5.1f} | "
                f"+Built={r.new_built_m2:.0f}m² +Cut={r.upslope_cut_m2:.0f}m² | {r.triage_tier}"
            )
        print(f"Saved QField GeoPackage -> {summary['deliverables']['gpkg']}")
        print(f"Saved Technical Bulletin -> {summary['deliverables']['bulletin']}")
        return 0

    if args.command == "export-onnx":
        model = VigIANet(pretrained_backbone=False)
        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            model.load_state_dict(state, strict=False)
        exported = export_vigia_to_onnx(model, args.out, quantize_int8=args.quantize_int8)
        print(f"Exported ONNX model -> {exported}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
