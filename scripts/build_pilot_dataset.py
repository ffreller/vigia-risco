"""Parallel CPU builder for the 4-region BR-RiscoCD Pilot Benchmark (0.0 GPU units)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tarfile
import time
from typing import Any

from vigia_risco.data.dataset import save_chip_npz
from vigia_risco.data.sgb_client import SGBRiskClient, build_sector_grid_and_masks
from vigia_risco.data.silver_labels import generate_silver_change_mask
from vigia_risco.data.stac_ingestor import WindowedSTACIngestor

REGIONS = [
    ("PE_RECIFE", "PE"),
    ("RJ_SERRANA", "RJ"),
    ("SP_METRO_LITORAL", "SP"),
    ("MG_RMBH", "MG"),
]


def _process_one_sector(
    row_dict: dict[str, Any],
    geom: Any,
    region_key: str,
    uf: str,
    t1_range: str,
    t2_range: str,
    out_dir: Path,
) -> dict[str, Any] | None:
    sid = row_dict["sector_id"]
    npz_path = out_dir / f"{sid}.npz"
    grid, smask, bmask, wgs_box = build_sector_grid_and_masks(geom, sid)
    basin_block = f"{uf}_{int(grid.minx // 5000)}_{int(grid.miny // 5000)}"

    if npz_path.exists():
        return {
            "path": npz_path.name,
            "sector_id": sid,
            "region": region_key,
            "uf": uf,
            "municipio": row_dict.get("municipio", ""),
            "risk_level": row_dict.get("risk_level", "R3"),
            "sub_basin_id": basin_block,
            "cached": True,
        }

    ingestor = WindowedSTACIngestor()
    try:
        chip = ingestor.build_bitemporal_chip(
            sector_id=sid,
            grid=grid,
            bbox_wgs84=wgs_box,
            sector_mask=smask,
            buffer_mask=bmask,
            t1_range=t1_range,
            t2_range=t2_range,
        )
        silver = generate_silver_change_mask(chip)
        fg_px = int((silver > 0).sum())
        save_chip_npz(npz_path, chip, silver, region_key, basin_block)
        return {
            "path": npz_path.name,
            "sector_id": sid,
            "region": region_key,
            "uf": uf,
            "municipio": row_dict.get("municipio", ""),
            "risk_level": row_dict.get("risk_level", "R3"),
            "sub_basin_id": basin_block,
            "has_cbers_t1": chip.has_cbers_t1,
            "has_cbers_t2": chip.has_cbers_t2,
            "has_s1": chip.has_s1,
            "fg_pixels": fg_px,
        }
    except Exception as exc:
        print(f"  [skip] {region_key}/{sid}: {type(exc).__name__}: {exc}", flush=True)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-region BR-RiscoCD chips on CPU (0 GPU units)")
    parser.add_argument("--per-region", type=int, default=30, help="Target valid chips per Brazilian state")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent STAC byte-range threads")
    parser.add_argument("--t1", default="2022-05-01/2022-11-30", help="Baseline STAC interval")
    parser.add_argument("--t2", default="2026-05-01/2026-12-10", help="Recent STAC interval")
    parser.add_argument("--work-dir", default="outputs/br_riscocd_pilot120", help="Directory for .npz chips")
    parser.add_argument("--tar-out", default="outputs/br_riscocd_pilot120.tar", help="Output .tar bundle for Colab")
    args = parser.parse_args()

    t0 = time.perf_counter()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    sgb = SGBRiskClient(timeout=25)

    manifest: list[dict[str, Any]] = []
    for region_key, uf in REGIONS:
        # Fetch extra candidates so any cloud/STAC miss still leaves `per_region` clean chips
        cand_limit = max(args.per_region + 18, int(args.per_region * 1.5))
        gdf = sgb.fetch_risk_sectors(uf=uf, max_records=cand_limit)
        # Prioritize R4 (Muito Alto) and diverse municipalities
        gdf = gdf.sort_values(by=["risk_level", "staleness_years"], ascending=[False, False]).reset_index(drop=True)
        print(f"\n=== Region {region_key} ({uf}): fetched {len(gdf)} SGB candidates ===", flush=True)

        region_items: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for _, row in gdf.iterrows():
                rdict = row.drop(labels=["geometry"]).to_dict()
                fut = pool.submit(_process_one_sector, rdict, row.geometry, region_key, uf, args.t1, args.t2, work_dir)
                futs[fut] = rdict["sector_id"]

            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    region_items.append(res)
                    print(
                        f"  [{len(region_items):2d}/{args.per_region}] {res['sector_id']} "
                        f"(CBERS={res.get('has_cbers_t1')}/{res.get('has_cbers_t2')}, "
                        f"S1={res.get('has_s1')}, fg_px={res.get('fg_pixels', '-')})",
                        flush=True,
                    )
                    if len(region_items) >= args.per_region:
                        # Cancel remaining unstarted futures for this state
                        for pending in futs:
                            pending.cancel()
                        break

        manifest.extend(region_items[: args.per_region])
        print(f"--> Collected {len(region_items[: args.per_region])} chips for {region_key}", flush=True)

    manifest_path = work_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tar_path = Path(args.tar_out)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        tf.add(manifest_path, arcname="manifest.json")
        for item in manifest:
            p = work_dir / item["path"]
            if p.exists():
                tf.add(p, arcname=p.name)

    elapsed = time.perf_counter() - t0
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(
        f"\nDONE! Built {len(manifest)} real multi-sensor chips in {elapsed:.1f}s -> {tar_path} ({size_mb:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
