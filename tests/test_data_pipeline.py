"""Unit tests for VigIA-Risco data pipeline: UTM grid alignment, pan-sharpening, terrain, Silver labels, and splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from vigia_risco.data.dataset import (
    BRRiscoCDDataset,
    create_loro_splits,
    create_spatial_block_splits,
    save_chip_npz,
)
from vigia_risco.data.pansharpen import (
    compute_sobel_edge_prior,
    gram_schmidt_pansharpen,
    normalize_cbers_dn,
)
from vigia_risco.data.sgb_client import (
    build_sector_grid_and_masks,
    make_demo_sectors,
    sirgas2000_utm_epsg,
)
from vigia_risco.data.silver_labels import generate_silver_change_mask
from vigia_risco.data.spectral_terrain import (
    build_s1_rtc_tensor,
    build_s2_14ch_tensor,
    build_tl_cmg_metadata,
    compute_terrain_priors,
    scl_to_cloud_probability,
)
from vigia_risco.data.stac_ingestor import make_synthetic_bitemporal_chip


def test_sirgas2000_utm_and_exact_4x_grid() -> None:
    gdf = make_demo_sectors()
    assert len(gdf) == 4
    recife = gdf.iloc[0]
    assert sirgas2000_utm_epsg(recife.geometry.centroid.x, recife.geometry.centroid.y) == 31985

    grid, smask, bmask, wgs_box = build_sector_grid_and_masks(recife.geometry, recife.sector_id)
    assert grid.low_res_shape == (128, 128)
    assert grid.high_res_shape == (512, 512)
    assert grid.minx % 10.0 == 0.0 and grid.miny % 10.0 == 0.0
    assert smask.shape == (512, 512) and smask.sum() > 0
    assert bmask.shape == (512, 512) and bmask.sum() > 0
    assert np.sum((smask > 0) & (bmask > 0)) == 0
    assert len(wgs_box) == 4


def test_cbers4a_gram_schmidt_pansharpen_and_sobel() -> None:
    rng = np.random.default_rng(7)
    pan_2m = rng.uniform(100, 850, (512, 512)).astype(np.float32)
    ms_8m = rng.uniform(80, 750, (4, 160, 160)).astype(np.float32)
    fused = gram_schmidt_pansharpen(pan_2m, ms_8m)
    assert fused.shape == (4, 512, 512)
    normed = normalize_cbers_dn(fused, bit_depth=10)
    assert float(normed.min()) >= 0.0 and float(normed.max()) <= 1.0
    edges = compute_sobel_edge_prior(normed)
    assert edges.shape == (1, 512, 512)
    assert 0.0 <= float(edges.min()) <= float(edges.max()) <= 1.0


def test_spectral_indices_sar_and_terrain_priors() -> None:
    rng = np.random.default_rng(11)
    s2_raw = rng.uniform(200, 4500, (10, 128, 128)).astype(np.float32)
    s2_14 = build_s2_14ch_tensor(s2_raw)
    assert s2_14.shape == (14, 128, 128)
    assert 0.0 <= float(s2_14.min()) and float(s2_14.max()) <= 1.0

    scl = np.full((128, 128), 4, dtype=np.uint8)
    scl[10:25, 10:25] = 9  # High-prob cloud
    cprob = scl_to_cloud_probability(scl)
    assert cprob[17, 17] > 0.95 and cprob[90, 90] == 0.0

    s1 = build_s1_rtc_tensor(
        rng.uniform(0.02, 0.3, (128, 128)).astype(np.float32),
        rng.uniform(0.005, 0.08, (128, 128)).astype(np.float32),
    )
    assert s1.shape == (3, 128, 128)

    yy, _ = np.meshgrid(np.linspace(0, 300, 128), np.linspace(0, 300, 128), indexing="ij")
    terrain = compute_terrain_priors(yy.astype(np.float32), gsd_m=10.0)
    assert float(np.mean(terrain["slope_deg"])) > 10.0

    meta = build_tl_cmg_metadata(
        cprob,
        np.zeros((128, 128), dtype=np.float32),
        np.full((128, 128), 35.0, dtype=np.float32),
        terrain["sin_slope"],
        terrain["norm_twi"],
    )
    assert meta.shape == (5, 128, 128)


def test_dataset_serialization_silver_labels_and_loro_splits(tmp_path: Path) -> None:
    gdf = make_demo_sectors()
    manifest = []
    regions = ["PE_RECIFE", "RJ_SERRANA", "SP_METRO_LITORAL", "MG_RMBH"]

    for i, (_, row) in enumerate(gdf.iterrows()):
        grid, smask, bmask, _ = build_sector_grid_and_masks(row.geometry, row.sector_id)
        chip, gt = make_synthetic_bitemporal_chip(row.sector_id, grid, smask, bmask, seed=100 + i)
        silver = generate_silver_change_mask(chip)
        assert silver.shape == (512, 512)
        assert int((silver > 0).sum()) > 50

        out_npz = save_chip_npz(
            tmp_path / f"{row.sector_id}.npz",
            chip=chip,
            label_512=gt,
            region=regions[i],
            sub_basin_id=f"basin_{i}",
        )
        manifest.append({"path": str(out_npz), "region": regions[i], "sub_basin_id": f"basin_{i}"})

    splits = create_spatial_block_splits(manifest, train_ratio=0.5, val_ratio=0.25)
    assert set(splits["train"]).isdisjoint(splits["test"])

    loro = create_loro_splits(manifest, held_out_region="PE_RECIFE", val_fraction=0.33)
    assert len(loro["test"]) == 1 and "PE_DEMO" in loro["test"][0]
    assert all("PE_DEMO" not in p for p in loro["train"] + loro["val"])

    ds = BRRiscoCDDataset(loro["train"], is_train=True, cbers_dropout_t2=0.5)
    batch = next(iter(DataLoader(ds, batch_size=2)))
    assert batch["s2_t1"].shape == (2, 14, 128, 128)
    assert batch["cbers_t2"].shape == (2, 4, 512, 512)
    assert batch["semantic_label"].shape == (2, 512, 512)
