"""Compressed float16 .npz BR-RiscoCD dataset, spatial sub-basin blocking, and LORO splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from vigia_risco.data.stac_ingestor import MultiModalBiTemporalChip


def save_chip_npz(
    out_path: str | Path,
    chip: MultiModalBiTemporalChip,
    label_512: np.ndarray,
    region: str,
    sub_basin_id: str,
) -> Path:
    """Serialize a co-registered multi-modal chip + label into a fast float16 compressed .npz archive."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(
        {
            "sector_id": chip.sector_id,
            "region": region,
            "sub_basin_id": sub_basin_id,
            "crs_epsg": chip.grid.crs_epsg,
            "bounds": [chip.grid.minx, chip.grid.miny, chip.grid.maxx, chip.grid.maxy],
            "has_cbers_t1": chip.has_cbers_t1,
            "has_cbers_t2": chip.has_cbers_t2,
            "has_s1": chip.has_s1,
            "provenance": chip.provenance,
        }
    )
    np.savez_compressed(
        path,
        s2_t1=chip.s2_t1.astype(np.float16),
        s2_t2=chip.s2_t2.astype(np.float16),
        s1_t1=chip.s1_t1.astype(np.float16),
        s1_t2=chip.s1_t2.astype(np.float16),
        meta_t1=chip.meta_t1.astype(np.float16),
        meta_t2=chip.meta_t2.astype(np.float16),
        cbers_t1=chip.cbers_t1.astype(np.float16),
        cbers_t2=chip.cbers_t2.astype(np.float16),
        cbers_edge_t2=chip.cbers_edge_t2.astype(np.float16),
        sector_mask=chip.sector_mask.astype(np.uint8),
        buffer_mask=chip.buffer_mask.astype(np.uint8),
        label=label_512.astype(np.uint8),
        metadata=np.array(meta_json),
    )
    return path


def create_spatial_block_splits(
    manifest: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Split chip paths by hydrological sub-basin ID so nearby sectors never leak across train/val/test."""
    basins: dict[str, list[str]] = {}
    for item in manifest:
        basins.setdefault(item["sub_basin_id"], []).append(str(item["path"]))

    basin_ids = sorted(basins.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(basin_ids)

    n = len(basin_ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0

    train_basins = set(basin_ids[:n_train])
    val_basins = set(basin_ids[n_train : n_train + n_val])
    test_basins = set(basin_ids[n_train + n_val :])

    return {
        "train": [p for b in train_basins for p in basins[b]],
        "val": [p for b in val_basins for p in basins[b]],
        "test": [p for b in test_basins for p in basins[b]],
    }


def create_loro_splits(
    manifest: list[dict[str, Any]],
    held_out_region: str,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Build Leave-One-Region-Out (LORO) zero-shot cross-biome splits (e.g. train RJ+SP+MG -> test PE)."""
    test_paths = [str(it["path"]) for it in manifest if it["region"] == held_out_region]
    source_items = [it for it in manifest if it["region"] != held_out_region]
    source_splits = create_spatial_block_splits(
        source_items,
        train_ratio=1.0 - val_fraction,
        val_ratio=val_fraction,
        seed=seed,
    )
    return {
        "train": source_splits["train"] + source_splits["test"],
        "val": source_splits["val"],
        "test": test_paths,
    }


class BRRiscoCDDataset(Dataset):
    """Multi-modal bi-temporal PyTorch Dataset with dihedral augmentations & CBERS-4A Modality Dropout."""

    def __init__(
        self,
        npz_paths: list[str | Path],
        is_train: bool = True,
        cbers_dropout_t1: float = 0.2,
        cbers_dropout_t2: float = 0.4,
        seed: int = 42,
    ) -> None:
        self.paths = [Path(p) for p in npz_paths]
        self.is_train = is_train
        self.cbers_dropout_t1 = cbers_dropout_t1
        self.cbers_dropout_t2 = cbers_dropout_t2
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        with np.load(self.paths[idx], allow_pickle=False) as d:
            s2_t1 = d["s2_t1"].astype(np.float32)
            s2_t2 = d["s2_t2"].astype(np.float32)
            s1_t1 = d["s1_t1"].astype(np.float32)
            s1_t2 = d["s1_t2"].astype(np.float32)
            meta_t1 = d["meta_t1"].astype(np.float32)
            meta_t2 = d["meta_t2"].astype(np.float32)
            cbers_t1 = d["cbers_t1"].astype(np.float32)
            cbers_t2 = d["cbers_t2"].astype(np.float32)
            cbers_edge_t2 = d["cbers_edge_t2"].astype(np.float32)
            sector_mask = d["sector_mask"].astype(np.float32)
            buffer_mask = d["buffer_mask"].astype(np.float32)
            label = d["label"].astype(np.int64)
            meta_info = json.loads(str(d["metadata"]))

        has_cb_t1 = float(bool(meta_info.get("has_cbers_t1", True)))
        has_cb_t2 = float(bool(meta_info.get("has_cbers_t2", True)))

        if self.is_train:
            # Synchronized dihedral D4 group flips/rotations across both 10m (128x128) and 2.5m (512x512) grids
            k = int(self.rng.integers(0, 4))
            flip = bool(self.rng.integers(0, 2))
            s2_t1, s2_t2, s1_t1, s1_t2, meta_t1, meta_t2 = [
                _dihedral_3d(arr, k, flip) for arr in (s2_t1, s2_t2, s1_t1, s1_t2, meta_t1, meta_t2)
            ]
            cbers_t1, cbers_t2, cbers_edge_t2 = [
                _dihedral_3d(arr, k, flip) for arr in (cbers_t1, cbers_t2, cbers_edge_t2)
            ]
            sector_mask, buffer_mask, label = [
                _dihedral_2d(arr, k, flip) for arr in (sector_mask, buffer_mask, label)
            ]

            # Modality Dropout trains VigIA-Net to output crisp 2.5m masks even when CBERS-4A T2 is unavailable
            if has_cb_t1 > 0.5 and self.rng.random() < self.cbers_dropout_t1:
                cbers_t1 = np.zeros_like(cbers_t1)
                has_cb_t1 = 0.0
            if has_cb_t2 > 0.5 and self.rng.random() < self.cbers_dropout_t2:
                cbers_t2 = np.zeros_like(cbers_t2)
                has_cb_t2 = 0.0

        binary_label = (label > 0).astype(np.float32)[np.newaxis, :, :]
        return {
            "sector_id": meta_info["sector_id"],
            "region": meta_info["region"],
            "s2_t1": torch.from_numpy(np.ascontiguousarray(s2_t1)),
            "s2_t2": torch.from_numpy(np.ascontiguousarray(s2_t2)),
            "s1_t1": torch.from_numpy(np.ascontiguousarray(s1_t1)),
            "s1_t2": torch.from_numpy(np.ascontiguousarray(s1_t2)),
            "meta_t1": torch.from_numpy(np.ascontiguousarray(meta_t1)),
            "meta_t2": torch.from_numpy(np.ascontiguousarray(meta_t2)),
            "cbers_t1": torch.from_numpy(np.ascontiguousarray(cbers_t1)),
            "cbers_t2": torch.from_numpy(np.ascontiguousarray(cbers_t2)),
            "cbers_avail": torch.tensor([has_cb_t1, has_cb_t2], dtype=torch.float32),
            "cbers_edge_t2": torch.from_numpy(np.ascontiguousarray(cbers_edge_t2)),
            "sector_mask": torch.from_numpy(np.ascontiguousarray(sector_mask)),
            "buffer_mask": torch.from_numpy(np.ascontiguousarray(buffer_mask)),
            "binary_label": torch.from_numpy(np.ascontiguousarray(binary_label)),
            "semantic_label": torch.from_numpy(np.ascontiguousarray(label)),
        }


def _dihedral_3d(arr: np.ndarray, k: int, flip: bool) -> np.ndarray:
    out = np.rot90(arr, k=k, axes=(1, 2))
    if flip:
        out = np.flip(out, axis=2)
    return out


def _dihedral_2d(arr: np.ndarray, k: int, flip: bool) -> np.ndarray:
    out = np.rot90(arr, k=k, axes=(0, 1))
    if flip:
        out = np.flip(out, axis=1)
    return out
