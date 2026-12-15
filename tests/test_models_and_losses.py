"""Unit tests for VigIA-Net (SAM 2.1 Hiera LoRA + SIMA + TL-CMG + CBERS-4A), baselines, losses, and trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from vigia_risco.config import ABLATIONS_CONFIG_PATH
from vigia_risco.data.dataset import BRRiscoCDDataset, save_chip_npz
from vigia_risco.data.sgb_client import build_sector_grid_and_masks, make_demo_sectors
from vigia_risco.data.stac_ingestor import make_synthetic_bitemporal_chip
from vigia_risco.losses.change_losses import VigIADecoupledLoss
from vigia_risco.models.baselines import SpectralIndexRFBaseline, build_experiment_model
from vigia_risco.models.lora import count_parameters, merge_all_lora_layers
from vigia_risco.models.vigia_net import VigIANet
from vigia_risco.trainer import VigIATrainer


def _make_dummy_inputs(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "s2_t1": torch.rand(batch_size, 14, 128, 128),
        "s2_t2": torch.rand(batch_size, 14, 128, 128),
        "s1_t1": torch.rand(batch_size, 3, 128, 128),
        "s1_t2": torch.rand(batch_size, 3, 128, 128),
        "meta_t1": torch.rand(batch_size, 5, 128, 128),
        "meta_t2": torch.rand(batch_size, 5, 128, 128),
        "cbers_t1": torch.rand(batch_size, 4, 512, 512),
        "cbers_t2": torch.rand(batch_size, 4, 512, 512),
        "cbers_avail": torch.tensor([[1.0, 1.0], [1.0, 0.0]])[:batch_size],
    }


def test_vigia_net_parameter_efficiency_forward_backward_and_lora_merge() -> None:
    model = VigIANet(pretrained_backbone=False)
    stats = count_parameters(model)
    # SAM 2.1 Hiera-Small ~35M frozen + adapters/LoRA/decoder -> < 18% trainable parameters
    assert stats["total"] > 25_000_000
    assert stats["trainable_pct"] < 18.0
    assert model.num_lora_layers > 20

    inputs = _make_dummy_inputs(batch_size=1)
    model.train()
    out = model(**inputs)
    assert out["binary_logits"].shape == (1, 1, 512, 512)
    assert out["semantic_logits"].shape == (1, 4, 512, 512)
    assert out["aux_edge_pred"].shape == (1, 1, 512, 512)
    assert out["sar_gate_t2"].shape == (1, 1, 128, 128)

    loss_fn = VigIADecoupledLoss()
    bin_tgt = (torch.rand(1, 1, 512, 512) > 0.95).float()
    sem_tgt = torch.randint(0, 4, (1, 512, 512))
    edge_tgt = torch.rand(1, 1, 512, 512)
    loss, breakdown = loss_fn(out, bin_tgt, sem_tgt, edge_tgt)
    loss.backward()
    assert np.isfinite(breakdown["loss_total"])

    # Verify layover mask physics directly on TL-CMG gate: setting layover=1 must zero out SAR gate
    meta_layover = inputs["meta_t2"].clone()
    meta_layover[:, 1, :, :] = 1.0
    _, gate_ls = model.tl_cmg(torch.rand(1, 96, 128, 128), inputs["s1_t2"], meta_layover)
    assert float(gate_ls.max()) == 0.0

    # Verify zero-overhead LoRA weight merging preserves exact forward logits
    model.eval()
    with torch.no_grad():
        pre_merge = model(**inputs)["semantic_logits"]
        merged_cnt = merge_all_lora_layers(model)
        assert merged_cnt == model.num_lora_layers
        post_merge = model(**inputs)["semantic_logits"]
    assert torch.allclose(pre_merge, post_merge, atol=1e-5)


def test_all_ablation_and_baseline_configs_build_and_forward() -> None:
    with open(ABLATIONS_CONFIG_PATH, "r", encoding="utf-8") as f:
        exps = yaml.safe_load(f)["experiments"]

    inputs = _make_dummy_inputs(batch_size=1)
    for exp_id, cfg in exps.items():
        if cfg["type"] == "spectral_rf":
            rf = SpectralIndexRFBaseline(n_estimators=10, max_samples_per_chip=128)
            sample = {
                "s2_t1": inputs["s2_t1"][0].numpy(),
                "s2_t2": inputs["s2_t2"][0].numpy(),
                "meta_t2": inputs["meta_t2"][0].numpy(),
                "semantic_label": np.random.randint(0, 4, (512, 512)),
            }
            rf.fit_chips([sample])
            pred = rf.predict_chip_512(sample["s2_t1"], sample["s2_t2"], sample["meta_t2"])
            assert pred.shape == (512, 512)
        else:
            m = build_experiment_model(cfg, pretrained=False).eval()
            with torch.no_grad():
                out = m(**inputs)
            assert out["semantic_logits"].shape == (1, 4, 512, 512), f"Failed shape on {exp_id}"


def test_trainer_end_to_end_step_and_eval(tmp_path: Path) -> None:
    gdf = make_demo_sectors().iloc[:1]
    paths = []
    for i, (_, row) in enumerate(gdf.iterrows()):
        grid, smask, bmask, _ = build_sector_grid_and_masks(row.geometry, row.sector_id)
        chip, gt = make_synthetic_bitemporal_chip(row.sector_id, grid, smask, bmask, seed=50 + i)
        paths.append(save_chip_npz(tmp_path / f"c{i}.npz", chip, gt, "PE_RECIFE", f"b{i}"))

    ds = BRRiscoCDDataset(paths, is_train=True)
    loader = DataLoader(ds, batch_size=1)
    model = VigIANet(backbone_name="sam2_hiera_tiny", pretrained_backbone=False, decoder_channels=64, lora_rank=8)
    trainer = VigIATrainer(model, grad_accum_steps=1, use_bf16=False)
    history = trainer.fit(loader, val_loader=loader, epochs=1, checkpoint_path=tmp_path / "best.pt")
    assert len(history) == 1
    assert "val_fg_mIoU" in history[0]
    assert (tmp_path / "best.pt").exists()
