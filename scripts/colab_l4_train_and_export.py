"""Headless Colab L4 GPU runner: full ablations (B0-B2, A1-A4), 4-fold LORO, CBERS dropout eval & ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from vigia_risco.config import ABLATIONS_CONFIG_PATH
from vigia_risco.data.dataset import (
    BRRiscoCDDataset,
    create_loro_splits,
    create_spatial_block_splits,
)
from vigia_risco.export.onnx_runner import export_vigia_to_onnx
from vigia_risco.losses.metrics import ChangeDetectionEvaluator
from vigia_risco.models.baselines import SpectralIndexRFBaseline, build_experiment_model
from vigia_risco.models.lora import count_parameters
from vigia_risco.trainer import VigIATrainer


def evaluate_cbers_dropout_robustness(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Compare VigIA-Net accuracy WITH vs WITHOUT T2 CBERS-4A at inference (Privileged Teacher test)."""
    model.eval()
    results = {}
    for mode_name, drop_t2 in (("with_cbers_t2", False), ("without_cbers_t2_s2_s1_only", True)):
        evaluator = ChangeDetectionEvaluator(num_classes=4)
        with torch.no_grad():
            for batch in test_loader:
                keys = ("s2_t1", "s2_t2", "s1_t1", "s1_t2", "meta_t1", "meta_t2", "cbers_t1", "cbers_t2", "cbers_avail")
                inputs = {k: batch[k].to(device, non_blocking=True) for k in keys}
                if drop_t2:
                    inputs["cbers_t2"] = torch.zeros_like(inputs["cbers_t2"])
                    inputs["cbers_avail"] = inputs["cbers_avail"].clone()
                    inputs["cbers_avail"][:, 1] = 0.0
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(**inputs)
                    bin_prob = torch.sigmoid(out["binary_logits"]).squeeze(1)
                    sem_prob = torch.softmax(out["semantic_logits"], dim=1)
                    fg_cls = torch.argmax(sem_prob[:, 1:, :, :], dim=1) + 1
                    pred_sem = torch.where(bin_prob >= 0.45, fg_cls, torch.zeros_like(fg_cls))
                evaluator.update(pred_sem.cpu().numpy().astype(np.int64), batch["semantic_label"].numpy().astype(np.int64))
        results[mode_name] = evaluator.compute()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VigIA-Net ablations, 4-fold LORO, and ONNX export on Colab L4")
    parser.add_argument("--tar-path", default="/content/br_riscocd_pilot120.tar")
    parser.add_argument("--data-dir", default="/content/br_riscocd")
    parser.add_argument("--out-dir", default="/content/vigia_results")
    parser.add_argument("--ablation-epochs", type=int, default=22)
    parser.add_argument("--loro-epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(args.tar_path, "r") as tf:
        tf.extractall(data_dir)

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest:
        item["path"] = str(data_dir / Path(item["path"]).name)
    print(f"Loaded {len(manifest)} chips on local NVMe: {data_dir}", flush=True)

    exp_suite = yaml.safe_load(ABLATIONS_CONFIG_PATH.read_text(encoding="utf-8"))
    splits = create_spatial_block_splits(manifest, train_ratio=0.70, val_ratio=0.15, seed=42)
    print(f"Spatial Block Splits -> train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}", flush=True)

    train_loader = DataLoader(BRRiscoCDDataset(splits["train"], is_train=True), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(BRRiscoCDDataset(splits["val"], is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(BRRiscoCDDataset(splits["test"], is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    ablation_rows: list[dict[str, Any]] = []
    best_full_ckpt = out_dir / "A4_vigia_net_full_best.pt"
    best_full_model: torch.nn.Module | None = None

    for exp_id, ecfg in exp_suite["experiments"].items():
        t_exp = time.perf_counter()
        print(f"\n=== [{exp_id}] {ecfg['description']} ===", flush=True)

        if ecfg["type"] == "spectral_rf":
            rf = SpectralIndexRFBaseline(n_estimators=80, max_samples_per_chip=1024)
            tr_chips = []
            for p in splits["train"]:
                with np.load(p, allow_pickle=False) as d:
                    tr_chips.append({"s2_t1": d["s2_t1"].astype(np.float32), "s2_t2": d["s2_t2"].astype(np.float32), "meta_t2": d["meta_t2"].astype(np.float32), "semantic_label": d["label"].astype(np.int64)})
            rf.fit_chips(tr_chips)
            ev = ChangeDetectionEvaluator(num_classes=4)
            for p in splits["test"]:
                with np.load(p, allow_pickle=False) as d:
                    pred = rf.predict_chip_512(d["s2_t1"].astype(np.float32), d["s2_t2"].astype(np.float32), d["meta_t2"].astype(np.float32))
                    ev.update(pred, d["label"].astype(np.int64))
            metrics = ev.compute()
            row = {"experiment": exp_id, "trainable_M": 0.0, "total_M": 0.0, "train_sec": round(time.perf_counter() - t_exp, 1), **metrics}
            ablation_rows.append(row)
            print("  Test metrics:", row, flush=True)
            continue

        model = build_experiment_model(ecfg, pretrained=True)
        pstats = count_parameters(model)
        ckpt_path = out_dir / f"{exp_id}_best.pt"
        trainer = VigIATrainer(model, device=device, lr=3e-4, backbone_lora_lr=1.5e-4, grad_accum_steps=2, use_bf16=True)
        trainer.fit(train_loader, val_loader=val_loader, epochs=args.ablation_epochs, checkpoint_path=ckpt_path)

        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"]
            model.load_state_dict(state, strict=False)
        metrics = trainer.evaluate(test_loader)
        row = {
            "experiment": exp_id,
            "trainable_M": round(pstats["trainable"] / 1e6, 2),
            "total_M": round(pstats["total"] / 1e6, 2),
            "train_sec": round(time.perf_counter() - t_exp, 1),
            **metrics,
        }
        ablation_rows.append(row)
        print("  Test metrics:", row, flush=True)

        if exp_id == "A4_vigia_net_full":
            best_full_model = model
        else:
            # Free non-primary checkpoints to keep download archive compact while keeping all metrics
            if ckpt_path.exists():
                ckpt_path.unlink()
            del model, trainer
            if device.type == "cuda":
                torch.cuda.empty_cache()

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(out_dir / "ablation_results.csv", index=False)
    print("\n=== Ablation Summary ===\n", df_ablation.to_string(index=False), flush=True)

    # Privileged Teacher CBERS-4A T2 Modality Dropout evaluation + ONNX export
    if best_full_model is not None:
        drop_eval = evaluate_cbers_dropout_robustness(best_full_model, test_loader, device)
        (out_dir / "cbers_dropout_eval.json").write_text(json.dumps(drop_eval, indent=2), encoding="utf-8")
        print("\n=== CBERS-4A T2 Modality Dropout Robustness ===\n", json.dumps(drop_eval, indent=2), flush=True)

        print("\nExporting LoRA-merged ONNX + Dynamic INT8 quantized model...", flush=True)
        onnx_fp32 = export_vigia_to_onnx(best_full_model, out_dir / "vigia_net.onnx", quantize_int8=False)
        onnx_int8 = export_vigia_to_onnx(best_full_model, out_dir / "vigia_net.onnx", quantize_int8=True)
        print(f"Exported ONNX: {onnx_fp32.name} ({onnx_fp32.stat().st_size/1e6:.1f} MB) & {onnx_int8.name} ({onnx_int8.stat().st_size/1e6:.1f} MB)", flush=True)
        # Keep quantized int8 ONNX + PyTorch checkpoint; remove duplicate fp32 ONNX to speed up download
        onnx_fp32.unlink(missing_ok=True)
        del best_full_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4-Fold Leave-One-Region-Out (LORO) Zero-Shot Cross-Biome Generalization
    loro_rows: list[dict[str, Any]] = []
    full_cfg = exp_suite["experiments"]["A4_vigia_net_full"]
    for fold_name, fcfg in exp_suite["loro_folds"].items():
        held_out = fcfg["test_region"]
        lsplits = create_loro_splits(manifest, held_out_region=held_out, val_fraction=0.15, seed=42)
        if not lsplits["test"] or not lsplits["train"]:
            continue
        t_fold = time.perf_counter()
        print(f"\n=== LORO {fold_name} (Held-Out Zero-Shot Region: {held_out}, n_test={len(lsplits['test'])}) ===", flush=True)
        tr_ld = DataLoader(BRRiscoCDDataset(lsplits["train"], is_train=True), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        va_ld = DataLoader(BRRiscoCDDataset(lsplits["val"], is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        te_ld = DataLoader(BRRiscoCDDataset(lsplits["test"], is_train=False), batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        model = build_experiment_model(full_cfg, pretrained=True)
        ckpt_fold = out_dir / f"loro_{held_out}.pt"
        trainer = VigIATrainer(model, device=device, lr=3e-4, backbone_lora_lr=1.5e-4, grad_accum_steps=2, use_bf16=True)
        trainer.fit(tr_ld, val_loader=va_ld, epochs=args.loro_epochs, checkpoint_path=ckpt_fold)
        if ckpt_fold.exists():
            model.load_state_dict(torch.load(ckpt_fold, map_location=device, weights_only=False)["state_dict"], strict=False)
            ckpt_fold.unlink()
        metrics = trainer.evaluate(te_ld)
        row = {"fold": fold_name, "held_out_region": held_out, "n_test": len(lsplits["test"]), "train_sec": round(time.perf_counter() - t_fold, 1), **metrics}
        loro_rows.append(row)
        print("  Zero-shot region metrics:", row, flush=True)
        del model, trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_loro = pd.DataFrame(loro_rows)
    df_loro.to_csv(out_dir / "loro_cross_region_results.csv", index=False)
    print("\n=== 4-Fold LORO Cross-Biome Summary ===\n", df_loro.to_string(index=False), flush=True)

    # Bundle all results + INT8 ONNX model + best PyTorch checkpoint into one compressed archive for fast colab download
    bundle_path = Path("/content/vigia_l4_results.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as tf:
        for f in out_dir.iterdir():
            tf.add(f, arcname=f.name)
    print(f"\nALL DONE in {(time.perf_counter()-t_start)/60:.1f} min -> {bundle_path} ({bundle_path.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
