"""Colab L4-optimized bf16 training & evaluation engine supporting ablations and LORO cross-validation."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vigia_risco.losses.change_losses import VigIADecoupledLoss
from vigia_risco.losses.metrics import ChangeDetectionEvaluator


class VigIATrainer:
    """Mixed-precision (bf16) trainer with differential LoRA learning rates & gradient accumulation."""

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device | None = None,
        lr: float = 3e-4,
        backbone_lora_lr: float = 1.5e-4,
        weight_decay: float = 0.01,
        grad_accum_steps: int = 2,
        use_bf16: bool = True,
        loss_fn: VigIADecoupledLoss | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.use_bf16 = use_bf16 and (
            self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.loss_fn = (loss_fn or VigIADecoupledLoss()).to(self.device)

        lora_params, head_params = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in name or "backbone" in name:
                lora_params.append(p)
            else:
                head_params.append(p)

        param_groups = [{"params": head_params, "lr": lr}]
        if lora_params:
            param_groups.append({"params": lora_params, "lr": backbone_lora_lr})

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running: dict[str, float] = {}
        n_batches = 0
        t0 = time.perf_counter()

        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        for step, batch in enumerate(loader, start=1):
            inputs = self._move_inputs(batch)
            bin_tgt = batch["binary_label"].to(self.device)
            sem_tgt = batch["semantic_label"].to(self.device)
            edge_tgt = batch["cbers_edge_t2"].to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.use_bf16):
                outputs = self.model(**inputs)
                loss, breakdown = self.loss_fn(outputs, bin_tgt, sem_tgt, edge_tgt)
                scaled_loss = loss / float(self.grad_accum_steps)

            scaled_loss.backward()

            if step % self.grad_accum_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], max_norm=1.0
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            n_batches += 1
            for k, v in breakdown.items():
                running[k] = running.get(k, 0.0) + v

        avg = {k: round(v / max(n_batches, 1), 4) for k, v in running.items()}
        avg["epoch_sec"] = round(time.perf_counter() - t0, 2)
        return avg

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, num_classes: int = 4) -> dict[str, float]:
        self.model.eval()
        evaluator = ChangeDetectionEvaluator(num_classes=num_classes)
        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        for batch in loader:
            inputs = self._move_inputs(batch)
            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.use_bf16):
                outputs = self.model(**inputs)
                bin_prob = torch.sigmoid(outputs["binary_logits"])  # (B, 1, 512, 512)
                sem_prob = torch.softmax(outputs["semantic_logits"], dim=1)
                # Decoupled inference rule: suppress false semantic classes outside confident binary change locus
                fg_cls = torch.argmax(sem_prob[:, 1:, :, :], dim=1) + 1
                pred_sem = torch.where(bin_prob.squeeze(1) >= 0.45, fg_cls, torch.zeros_like(fg_cls))

            evaluator.update(
                pred_sem.cpu().numpy().astype(np.int64),
                batch["semantic_label"].numpy().astype(np.int64),
            )
        return evaluator.compute()

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 30,
        checkpoint_path: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(epochs, 1))
        best_miou = -1.0
        history: list[dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            train_stats = self.train_epoch(train_loader)
            scheduler.step()
            record: dict[str, Any] = {"epoch": ep, **train_stats}

            if val_loader is not None and len(val_loader) > 0:
                val_stats = self.evaluate(val_loader)
                record.update({f"val_{k}": v for k, v in val_stats.items()})
                if checkpoint_path is not None and val_stats["fg_mIoU"] >= best_miou:
                    best_miou = val_stats["fg_mIoU"]
                    ckpt = Path(checkpoint_path)
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"epoch": ep, "val_metrics": val_stats, "state_dict": self.model.state_dict()}, ckpt)
            history.append(record)
        return history

    def _move_inputs(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        keys = ("s2_t1", "s2_t2", "s1_t1", "s1_t2", "meta_t1", "meta_t2", "cbers_t1", "cbers_t2", "cbers_avail")
        return {k: batch[k].to(self.device, non_blocking=True) for k in keys if k in batch}
