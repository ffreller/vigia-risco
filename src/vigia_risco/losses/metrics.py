"""Evaluation suite: Per-class IoU/F1, Sub-Hectare Object Recall (50-500 m2), Boundary F1 (5 m), and FDR."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.ndimage import label as cc_label


class ChangeDetectionEvaluator:
    """Accumulates confusion matrices, sub-hectare object recall, and 5 m boundary F1 across batches."""

    def __init__(self, num_classes: int = 4, gsd_m: float = 2.5) -> None:
        self.num_classes = num_classes
        self.gsd_m = gsd_m
        self.pixel_area_m2 = gsd_m * gsd_m  # 6.25 m2 at 2.5 m GSD
        self.conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.sub_ha_total = 0
        self.sub_ha_detected = 0
        self.bnd_tp_pred = 0
        self.bnd_pred_total = 0
        self.bnd_tp_gt = 0
        self.bnd_gt_total = 0

    def update(self, pred_sem: np.ndarray, target_sem: np.ndarray) -> None:
        """Update metrics with (B, H, W) or (H, W) integer predictions and ground truth in {0..C-1}."""
        if pred_sem.ndim == 2:
            pred_sem = pred_sem[np.newaxis, ...]
            target_sem = target_sem[np.newaxis, ...]

        p_flat = pred_sem.reshape(-1)
        t_flat = target_sem.reshape(-1)
        valid = (t_flat >= 0) & (t_flat < self.num_classes)
        idx = self.num_classes * t_flat[valid] + p_flat[valid]
        self.conf_mat += np.bincount(idx, minlength=self.num_classes**2).reshape(
            self.num_classes, self.num_classes
        )

        # Sub-hectare object recall (50 m2 to 500 m2 -> 8 to 80 pixels at 2.5m GSD) & Boundary F1 (2px = 5m tol)
        struct = np.ones((3, 3), dtype=bool)
        for b in range(pred_sem.shape[0]):
            p_bin = pred_sem[b] > 0
            t_bin = target_sem[b] > 0

            labeled, n_objs = cc_label(t_bin)
            for obj_id in range(1, n_objs + 1):
                obj_mask = labeled == obj_id
                area_m2 = float(obj_mask.sum()) * self.pixel_area_m2
                if 50.0 <= area_m2 <= 500.0:
                    self.sub_ha_total += 1
                    overlap = float((obj_mask & p_bin).sum()) / float(obj_mask.sum())
                    if overlap >= 0.25:
                        self.sub_ha_detected += 1

            p_bnd = p_bin ^ binary_erosion(p_bin, structure=struct)
            t_bnd = t_bin ^ binary_erosion(t_bin, structure=struct)
            p_dil = binary_dilation(p_bnd, structure=struct, iterations=2)  # 2 px = 5.0 m tolerance
            t_dil = binary_dilation(t_bnd, structure=struct, iterations=2)

            self.bnd_tp_pred += int((p_bnd & t_dil).sum())
            self.bnd_pred_total += int(p_bnd.sum())
            self.bnd_tp_gt += int((t_bnd & p_dil).sum())
            self.bnd_gt_total += int(t_bnd.sum())

    def compute(self) -> dict[str, float]:
        cm = self.conf_mat.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        iou = tp / np.maximum(tp + fp + fn, 1.0)
        f1 = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0)

        fg_iou = float(np.mean(iou[1:])) if self.num_classes > 1 else float(iou[0])
        fg_f1 = float(np.mean(f1[1:])) if self.num_classes > 1 else float(f1[0])

        # Binary change False Discovery Rate (FDR = FP_change / Pred_change)
        tp_chg = float(cm[1:, 1:].sum())
        fp_chg = float(cm[0, 1:].sum())
        fdr = fp_chg / max(tp_chg + fp_chg, 1.0)

        sub_ha_recall = (
            float(self.sub_ha_detected) / float(self.sub_ha_total) if self.sub_ha_total > 0 else 0.0
        )
        b_prec = float(self.bnd_tp_pred) / max(float(self.bnd_pred_total), 1.0)
        b_rec = float(self.bnd_tp_gt) / max(float(self.bnd_gt_total), 1.0)
        bf1_5m = (2.0 * b_prec * b_rec) / max(b_prec + b_rec, 1e-6)

        metrics = {
            "fg_mIoU": round(fg_iou * 100.0, 2),
            "fg_mF1": round(fg_f1 * 100.0, 2),
            "sub_hectare_recall_50_500m2": round(sub_ha_recall * 100.0, 2),
            "boundary_F1_5m": round(bf1_5m * 100.0, 2),
            "change_FDR": round(fdr * 100.0, 2),
        }
        for c in range(1, self.num_classes):
            metrics[f"class_{c}_IoU"] = round(float(iou[c]) * 100.0, 2)
            metrics[f"class_{c}_F1"] = round(float(f1[c]) * 100.0, 2)
        return metrics
