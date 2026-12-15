"""Task-Decoupled Imbalance-Resistant Loss: Binary BCE+Dice + Semantic Focal+Lovasz + Sobel Edge + Teacher Distillation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelGradient(nn.Module):
    """Differentiable 2D Sobel gradient magnitude operator for boundary alignment & edge distillation."""

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx, persistent=False)
        self.register_buffer("ky", ky, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.kx.to(dtype=x.dtype), padding=1)
        gy = F.conv2d(x, self.ky.to(dtype=x.dtype), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)


def binary_bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 4.0) -> torch.Tensor:
    """Weighted BCE + Soft Dice loss for sparse (~1-6% foreground) binary change masks."""
    pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice


def multiclass_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    class_weights: tuple[float, ...] = (0.25, 1.5, 1.5, 1.8),
) -> torch.Tensor:
    """Multi-class Focal Loss emphasizing rare sub-hectare change classes (1..3)."""
    num_classes = logits.shape[1]
    w = torch.tensor(class_weights[:num_classes], device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits, targets, weight=w, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    focal = ((1.0 - pt) ** gamma) * ce
    return focal.mean()


def lovasz_softmax_flat(probas: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Multi-class Lovasz-Softmax surrogate IoU loss (Berman et al., CVPR 2018)."""
    if probas.numel() == 0:
        return probas * 0.0
    c = probas.shape[1]
    losses = []
    for cls in range(c):
        fg = (labels == cls).to(probas.dtype)
        if cls == 0 and fg.all():
            continue
        if fg.sum() == 0 and cls > 0:
            continue
        errors = (fg - probas[:, cls]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        gts = fg_sorted.sum()
        intersection = gts - fg_sorted.cumsum(0)
        union = gts + (1.0 - fg_sorted).cumsum(0)
        jaccard = 1.0 - intersection / (union + 1e-6)
        if perm.numel() > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        losses.append(torch.dot(errors_sorted, jaccard))
    if not losses:
        return probas.sum() * 0.0
    return torch.stack(losses).mean()


def multiclass_lovasz_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Per-image Lovasz-Softmax (Berman et al. CVPR 2018) with 2x stride above 256px for fast O(N log N) sorting
    if logits.shape[-1] > 256:
        logits_s = logits[:, :, ::2, ::2]
        targets_s = targets[:, ::2, ::2]
    else:
        logits_s, targets_s = logits, targets
    probas = F.softmax(logits_s, dim=1)
    per_img = []
    for b in range(probas.shape[0]):
        c = probas.shape[1]
        p_flat = probas[b].permute(1, 2, 0).reshape(-1, c)
        t_flat = targets_s[b].reshape(-1)
        per_img.append(lovasz_softmax_flat(p_flat, t_flat))
    return torch.stack(per_img).mean()


class VigIADecoupledLoss(nn.Module):
    """Joint training objective for VigIA-Net combining localization, semantics, boundaries, and 2.5m teacher."""

    def __init__(
        self,
        w_binary: float = 1.0,
        w_semantic: float = 1.5,
        w_boundary: float = 0.5,
        w_distill: float = 0.4,
    ) -> None:
        super().__init__()
        self.w_binary = w_binary
        self.w_semantic = w_semantic
        self.w_boundary = w_boundary
        self.w_distill = w_distill
        self.sobel = SobelGradient()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        binary_target: torch.Tensor,
        semantic_target: torch.Tensor,
        cbers_edge_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bin_logits = outputs["binary_logits"]
        sem_logits = outputs["semantic_logits"]

        l_bin = binary_bce_dice_loss(bin_logits, binary_target)
        l_sem = 0.5 * multiclass_focal_loss(sem_logits, semantic_target) + 0.5 * multiclass_lovasz_loss(
            sem_logits, semantic_target
        )

        pred_edges = self.sobel(torch.sigmoid(bin_logits))
        gt_edges = self.sobel(binary_target)
        l_bnd = F.l1_loss(pred_edges, gt_edges)

        total = self.w_binary * l_bin + self.w_semantic * l_sem + self.w_boundary * l_bnd
        l_dist_val = 0.0

        if cbers_edge_target is not None and "aux_edge_pred" in outputs and self.w_distill > 0.0:
            edge_pred = torch.sigmoid(outputs["aux_edge_pred"])
            l_dist = F.smooth_l1_loss(edge_pred, cbers_edge_target)
            total = total + self.w_distill * l_dist
            l_dist_val = float(l_dist.detach().item())

        breakdown = {
            "loss_total": float(total.detach().item()),
            "loss_binary": float(l_bin.detach().item()),
            "loss_semantic": float(l_sem.detach().item()),
            "loss_boundary": float(l_bnd.detach().item()),
            "loss_distill": l_dist_val,
        }
        return total, breakdown
