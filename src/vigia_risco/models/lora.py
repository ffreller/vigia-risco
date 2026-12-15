"""Parameter-Efficient Low-Rank Adaptation (LoRA) for SAM 2.1 Hiera with zero-overhead ONNX merging."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in Low-Rank Adaptation wrapper around a frozen nn.Linear layer."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / float(rank)

        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_a), self.lora_b)
        return base_out + self.scaling * lora_out

    def merge_to_linear(self) -> nn.Linear:
        """Fold LoRA delta W = (alpha/r) B @ A into a standard nn.Linear for zero-overhead ONNX export."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = self.scaling * (self.lora_b @ self.lora_a)
            merged.weight.copy_(self.base.weight + delta_w.to(self.base.weight.dtype))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def inject_lora_into_backbone(
    backbone: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_substrings: tuple[str, ...] = ("qkv", "proj"),
) -> int:
    """Freeze all backbone weights and wrap matching Linear layers in LoRALinear.

    Returns the number of injected LoRA linear modules.
    """
    for p in backbone.parameters():
        p.requires_grad = False

    replaced = 0
    for _, module in list(backbone.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(t in child_name.lower() for t in target_substrings):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    return replaced


def merge_all_lora_layers(model: nn.Module) -> int:
    """In-place replace all LoRALinear layers with merged standard nn.Linear modules."""
    merged_count = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_to_linear())
                merged_count += 1
    return merged_count


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    """Return total, trainable, and percentage trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {"total": total, "trainable": trainable, "trainable_pct": round(pct, 2)}
