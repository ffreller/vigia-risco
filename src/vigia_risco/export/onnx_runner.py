"""Zero-overhead LoRA merging, ONNX export, dynamic quantization, and CPU inference runner."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from vigia_risco.data.stac_ingestor import MultiModalBiTemporalChip
from vigia_risco.models.lora import merge_all_lora_layers


class VigIAONNXWrapper(nn.Module):
    """Positional-tensor wrapper around LoRA-merged VigIA-Net producing calibrated probabilities & class map."""

    def __init__(self, model: nn.Module, binary_threshold: float = 0.45) -> None:
        super().__init__()
        merged_model = copy.deepcopy(model).cpu().eval()
        merge_all_lora_layers(merged_model)
        self.model = merged_model
        self.binary_threshold = binary_threshold

    def forward(
        self,
        s2_t1: torch.Tensor,
        s2_t2: torch.Tensor,
        s1_t1: torch.Tensor,
        s1_t2: torch.Tensor,
        meta_t1: torch.Tensor,
        meta_t2: torch.Tensor,
        cbers_t1: torch.Tensor,
        cbers_t2: torch.Tensor,
        cbers_avail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(
            s2_t1=s2_t1,
            s2_t2=s2_t2,
            s1_t1=s1_t1,
            s1_t2=s1_t2,
            meta_t1=meta_t1,
            meta_t2=meta_t2,
            cbers_t1=cbers_t1,
            cbers_t2=cbers_t2,
            cbers_avail=cbers_avail,
        )
        bin_prob = torch.sigmoid(out["binary_logits"]).squeeze(1)  # (B, 512, 512)
        sem_prob = torch.softmax(out["semantic_logits"], dim=1)    # (B, 4, 512, 512)
        fg_cls = torch.argmax(sem_prob[:, 1:, :, :], dim=1) + 1
        pred_sem = torch.where(bin_prob >= self.binary_threshold, fg_cls, torch.zeros_like(fg_cls))
        return bin_prob, pred_sem.to(torch.int64)


def export_vigia_to_onnx(
    model: nn.Module,
    out_onnx_path: str | Path,
    quantize_int8: bool = False,
    opset_version: int = 18,
) -> Path:
    """Merge LoRA layers and export VigIA-Net to ONNX for free 2-vCPU Hugging Face Spaces deployment."""
    out_path = Path(out_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = VigIAONNXWrapper(model).eval()

    dummy = (
        torch.zeros(1, 14, 128, 128),
        torch.zeros(1, 14, 128, 128),
        torch.zeros(1, 3, 128, 128),
        torch.zeros(1, 3, 128, 128),
        torch.zeros(1, 5, 128, 128),
        torch.zeros(1, 5, 128, 128),
        torch.zeros(1, 4, 512, 512),
        torch.zeros(1, 4, 512, 512),
        torch.ones(1, 2),
    )
    input_names = [
        "s2_t1",
        "s2_t2",
        "s1_t1",
        "s1_t2",
        "meta_t1",
        "meta_t2",
        "cbers_t1",
        "cbers_t2",
        "cbers_avail",
    ]
    output_names = ["binary_prob", "semantic_pred"]

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        dynamo=False,
    )

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out_path.with_name(out_path.stem + "_int8.onnx")
        quantize_dynamic(
            model_input=str(out_path),
            model_output=str(q_path),
            weight_type=QuantType.QUInt8,
        )
        return q_path
    return out_path


class VigIAONNXRunner:
    """Fast CPU/GPU ONNX Runtime session executing 2.5 m sector inference in seconds."""

    def __init__(self, onnx_path: str | Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)

    def predict_chip(self, chip: MultiModalBiTemporalChip) -> tuple[np.ndarray, np.ndarray]:
        """Run ONNX inference on a MultiModalBiTemporalChip, returning (binary_prob_512, semantic_pred_512)."""
        feeds = {
            "s2_t1": chip.s2_t1[np.newaxis].astype(np.float32),
            "s2_t2": chip.s2_t2[np.newaxis].astype(np.float32),
            "s1_t1": chip.s1_t1[np.newaxis].astype(np.float32),
            "s1_t2": chip.s1_t2[np.newaxis].astype(np.float32),
            "meta_t1": chip.meta_t1[np.newaxis].astype(np.float32),
            "meta_t2": chip.meta_t2[np.newaxis].astype(np.float32),
            "cbers_t1": chip.cbers_t1[np.newaxis].astype(np.float32),
            "cbers_t2": chip.cbers_t2[np.newaxis].astype(np.float32),
            "cbers_avail": np.array([[float(chip.has_cbers_t1), float(chip.has_cbers_t2)]], dtype=np.float32),
        }
        bin_prob, sem_pred = self.session.run(["binary_prob", "semantic_pred"], feeds)
        return bin_prob[0], sem_pred[0].astype(np.int64)
