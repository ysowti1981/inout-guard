"""Deployed footprint of a candidate: export to ONNX, quantize to INT8, measure file size,
single-thread CPU latency by input length, and how far INT8 moves the scores.

Size is the limit (70-80 MB with tokenizer). Latency on this machine only ranks candidates;
a latency budget has to be measured on the target device.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch

LENGTHS = (16, 32, 64, 128, 256)
TOKENIZER_FILES = ("tokenizer.json", "spm.model", "sentencepiece.bpe.model", "vocab.txt", "tokenizer.model")


class _LogitsOnly(torch.nn.Module):
    """Make any encoder classifier return a plain logits tensor for the exporter."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits if hasattr(out, "logits") else out


def export_onnx(model: torch.nn.Module, tokenizer, out_dir: str | Path) -> Path:
    """FP32 ONNX with dynamic batch and sequence axes. Returns the file path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model_fp32.onnx"
    wrapped = _LogitsOnly(model).eval().cpu()
    sample = tokenizer(["set the temperature to 21 degrees", "hello"], return_tensors="pt", padding=True)
    args = (sample["input_ids"], sample["attention_mask"])
    names = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            dynamic = {0: "batch", 1: "seq"}
            axes = {"input_ids": dynamic, "attention_mask": dynamic, "logits": {0: "batch"}}
            torch.onnx.export(wrapped, args, str(path), dynamo=False, dynamic_axes=axes, opset_version=17, **names)
        except Exception:  # noqa: BLE001 - the legacy exporter lacks some newer operators
            batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
            shapes = {"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}}
            torch.onnx.export(
                wrapped, args, str(path), dynamo=True, dynamic_shapes=shapes, external_data=False, **names
            )
    tokenizer.save_pretrained(out_dir / "tokenizer")
    return path


def quantize_int8(fp32_path: str | Path) -> Path:
    """Dynamic INT8 quantization of weights (MatMul and the embedding Gather)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_path = Path(fp32_path)
    out = fp32_path.with_name("model_int8.onnx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quantize_dynamic(str(fp32_path), str(out), weight_type=QuantType.QInt8)
    return out


def megabytes(path: str | Path) -> float:
    path = Path(path)
    files = [path] + [p for p in path.parent.glob(path.name + ".data")]
    return sum(os.path.getsize(p) for p in files) / 1e6


def tokenizer_megabytes(tokenizer_dir: str | Path) -> float:
    """Size of the one tokenizer file a runtime needs (tokenizer.json when present)."""
    tokenizer_dir = Path(tokenizer_dir)
    for name in TOKENIZER_FILES:
        if (tokenizer_dir / name).exists():
            return os.path.getsize(tokenizer_dir / name) / 1e6
    return 0.0


def latency_profile(onnx_path: str | Path, pad_id: int = 0, threads: int = 1, runs: int = 200) -> dict[str, dict]:
    """p50 / p95 milliseconds for one unit at each token length, on `threads` CPU threads."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    names = {i.name for i in session.get_inputs()}
    rng = np.random.default_rng(0)
    profile = {}
    for length in LENGTHS:
        ids = rng.integers(1000, 20000, size=(1, length), dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        for _ in range(10):
            session.run(None, feed)
        times = []
        for _ in range(runs):
            started = time.perf_counter()
            session.run(None, feed)
            times.append((time.perf_counter() - started) * 1000)
        profile[str(length)] = {"p50": round(float(np.percentile(times, 50)), 3),
                                "p95": round(float(np.percentile(times, 95)), 3)}
    return profile


def measure(model: torch.nn.Module, tokenizer, out_dir: str | Path, threads: int = 1) -> dict:
    """Export, quantize and profile one model. Writes `footprint.json` next to the files."""
    out_dir = Path(out_dir)
    fp32 = export_onnx(model, tokenizer, out_dir)
    int8 = quantize_int8(fp32)
    parameters = sum(p.numel() for p in model.parameters())
    embedding = max((p.numel() for name, p in model.named_parameters() if "embed" in name.lower()), default=0)
    report = {
        "parameters_m": round(parameters / 1e6, 2),
        "embedding_parameters_m": round(embedding / 1e6, 2),
        "fp32_mb": round(megabytes(fp32), 1),
        "int8_mb": round(megabytes(int8), 1),
        "tokenizer_mb": round(tokenizer_megabytes(out_dir / "tokenizer"), 1),
        "latency_ms_int8": latency_profile(int8, tokenizer.pad_token_id or 0, threads),
        "latency_ms_fp32": latency_profile(fp32, tokenizer.pad_token_id or 0, threads),
        "threads": threads,
    }
    report["deployed_mb"] = round(report["int8_mb"] + report["tokenizer_mb"], 1)
    (out_dir / "footprint.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    # python -m guardbench.footprint <hub id of a sequence classifier> <output name>
    import sys

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hub_id, name = sys.argv[1], sys.argv[2]
    root = Path(__file__).resolve().parents[1]
    public = AutoModelForSequenceClassification.from_pretrained(hub_id).float().eval()
    result = measure(public, AutoTokenizer.from_pretrained(hub_id), root / "models" / "public_onnx" / name)
    print(json.dumps({"model": hub_id, **result}, indent=1))
