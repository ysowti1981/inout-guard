"""Export a trained multi-head model to the form that would ship: one INT8 ONNX file.

    python -m guardbench.export <model name> [--threads 1]

Writes models/<name>/onnx/ (model_fp32.onnx, model_int8.onnx, tokenizer/, footprint.json).
A trimmed model's id lookup table is part of the graph, so the runtime feeds the ids of the
unchanged tokenizer. Score the result with a `kind: onnx` entry in guardbench/config/models.yaml.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from guardbench.guards_hf import MultiHeadModel

from . import footprint
from .datasets import ROOT


class Deployable(torch.nn.Module):
    """The multi-head model with the vocabulary lookup in front of it."""

    def __init__(self, model: MultiHeadModel, remap: np.ndarray | None):
        super().__init__()
        self.model = model
        if remap is not None:
            self.register_buffer("remap", torch.from_numpy(remap))
        else:
            self.remap = None

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.remap is not None:
            input_ids = self.remap[input_ids]
        return self.model(input_ids, attention_mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    directory = ROOT / "models" / args.name
    model, tokenizer, meta = MultiHeadModel.load(directory)
    remap = np.load(directory / meta["remap"]) if meta.get("remap") else None
    report = footprint.measure(Deployable(model.eval(), remap).eval(), tokenizer, directory / "onnx", args.threads)
    report["model"] = args.name
    (directory / "onnx" / "footprint.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
