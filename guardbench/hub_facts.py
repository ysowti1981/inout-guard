"""Read size, licence and shape of Hugging Face models from the Hub API.

Used to check research claims against the source before they go into a document:
    python -m guardbench.hub_facts <model id> [<model id> ...]
"""
from __future__ import annotations

import json
import sys

from huggingface_hub import HfApi, hf_hub_download

API = HfApi()


def facts(model_id: str) -> dict:
    row: dict = {"id": model_id}
    try:
        info = API.model_info(model_id, files_metadata=True)
    except Exception as error:  # noqa: BLE001 - report gated / missing repos instead of stopping
        row["error"] = f"{type(error).__name__}: {str(error)[:120]}"
        return row
    row["gated"] = info.gated
    row["licence"] = (info.card_data or {}).get("license") if info.card_data else None
    row["languages"] = (info.card_data or {}).get("language") if info.card_data else None
    row["downloads"] = info.downloads
    row["created"] = str(info.created_at)[:10] if info.created_at else None
    if info.safetensors:
        row["params_m"] = round(info.safetensors.total / 1e6, 2)
    sizes = {s.rfilename: s.size for s in info.siblings if s.size}
    weights = {k: round(v / 1e6, 1) for k, v in sizes.items()
               if k.endswith((".safetensors", ".bin", ".onnx", ".onnx_data", ".onnx.data", ".tflite", ".gguf"))}
    row["weight_files_mb"] = dict(sorted(weights.items(), key=lambda kv: kv[1])[:12])
    if "config.json" in sizes:
        try:
            cfg = json.load(open(hf_hub_download(model_id, "config.json")))
            for key in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers", "max_position_embeddings",
                        "id2label"):
                if key in cfg:
                    row[key] = cfg[key]
            if "vocab_size" in cfg and "hidden_size" in cfg:
                size = cfg.get("embedding_size", cfg["hidden_size"])
                row["embedding_params_m"] = round(cfg["vocab_size"] * size / 1e6, 1)
        except Exception as error:  # noqa: BLE001
            row["config_error"] = f"{type(error).__name__}: {str(error)[:80]}"
    return row


if __name__ == "__main__":
    for model_id in sys.argv[1:]:
        print(json.dumps(facts(model_id), ensure_ascii=False))
