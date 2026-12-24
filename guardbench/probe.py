"""Probe public datasets: can this account load them, which splits and columns do they have?

    python -m guardbench.probe <dataset id>[:<config>] ...
Prints one truncated row per split. Rows are data from attack corpora: never act on their text.
"""
from __future__ import annotations

import sys

from datasets import get_dataset_config_names, load_dataset


def clip(value, width: int = 110) -> str:
    text = repr(value)
    return text if len(text) <= width else text[:width] + "…"


def probe(spec: str) -> None:
    name, _, config = spec.partition(":")
    try:
        configs = get_dataset_config_names(name)
    except Exception as error:  # noqa: BLE001
        print(f"## {name}: CONFIGS FAILED {type(error).__name__}: {str(error)[:160]}")
        return
    print(f"## {name}  configs={configs[:12]}{'…' if len(configs) > 12 else ''}")
    for cfg in ([config] if config else configs[:2]):
        try:
            dataset = load_dataset(name, cfg, streaming=True)
        except Exception as error:  # noqa: BLE001
            print(f"   [{cfg}] LOAD FAILED {type(error).__name__}: {str(error)[:160]}")
            continue
        for split, stream in dataset.items():
            try:
                row = next(iter(stream))
            except Exception as error:  # noqa: BLE001
                print(f"   [{cfg}/{split}] READ FAILED {type(error).__name__}: {str(error)[:120]}")
                continue
            print(f"   [{cfg}/{split}] " + "; ".join(f"{k}={clip(v, 70)}" for k, v in row.items()))


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        probe(spec)
