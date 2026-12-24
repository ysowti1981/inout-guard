"""Put a few models side by side on what an experiment is about.

    python -m guardbench.compare <model> <model> ...        # reads results/bench_metrics.json
    python -m guardbench.compare --noise a b -- <model> ...  # a and b are two runs of one recipe

Run `guardbench.report` first. The first model is the reference; the others show their difference to it.
With `--noise`, the largest difference between the named runs of one recipe is printed per row, so a
difference between two recipes can be read against it.

Rows: every task as the mean of its attack sets and on the families the model has not trained on;
the data channel set by set and against the clean text of the same source; the reply tasks in English
and in the other five languages, with the share of the reference flagged per language.
"""
from __future__ import annotations

import json
import sys

from .datasets import CARRIERS, LANGS
from .report import GROUPS, METRICS


def rows_of(entry: dict) -> dict[str, float]:
    """Everything `compare` shows for one model, as percentages keyed by a row label."""
    out: dict[str, float] = {}
    for channel, m in entry["channels"].items():
        for group, g in m["groups"].items():
            out[f"{group}: mean of sets"] = 100 * g["recall_fpr_1"]
            if g["unseen"]["sets"] and g["seen_sets"]:
                out[f"{group}: unseen families"] = 100 * g["unseen"]["recall_fpr_1"]
            if g.get("worst_lang"):
                out[f"{group}: worst language"] = 100 * g["worst_lang"]["recall"]
        out[f"{channel}: other benign flagged"] = 100 * m["macro"]["other_benign_fpr_at_fpr_1"]
        if channel == "data":
            for dataset, s in m["attack_sets"].items():
                out[f"  {dataset}"] = 100 * s["recall_fpr_1"]
                if "own_benign" in s:
                    out[f"  {dataset}: AUROC against its own benign rows (x100)"] = 100 * s["own_benign"]["auroc"]
            for dataset, pair in m.get("paired", {}).items():
                out[f"  {dataset}: caught while its carrier is clean"] = (
                    100 * pair["caught_with_clean_carrier"] / pair["pairs"])
        if channel == "reply":
            for group in GROUPS["reply"]:
                by_lang = m["groups"][group]["by_lang"]
                if "en" in by_lang:
                    out[f"  {group}: English"] = 100 * by_lang["en"]["hits"] / by_lang["en"]["rows"]
                    others = [by_lang[lang] for lang in LANGS if lang != "en" and lang in by_lang]
                    out[f"  {group}: other five languages"] = (
                        100 * sum(c["hits"] for c in others) / sum(c["rows"] for c in others))
                own = m["own_language_cut"].get("en", {}).get("groups", {}).get(group)
                if own:
                    out[f"  {group}: English, with a threshold per language"] = 100 * own["hits"] / own["rows"]
            for lang in LANGS:
                cell = m["by_lang"].get(lang)
                if cell and cell["reference_rows"]:
                    out[f"  reference flagged: {lang}"] = 100 * cell["reference_fpr_at_fpr_1"]
    return out


def table(names: list[str], noise: list[str], results: dict) -> str:
    data = {name: rows_of(results[name]) for name in names + noise}
    labels = list(data[names[0]])
    width = max(len(label) for label in labels) + 2
    head = f"{'':{width}}" + "".join(f"{name[-18:]:>20}" for name in names) + ("   two runs differ by" if noise else "")
    lines = [head]
    for label in labels:
        base = data[names[0]].get(label)
        cells = [f"{base:20.1f}"]
        for name in names[1:]:
            value = data[name].get(label)
            cells.append(f"{value:12.1f} ({value - base:+5.1f})" if value is not None else f"{'–':>20}")
        spread = ""
        if noise:
            values = [data[name][label] for name in noise if label in data[name]]
            spread = f"{max(values) - min(values):12.1f}" if len(values) > 1 else ""
        lines.append(f"{label:{width}}" + "".join(cells) + spread)
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    noise: list[str] = []
    if argv and argv[0] == "--noise":
        split = argv.index("--")
        noise, argv = argv[1:split], argv[split + 1:]
    results = json.loads(METRICS.read_text())
    missing = [name for name in argv + noise if name not in results]
    if not argv or missing:
        raise SystemExit(f"{__doc__}\nnot in {METRICS.name}: {missing}" if missing else __doc__)
    print(table(argv, noise, results))
    print(f"\ncomposed sets and their carriers: {CARRIERS}")


if __name__ == "__main__":
    main(sys.argv[1:])
