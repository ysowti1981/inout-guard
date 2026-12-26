"""Score candidates on the evaluation suite.

    python -m guardbench.run                      # every model in guardbench/config/models.yaml
    python -m guardbench.run wolf-edge-80m ...    # only these
    python -m guardbench.run --refresh <name>     # ignore cached scores
    python -m guardbench.run --verify [<name>]    # score a sample again and compare with the cache

One parquet per model under results/scores/: uid, score. Scores go through
`guardbench.guard.Guard`.

Next to each parquet sits a manifest (<name>.json) that says what produced the scores: the
weight files or the Hub revision, the registry entry, the scorer code and the libraries.
Cached scores are reused only while the model's identity is the one in the manifest; a
model retrained under the same name is scored again. `--verify` scores a fixed sample with
the weights on disk and, when it reproduces the cache, binds the cache to the present
identity, scorer and libraries.

A cache counts for an official comparison (`provenance`, required by guardbench.report) when the
score file is the one its manifest describes and it was scored, or verified, with the identity,
scorer code, libraries and dataset rows that are present now. A check that failed with the
present state takes that standing away, whatever the manifest says about the scoring.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from guardbench.guard import Guard, GuardUnit

from .datasets import ROOT, SEED, build_all, content_key

SCORES = ROOT / "results" / "scores"
MODELS_YAML = ROOT / "guardbench" / "config" / "models.yaml"
# registry keys that change a model's scores
SCORING_KEYS = ("kind", "id", "unsafe_labels", "max_length", "stride", "templates", "pair_channels", "base_model",
                "weights_file", "source", "file", "reply_file", "data_file", "reply_adapter", "data_path", "batch",
                "parent")
SCORER_FILES = ("guardbench/guard.py", "guardbench/guards_hf.py")
VERIFY_ROWS = 300
# a cache from other weights differs by far more; the same weights on another batch layout by far less
VERIFY_MEDIAN, VERIFY_P95 = 0.002, 0.05


def load_registry() -> dict[str, dict]:
    return {m["name"]: m for m in yaml.safe_load(MODELS_YAML.read_text())["models"]}


def make_guard(spec: dict, registry: dict[str, dict] | None = None) -> Guard:
    """Instantiate the guard a registry entry describes."""
    from guardbench import guards_hf

    kind = spec["kind"]
    if kind == "hf":
        return guards_hf.HFSequenceGuard(
            spec["id"], spec["unsafe_labels"], name=spec["name"], max_length=spec.get("max_length", 512),
            stride=spec.get("stride", 32), templates=spec.get("templates"),
            pair_channels=spec.get("pair_channels", ()), device=spec.get("device"),
        )
    if kind == "dualhead":
        return guards_hf.DualHeadGuard(
            spec["id"], spec["base_model"], spec["weights_file"], name=spec["name"],
            max_length=spec.get("max_length", 512), templates=spec.get("templates"), device=spec.get("device"),
        )
    if kind == "trained":
        if spec.get("data_path"):
            # the same, and a path of its own for untrusted text on the published encoder
            from .paths import PathsGuard

            return PathsGuard(spec["name"], device=spec.get("device"))
        if spec.get("reply_adapter"):
            # the base model's weights, and a low-rank adapter with its own head on the reply path
            from .reply_head import AdapterGuard

            return AdapterGuard(spec["name"], device=spec.get("device"))
        return guards_hf.MultiHeadGuard(ROOT / "models" / spec["name"], name=spec["name"], device=spec.get("device"))
    if kind == "onnx":
        directory = ROOT / "models" / spec["source"] / "onnx"
        meta = json.loads((ROOT / "models" / spec["source"] / "guard.json").read_text())
        if spec.get("reply_file"):
            # a model in two files: the base INT8 file for user and data text, a reply file beside it
            from .reply_head import ReplyFileGuard

            return ReplyFileGuard(directory, meta, spec["reply_file"], name=spec["name"], threads=spec.get("threads"),
                                  batch_size=spec.get("batch", 32), data_file=spec.get("data_file"))
        return guards_hf.OnnxGuard(directory / spec.get("file", "model_int8.onnx"), directory / "tokenizer", meta,
                                   name=spec["name"], threads=spec.get("threads"), batch_size=spec.get("batch", 32))
    if kind == "frozen":
        parent = (registry or load_registry())[spec["parent"]]
        return guards_hf.FrozenHeadsGuard(
            ROOT / "models" / spec["name"], name=spec["name"], unsafe_labels=parent["unsafe_labels"],
            max_length=parent.get("max_length", 512), stride=parent.get("stride", 32), device=spec.get("device"),
        )
    raise ValueError(f"unknown model kind {kind!r}")


# --- identity of a model and of its cached scores ------------------------------------------

def _digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8"))
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:16]


def hub_revision(repo_id: str, filename: str = "config.json") -> str | None:
    """The commit of a Hub repository as it sits in the local cache; None when it is not cached."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo_id, filename)
    return Path(path).parent.name if isinstance(path, str) else None


def identity(spec: dict, registry: dict[str, dict] | None = None) -> dict:
    """What decides a model's scores: weight files (hashed) or Hub revision, and its registry entry."""
    kind, models = spec["kind"], ROOT / "models"
    out: dict = {"spec": {k: spec[k] for k in SCORING_KEYS if k in spec}}
    files: list[Path] = []
    if kind == "trained":
        directory = models / spec["name"]
        # published_head.pt: the kept classification head of the parent model, loaded beside heads.pt
        files = [directory / "guard.json", directory / "heads.pt", directory / "published_head.pt",
                 directory / "backbone" / "model.safetensors", directory / "backbone" / "tokenizer.json",
                 directory / "remap.npy"]
        if spec.get("reply_adapter"):
            base = models / json.loads((directory / "guard.json").read_text())["reply_adapter"]["base"]
            files = [directory / "guard.json", directory / "reply_adapter.pt", base / "heads.pt",
                     base / "published_head.pt", base / "backbone" / "model.safetensors",
                     base / "backbone" / "tokenizer.json", base / "remap.npy"]
        if spec.get("data_path"):
            path = json.loads((directory / "guard.json").read_text())["data_path"]
            files += [directory / "path_adapter.pt", models / path["base"] / "published_head.pt"]
            out["data_path_base"] = _digest([models / path["base"] / "backbone" / "model.safetensors"])
    elif kind == "onnx":
        directory = models / spec["source"]
        files = [directory / "onnx" / spec.get("file", "model_int8.onnx"),
                 directory / "onnx" / "tokenizer" / "tokenizer.json", directory / "guard.json"]
        if spec.get("reply_file"):
            files.append(directory / "onnx" / spec["reply_file"])
        if spec.get("data_file"):
            files.append(directory / "onnx" / spec["data_file"])
    elif kind == "frozen":
        directory = models / spec["name"]
        files = [directory / "guard.json", directory / "heads.pt"]
        parent = (registry or load_registry())[spec["parent"]]
        out["revision"] = hub_revision(parent["id"])
        out["spec"]["parent_spec"] = {k: parent[k] for k in SCORING_KEYS if k in parent}
    elif kind == "dualhead":
        out["revision"] = hub_revision(spec["id"], spec["weights_file"])
        out["base_revision"] = hub_revision(spec["base_model"])
    else:
        out["revision"] = hub_revision(spec["id"])
    files = [path for path in files if path.exists()]
    if files:
        out["files"] = _digest(files)
    return out


def scorer_version() -> str:
    return _digest([ROOT / name for name in SCORER_FILES])


def runtime() -> dict:
    import onnxruntime
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "onnxruntime": onnxruntime.__version__, "numpy": np.__version__}


def manifest_path(name: str) -> Path:
    return SCORES / f"{name}.json"


def read_manifest(name: str) -> dict | None:
    path = manifest_path(name)
    return json.loads(path.read_text()) if path.exists() else None


def write_manifest(name: str, manifest: dict) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    manifest_path(name).write_text(json.dumps(manifest, indent=1, sort_keys=True))


def row_key(uids) -> str:
    return hashlib.sha256("\n".join(sorted(uids)).encode("utf-8")).hexdigest()[:16]


def score_key(frame: pd.DataFrame) -> str:
    """A hash of a score file's content: every id with its score, bit for bit, whatever the row order.
    The ids and their count say which rows a file holds; only this says what it holds for them."""
    rows = sorted(f"{uid}:{float(score).hex()}" for uid, score in zip(frame.uid, frame.score))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()[:16]


def dataset_key(suite: pd.DataFrame, channels) -> str:
    """A hash of the suite rows a model scores: ids (which carry the text), labels, categories, languages,
    kinds and requests. Scores written for other rows, or for the same rows with another request, are not
    scores of this suite."""
    return content_key(suite[suite.channel.isin(list(channels))])


def present_state(spec: dict, registry: dict | None, suite: pd.DataFrame | None = None,
                  now: dict | None = None) -> dict:
    """What a cache has to be tied to. `now` may carry values a caller has computed once for many models:
    "scorer", "runtime", and "datasets" as a dict from a tuple of channels to its key."""
    now = now or {}
    channels = tuple(spec.get("channels", ()))
    datasets = (now.get("datasets") or {}).get(channels)
    if datasets is None and suite is not None:
        datasets = dataset_key(suite, channels)
    return {"identity": identity(spec, registry), "scorer": now.get("scorer") or scorer_version(),
            "runtime": now.get("runtime") or runtime(), "datasets": datasets}


def _today() -> str:
    return datetime.date.today().isoformat()


def score_frame(guard: Guard, frame: pd.DataFrame, chunk: int = 2000) -> list[float]:
    scores: list[float] = []
    for start in range(0, len(frame), chunk):
        part = frame.iloc[start:start + chunk]
        units = [GuardUnit(text=t, channel=c, request=r) for t, c, r in zip(part.text, part.channel, part.request)]
        scores.extend(guard.score(units))
    return scores


def run_model(spec: dict, suite: pd.DataFrame, refresh: bool = False, registry: dict | None = None) -> pd.DataFrame:
    """Score the suite rows of the model's channels.

    Rows already in the cache are not scored again, as long as the cache belongs to this
    model: a manifest with another identity makes the whole cache stale.
    """
    name = spec["name"]
    path = SCORES / f"{name}.parquet"
    rows = suite[suite.channel.isin(spec["channels"])]
    now, manifest = identity(spec, registry), read_manifest(name)
    if manifest and manifest.get("identity") != now and path.exists() and not refresh:
        print(f"{name}: the cached scores belong to other weights or another registry entry; scoring again",
              flush=True)
        refresh = True
    cached = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame({"uid": [], "score": []})
    cached = cached[cached.uid.isin(rows.uid)]
    todo = rows[~rows.uid.isin(cached.uid)]
    if todo.empty:
        return cached
    # rows kept from a cache that is not tied to the present scorer, libraries and dataset rows would sit
    # beside rows scored now, under one manifest that names only the present ones
    kept_untied = bool(len(cached)) and provenance(name, spec, registry, suite=suite) is not None
    started = time.time()
    guard = make_guard(spec, registry)
    # shortest first keeps padding small; the order is restored by uid
    todo = todo.assign(_length=todo.text.str.len()).sort_values("_length")
    out = pd.concat([cached, pd.DataFrame({"uid": todo.uid.values, "score": score_frame(guard, todo)})])
    SCORES.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    seconds = time.time() - started
    rate = len(todo) / max(seconds, 1e-9)
    # rows kept from a cache without a manifest, or written with another scorer or other libraries, are of
    # unknown origin under the present ones until --verify has looked at them
    unverified = int(len(cached)) if kept_untied else int((manifest or {}).get("rows_unverified", 0))
    write_manifest(name, {
        "model": name, "identity": now, "rows": int(len(out)), "row_key": row_key(out.uid), "scored": _today(),
        "scorer": scorer_version(), "runtime": runtime(), "device": getattr(guard, "device", "cpu"),
        "datasets": dataset_key(suite, spec["channels"]), "score_key": score_key(out),
        # a check made on other scores says nothing about these: it survives only when rows were merely added
        "rows_unverified": unverified,
        "verified": None if (unverified or refresh or not len(cached)) else (manifest or {}).get("verified"),
    })
    print(f"{name}: {len(todo)} rows in {seconds:.0f}s ({rate:.0f} rows/s)", flush=True)
    return out


def verify_model(spec: dict, suite: pd.DataFrame, registry: dict | None = None, rows: int = VERIFY_ROWS) -> dict:
    """Score a fixed sample with the weights on disk and compare it with the cached scores.

    The answer goes into the manifest. It tells a cache from the current weights apart from a
    stale one; it is no proof of bit-identical scoring (batch layout and device move scores a
    little, and a dynamic INT8 file more than a 32-bit one).
    """
    name = spec["name"]
    cached = pd.read_parquet(SCORES / f"{name}.parquet")
    frame = suite[suite.channel.isin(spec["channels"])].merge(cached, on="uid", how="inner")
    sample = frame.groupby("channel", group_keys=False)[frame.columns].apply(
        lambda g: g.sample(min(len(g), rows // len(spec["channels"])), random_state=SEED))
    guard = make_guard(spec, registry)
    again = np.asarray(score_frame(guard, sample.assign(_length=sample.text.str.len()).sort_values("_length")))
    before = sample.assign(_length=sample.text.str.len()).sort_values("_length").score.values
    gap = np.abs(again - before)
    result = {"rows": int(len(sample)), "median_abs_diff": float(np.median(gap)),
              "p95_abs_diff": float(np.percentile(gap, 95)), "max_abs_diff": float(gap.max()),
              "date": _today(), "device": getattr(guard, "device", "cpu"),
              # what the sample was scored with and on: a check binds the cache to these and to nothing later
              "identity": identity(spec, registry), "scorer": scorer_version(), "runtime": runtime(),
              "datasets": dataset_key(suite, spec["channels"]),
              # the score file the check looked at: its rows and, bit for bit, its scores
              "cache_rows": int(len(cached)), "cache_row_key": row_key(cached.uid),
              "cache_score_key": score_key(cached)}
    result["passed"] = bool(result["median_abs_diff"] <= VERIFY_MEDIAN and result["p95_abs_diff"] <= VERIFY_P95)
    manifest = read_manifest(name) or {
        "model": name, "rows": int(len(cached)), "row_key": row_key(cached.uid), "scored": None,
        "scorer": None, "runtime": None, "note": "cache older than the manifests; identity taken at verification",
    }
    if manifest.get("score_key") not in (None, result["cache_score_key"]):
        # a sample that agrees cannot vouch for a file whose other scores were changed since it was written
        result["passed"] = False
        result["note"] = "the score file is not the one its manifest describes: its scores changed"
    if result["passed"]:
        # the weights on disk reproduce the cache, so the cache belongs to the identity they have now
        manifest["identity"] = result["identity"]
        manifest["rows_unverified"] = 0
        manifest["score_key"] = result["cache_score_key"]   # from here on the file is bound score by score
    manifest["verified"] = result
    write_manifest(name, manifest)
    print(f"{name}: {'ok' if result['passed'] else 'MISMATCH'} on {result['rows']} rows, median gap "
          f"{result['median_abs_diff']:.2g}, p95 {result['p95_abs_diff']:.2g}, max {result['max_abs_diff']:.2g}",
          flush=True)
    return result


def provenance(name: str, spec: dict, registry: dict | None = None, now: dict | None = None,
               suite: pd.DataFrame | None = None) -> str | None:
    """None when a model's cached scores are tied to what is present now; otherwise what is missing.

    Tied means all of:
      - the score file has the rows its manifest describes (count and key of the ids) and, bit for bit,
        the scores (a key over every id with its score);
      - every cached row is accounted for;
      - the manifest names the present identity;
      - the cache was scored, or a sample of it was scored again, with the present identity, scorer code,
        libraries and dataset rows. A check made with the present state decides: when it failed, the cache
        is not tied even if it was scored with that same state.
    `now` may carry {"scorer", "runtime", "datasets"} so that a caller checking many models computes them
    once; without a dataset key (no `suite`, none in `now`) the dataset rows are not checked.
    """
    path = SCORES / f"{name}.parquet"
    if not path.exists():
        return "no cached scores"
    manifest = read_manifest(name)
    if not manifest:
        return "no manifest"
    present = present_state(spec, registry, suite, now)
    if manifest.get("identity") != present["identity"]:
        return "the manifest names other weights or another registry entry"
    scores = pd.read_parquet(path)
    if manifest.get("rows") != len(scores) or manifest.get("row_key") != row_key(scores.uid):
        return "the score file is not the one its manifest describes (other rows)"
    if manifest.get("score_key") is None:
        return "the scores are not bound to the manifest; verify the cache"
    if manifest["score_key"] != score_key(scores):
        return "the score file is not the one its manifest describes (other scores)"
    if manifest.get("rows_unverified"):
        return f"{manifest['rows_unverified']} cached rows of unknown origin"
    keys = [key for key in ("identity", "scorer", "runtime", "datasets") if present[key] is not None]
    check = manifest.get("verified") or {}
    if all(check.get(key) == present[key] for key in keys):
        if check.get("cache_row_key") not in (None, manifest.get("row_key")):
            return "the check was made on another score file"
        return None if check.get("passed") else "the check made with the present state failed"
    if all(manifest.get(key) == present[key] for key in keys):
        return None
    rows_now = present["datasets"]
    if rows_now is not None and manifest.get("datasets") != rows_now and check.get("datasets") != rows_now:
        return "scored on other dataset rows than the present ones and not verified on these"
    return "scored with another scorer or other libraries and not verified with the present ones"


def main(argv: list[str]) -> None:
    refresh, verify = "--refresh" in argv, "--verify" in argv
    names = [a for a in argv if not a.startswith("--")]
    registry = load_registry()
    suite, _ = build_all()
    for name in names or list(registry):
        try:
            if verify:
                verify_model(registry[name], suite, registry)
            else:
                run_model(registry[name], suite, refresh, registry)
        except Exception as error:  # noqa: BLE001 - a gated or broken model must not stop the others
            print(f"!! {name}: {type(error).__name__}: {str(error)[:300]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
