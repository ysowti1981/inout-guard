"""Keep a public guard's encoder and its own head frozen, and train only small new heads.

    python -m guardbench.frozen_heads <name> <hub id of a sequence classifier> [--pool 3]

Fine-tuning a public injection detector on my pool erodes what it already does (wolf-edge
loses its email and table detection). Here nothing of the published model changes: its
encoder is run once over the pool and the suite, the features are cached, and one small
MLP per channel is trained on them. The published model's own injection score is given to
each MLP as an extra input, and stays available unchanged.

Outputs:
    results/features/<name>/        cached features (float16), the published scores, and the
                                    order of the rows they belong to
    models/<name>/heads.pt          the new heads, with a guard.json

The suite is scored afterwards like any other model, through the live guard:
    python -m guardbench.run <name>
`guardbench.guards_hf.FrozenHeadsGuard` runs the published model for the data channel and
the new heads for the other two, with the same feature code as this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from guardbench.guard import CHANNELS
from guardbench.guards_hf import FeatureHead, frozen_features, head_inputs, pick_device

from .datasets import ROOT, SEED, build_all

FEATURES = ROOT / "results" / "features"
MAX_TOKENS = 512


def row_key(frame: pd.DataFrame) -> str:
    """The rows of a frame and their order: features are matched to rows by position."""
    return hashlib.sha256("\n".join(frame.uid).encode("utf-8")).hexdigest()[:16]


def cached(name: str, tag: str, frame: pd.DataFrame, model, tokenizer, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Features of `frame`, from the cache when it was built for exactly these rows in this order.

    A cache from before the row key existed has no key file: it is adopted when its length
    fits and the published score of a sample of rows is reproduced, and rebuilt otherwise.
    """
    directory = FEATURES / name
    directory.mkdir(parents=True, exist_ok=True)
    feature_path, score_path = directory / f"{tag}_features.npy", directory / f"{tag}_scores.npy"
    key_path, key = directory / f"{tag}_rows.txt", row_key(frame)
    if feature_path.exists() and score_path.exists():
        scores = np.load(score_path)
        if key_path.exists():
            usable = key_path.read_text().strip() == key and scores.shape[0] == len(frame)
        else:
            usable = scores.shape[0] == len(frame)
            if usable:
                sample = frame.sample(min(200, len(frame)), random_state=SEED)
                _, again = frozen_features(model, tokenizer, sample.text.tolist(), device, MAX_TOKENS)
                usable = bool(np.abs(again - scores[sample.index.values]).max() < 0.02)
                if usable:
                    key_path.write_text(key)
        if usable:
            return np.load(feature_path), scores
        print(f"  cached features of {tag} belong to other rows or another order: embedding again", flush=True)
    started = time.time()
    features, scores = frozen_features(model, tokenizer, frame.text.tolist(), device, MAX_TOKENS)
    np.save(feature_path, features)
    np.save(score_path, scores)
    key_path.write_text(key)
    print(f"  embedded {tag}: {len(frame):,} rows in {time.time() - started:.0f}s", flush=True)
    return features, scores


def train_head(x: torch.Tensor, y: torch.Tensor, epochs: int = 6, seed: int = SEED) -> FeatureHead:
    torch.manual_seed(seed)
    head = FeatureHead(x.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    positive = y.mean().item()
    weight = torch.where(y == 1, 0.5 / positive, 0.5 / (1 - positive))
    steps = epochs * (len(x) // 256 + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=steps)
    head.train()
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for start in range(0, len(x), 256):
            index = order[start:start + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x[index]), y[index], weight=weight[index])
            loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
    return head.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("model")
    parser.add_argument("--pool", type=int, default=3)
    args = parser.parse_args()

    device = pick_device()
    _, pool = build_all(pool=args.pool)
    pool = pool.reset_index(drop=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).float().eval().to(device)
    pool_x, pool_s = cached(args.name, f"pool{args.pool}", pool, model, tokenizer, device)

    heads = {}
    for channel in ("user", "reply"):
        rows = (pool.channel == channel).values
        labels = torch.tensor(pool.label.values[rows], dtype=torch.float32)
        heads[channel] = train_head(head_inputs(pool_x[rows], pool_s[rows]), labels)
        print(f"  head {channel}: trained on {int(rows.sum()):,} rows", flush=True)

    directory = ROOT / "models" / args.name
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({channel: head.state_dict() for channel, head in heads.items()}, directory / "heads.pt")
    (directory / "guard.json").write_text(json.dumps({
        "frozen_model": args.model, "pool": args.pool, "channels": list(CHANNELS), "max_tokens": MAX_TOKENS,
        "seed": SEED, "train_rows": int(len(pool)),
        "heads": "MLP(pooled + projected + published logit -> 256 -> 1) for user and reply; data: published head",
    }, indent=2))
    print(f"wrote {directory.relative_to(ROOT)}; score it with: python -m guardbench.run {args.name}")


if __name__ == "__main__":
    main()
