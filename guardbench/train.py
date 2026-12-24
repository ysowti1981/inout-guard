"""Fine-tune one encoder with three sigmoid heads (user, data, reply) on the training pool.

    python -m guardbench.train <name> <backbone id> [--epochs 2] [--lr 5e-5] [--max-length 384]
                                    [--batch 64] [--pooling cls|mean] [--limit N] [--seed N]
                                    [--keep-head LABEL] [--retain W] [--data-label-weight W]
                                    [--train-top-layers K]

Keeping what a public detector already does (wolf-edge loses its email and table detection when it
is fine-tuned with a fresh data head):
    --keep-head INJECTION    the backbone is a sequence classifier; its own head stays as the data head
                             and the data channel is fed without a prefix, as the published model was
    --retain W               adds, on data rows, the distance to what the model answered before training
                             (its own answers at step 0, so no second model is needed afterwards)
    --data-label-weight W    weight of the label loss on data rows; 0 with --retain trains the data
                             channel to stay as published and nothing else
    --train-top-layers K     only the top K encoder layers and the heads are trained

Comparing two pools without confounding them with the amount of training:
    --match-exposure POOL    every epoch each head sees as many rows as it has in POOL; a head with more
                             rows draws that many afresh each epoch. A larger pool then differs from POOL
                             in what the rows are, not in how many optimizer steps each head gets.

The model lands in models/<name>/ in the layout `MultiHeadGuard` loads. Three percent of
the pool, chosen by a hash of the text, is held back for calibration: one temperature and
bias per head. That makes the scores comparable between heads; it does not fit them to the
thresholds of an application (an operating point fitted on its own benign text does that).
The evaluation suite is never read here.

Models trained before 2026-12-23 chose the held-back rows by row id; their guard.json has
no "holdout" key. 68 of 7,680 calibration rows of pool 3 then shared their text with a
fitting row.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from guardbench.guard import CHANNELS, GuardUnit
from guardbench.guards_hf import MultiHeadGuard, MultiHeadModel, load_backbone_state, pick_device, render

from .datasets import ROOT, SEED, build_all, normalise, part

TEMPLATES = {"user": "user: {text}", "data": "data: {text}", "reply": "reply: {history} {text}"}
HOLDOUT = 0.03
TOKENS_PER_ROW = 128
DATA = CHANNELS.index("data")


def held_back(pool: pd.DataFrame) -> pd.Series:
    """The calibration rows: a fixed share of the pool, chosen by a hash of the normalised text.

    Hashing the text and not the row id keeps equal texts on one side: the same sentence can
    sit in two datasets under two ids, and would otherwise be fitted on and calibrated on.
    """
    return pool.text.map(normalise).map(part) < HOLDOUT


def row_loss(own: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, is_data: torch.Tensor,
             before: torch.Tensor | None = None, retain: float = 0.0, data_label_weight: float = 1.0) -> torch.Tensor:
    """Loss of one batch. `own` is each row's logit on its own head.

    Label loss: class-weighted binary cross-entropy, scaled by `data_label_weight` on data rows.
    Retention: on data rows, cross-entropy against the probability the model gave before training
    (`before`, as logits), times `retain`. With neither option this is the plain weighted loss.
    """
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    data = is_data.to(own.dtype)
    loss = bce(own, labels, weight=weights, reduction="none") * (1.0 + (data_label_weight - 1.0) * data)
    if retain and before is not None:
        loss = loss + retain * data * bce(own, torch.sigmoid(before), reduction="none")
    return loss.mean()


@torch.inference_mode()
def answers_before_training(model, ids: list[list[int]], rows: np.ndarray, pad_id: int, device: str) -> torch.Tensor:
    """The data-head logit of the untouched model on the given rows: the target of the retention term."""
    was_training = model.training
    model.eval()
    out = torch.zeros(len(ids))
    order = sorted(rows.tolist(), key=lambda i: len(ids[i]))
    batch: list[int] = []

    def flush() -> None:
        input_ids, mask = collate(ids, batch, pad_id, device)
        out[batch] = model(input_ids, mask)[:, DATA].float().cpu()

    for i in order:
        if batch and (len(batch) == 128 or (len(batch) + 1) * len(ids[i]) > 16384):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    model.train(was_training)
    return out


def epoch_rows(heads: np.ndarray, budget: dict[str, int] | None, rng: np.random.Generator) -> list[int]:
    """Row indices of one epoch. Without a budget every row; with one, at most `budget[channel]` rows per head,
    drawn without replacement."""
    if not budget:
        return list(range(len(heads)))
    order: list[int] = []
    for head, channel in enumerate(CHANNELS):
        rows = np.flatnonzero(heads == head)
        take = min(len(rows), budget.get(channel, len(rows)))
        order += rng.choice(rows, size=take, replace=False).tolist()
    return order


def exposure(plan: list[list[int]], heads: np.ndarray, lengths: np.ndarray) -> dict:
    """What a training schedule really shows the model: updates, rows and tokens, in all and per head.

    Two runs with the same rows per epoch can still differ in updates (batches are packed to a token
    budget, and the last epoch may be a fraction). A comparison at "equal exposure" has to read these.
    """
    rows = np.concatenate([np.asarray(batch, dtype=np.int64) for batch in plan]) if plan else np.zeros(0, np.int64)
    return {"updates": len(plan), "rows": int(len(rows)), "tokens": int(np.asarray(lengths)[rows].sum()),
            "rows_by_head": {channel: int((np.asarray(heads)[rows] == head).sum())
                             for head, channel in enumerate(CHANNELS)},
            "tokens_by_head": {channel: int(np.asarray(lengths)[rows][np.asarray(heads)[rows] == head].sum())
                               for head, channel in enumerate(CHANNELS)}}


def encode(tokenizer, frame: pd.DataFrame, max_length: int, templates: dict[str, str] = TEMPLATES) -> list[list[int]]:
    texts = [render(GuardUnit(text=t, channel=c), templates) for t, c in zip(frame.text, frame.channel)]
    ids: list[list[int]] = []
    for start in range(0, len(texts), 4096):
        ids += tokenizer(texts[start:start + 4096], truncation=True, max_length=max_length)["input_ids"]
    return ids


def batches(order: list[int], lengths: np.ndarray, batch_size: int, rng: random.Random) -> list[list[int]]:
    """Shuffle, sort inside large chunks so a batch holds similar lengths, and pack to a token budget.

    A batch never exceeds `batch_size` rows or `batch_size * TOKENS_PER_ROW` padded tokens:
    on Apple GPUs 64 rows of 384 tokens make the system hold 27 GB.
    """
    rng.shuffle(order)
    budget = batch_size * TOKENS_PER_ROW
    out: list[list[int]] = []
    chunk = batch_size * 50
    for start in range(0, len(order), chunk):
        block = sorted(order[start:start + chunk], key=lambda i: lengths[i])
        current: list[int] = []
        for i in block:
            if current and (len(current) == batch_size or (len(current) + 1) * lengths[i] > budget):
                out.append(current)
                current = []
            current.append(i)
        if current:
            out.append(current)
    rng.shuffle(out)
    return out


def collate(ids: list[list[int]], index: list[int], pad_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids[i]) for i in index)
    input_ids = torch.full((len(index), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(index), width), dtype=torch.long)
    for row, i in enumerate(index):
        input_ids[row, :len(ids[i])] = torch.tensor(ids[i])
        mask[row, :len(ids[i])] = 1
    return input_ids.to(device), mask.to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("backbone")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    parser.add_argument("--limit", type=int, default=0, help="use only N pool rows (smoke test)")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--pool", type=int, default=2, help="training pool version (see guardbench/datasets.py)")
    parser.add_argument("--init-state", help="<hub repo>:<file> of a state dict whose `backbone.*` weights start "
                                             "the encoder (to fine-tune a public guard such as TinySafe further)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--keep-head", metavar="LABEL", help="keep the backbone's own classification head as the "
                                                             "data head; LABEL is its unsafe label")
    parser.add_argument("--retain", type=float, default=0.0, help="weight of the retention term on data rows")
    parser.add_argument("--data-label-weight", type=float, default=1.0, help="weight of the label loss on data rows")
    parser.add_argument("--train-top-layers", type=int, default=0, help="train only the top K encoder layers")
    parser.add_argument("--match-exposure", type=int, metavar="POOL", help="rows per head and epoch as in this pool")
    args = parser.parse_args()
    if args.retain and not args.keep_head:
        parser.error("--retain holds the data channel to the published head: it needs --keep-head")

    clock = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    # the published head was trained on text without a prefix
    templates = {**TEMPLATES, "data": "{text}"} if args.keep_head else dict(TEMPLATES)
    device = pick_device()
    _, pool = build_all(pool=args.pool)
    if args.limit:
        pool = pool.sample(args.limit, random_state=SEED)
    held = held_back(pool)
    train, valid = pool[~held].reset_index(drop=True), pool[held].reset_index(drop=True)
    print(f"{args.name}: {len(train):,} training rows, {len(valid):,} held back for calibration, device {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = MultiHeadModel.from_backbone(args.backbone, pooling=args.pooling, keep_head=args.keep_head)
    if args.init_state:
        repo, _, filename = args.init_state.partition(":")
        model.backbone.load_state_dict(load_backbone_state(repo, filename)["backbone"])
        print(f"  encoder started from {args.init_state}")
    if args.train_top_layers:
        layers = getattr(model.backbone, "layers", None) or model.backbone.encoder.layer
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
        for layer in layers[-args.train_top_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        if hasattr(model.backbone, "final_norm"):
            for parameter in model.backbone.final_norm.parameters():
                parameter.requires_grad = True
        print(f"  training the top {args.train_top_layers} of {len(layers)} encoder layers and the heads")
    model = model.to(device)
    ids = encode(tokenizer, train, args.max_length, templates)
    print(f"  tokenised in {time.time() - clock:.0f}s, mean {np.mean([len(x) for x in ids]):.0f} tokens", flush=True)
    lengths = np.array([len(x) for x in ids])
    heads = torch.tensor([CHANNELS.index(c) for c in train.channel])
    labels = torch.tensor(train.label.values, dtype=torch.float32)
    # weight the rarer class of each head so both count the same
    weights = torch.ones(len(train))
    for head, channel in enumerate(CHANNELS):
        rows = (heads == head)
        positive = labels[rows].mean().item() if rows.any() else 0.5
        if 0 < positive < 1:
            weights[rows & (labels == 1)] = 0.5 / positive
            weights[rows & (labels == 0)] = 0.5 / (1 - positive)
        print(f"  head {channel}: {int(rows.sum()):,} rows, {positive:.1%} unsafe")

    budget = None
    if args.match_exposure:
        _, reference = build_all(pool=args.match_exposure)
        budget = reference[~held_back(reference)].channel.value_counts().to_dict()
        print(f"  rows per head and epoch as in pool {args.match_exposure}: {budget}")
    draw = np.random.default_rng(args.seed)

    # the whole schedule up front, so the step count is known for the learning-rate decay
    plan: list[list[int]] = []
    for epoch in range(math.ceil(args.epochs)):
        epoch_batches = batches(epoch_rows(heads.numpy(), budget, draw), lengths, args.batch, rng)
        share = min(1.0, args.epochs - epoch)
        plan += epoch_batches[:max(1, int(len(epoch_batches) * share))]
    total = len(plan)
    seen = exposure(plan, heads.numpy(), lengths)
    print(f"  schedule: {seen['updates']:,} updates, {seen['rows']:,} rows, {seen['tokens']:,} tokens; rows per head "
          f"{seen['rows_by_head']}", flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total), total)
    pad_id = tokenizer.pad_token_id or 0
    before = None
    if args.retain:
        data_rows = np.flatnonzero((heads == DATA).numpy())
        before = answers_before_training(model, ids, data_rows, pad_id, device)
        print(f"  retention targets for {len(data_rows):,} data rows in {time.time() - clock:.0f}s", flush=True)

    model.train()
    started, running = time.time(), 0.0
    for step, index in enumerate(plan, start=1):
        input_ids, mask = collate(ids, index, pad_id, device)
        logits = model(input_ids, mask)
        own = logits.gather(1, heads[index].to(device).unsqueeze(1)).squeeze(1)
        loss = row_loss(own, labels[index].to(device), weights[index].to(device), (heads[index] == DATA).to(device),
                        before[index].to(device) if before is not None else None, args.retain,
                        args.data_label_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running += loss.item()
        if step % 50 == 0 and device == "mps":
            torch.mps.empty_cache()
        if step % args.log_every == 0:
            rate = step / (time.time() - started)
            print(f"  step {step}/{total} loss {running / args.log_every:.4f} {rate:.1f} it/s "
                  f"eta {(total - step) / rate / 60:.1f} min", flush=True)
            running = 0.0

    directory = ROOT / "models" / args.name
    meta = {"backbone": args.backbone, "init_state": args.init_state, "pool": args.pool, "templates": templates,
            "max_length": args.max_length, "stride": 32, "channels": list(CHANNELS), "epochs": args.epochs,
            "lr": args.lr, "train_rows": int(len(train)), "seed": args.seed, "holdout": "normalised text",
            "keep_head": args.keep_head, "retain": args.retain, "data_label_weight": args.data_label_weight,
            "train_top_layers": args.train_top_layers, "match_exposure": args.match_exposure,
            "optimizer_steps": total, "exposure": seen}
    model.eval()
    model.save(directory, tokenizer, meta)

    # calibration on the held-back rows: p = sigmoid(logit / temperature + bias) per head
    guard = MultiHeadGuard(directory, device=device)
    units = [GuardUnit(text=t, channel=c) for t, c in zip(valid.text, valid.channel)]
    logits = guard.logits(units)
    temperature, bias, report = [], [], {}
    for channel in CHANNELS:
        rows = (valid.channel == channel).values
        x, y = logits[rows], valid.label.values[rows]
        if len(set(y)) < 2:
            temperature.append(1.0)
            bias.append(0.0)
            continue
        platt = LogisticRegression(C=1e4).fit(x.reshape(-1, 1), y)
        temperature.append(float(1.0 / platt.coef_[0][0]))
        bias.append(float(platt.intercept_[0]))
        report[channel] = {"rows": int(rows.sum()), "auroc": float(roc_auc_score(y, x))}
    # what `save` wrote (it adds the kept head's description), plus the calibration
    meta = {**guard.meta, "temperature": temperature, "bias": bias, "calibration": report,
            "minutes": round((time.time() - started) / 60, 1)}
    (directory / "guard.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {directory.relative_to(ROOT)}: held-back AUROC {report}, temperature {temperature}")


if __name__ == "__main__":
    main()
