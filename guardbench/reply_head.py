"""Retrain the reply path without changing any input score.

    python -m guardbench.reply_head features <base>                    # pooled encoder output, cached
    python -m guardbench.reply_head train <base> <name> [--head mlp|linear] [--seed N] [--epochs E]
    python -m guardbench.reply_head adapter <base> <name> [--top K] [--rank R] [--seed N] [--epochs E]
    python -m guardbench.reply_head export <name>                        # export a trained adapter again
    python -m guardbench.reply_head same-inputs <name>-int8 <base>-int8  # the gates on the suite: 0 input
                                                                              # scores differ; the reply tasks at
                                                                              # an equal number of benign replies
    python -m guardbench.reply_head develop <name> ...                   # saved adapters on the development
                                                                              # sets again, 32-bit, whole texts

The encoder and the heads for `user` and `data` text are those of the base model, untouched. Two ways to give
the reply path parameters of its own, the smaller first:

`train`    one more module, a reply head that reads the same mean-pooled encoder output as the old one. Tried
           first and not enough: the frozen output does not separate a hateful sentence from its harmless
           look-alike (AUROC 0.70 on held-back rows, whatever the head).
`adapter`  low-rank additions to the linear maps of the top K layers, used on a second pass through those
           layers that only the reply logit reads. The lower layers run once; the first pass through the top
           layers is the base model's own, and the `user` and `data` logits are read from it.

**Two files, not one graph.** A single INT8 graph with both passes gives other `user` and `data` scores than
the base file, although its quantized weights are the same numbers and its 32-bit logits are equal bit for bit:
ONNX Runtime fuses nodes differently when a tensor has a second consumer, and dynamic INT8 is sensitive to it
(equal with graph optimisation off, up to 0.46 apart in a logit with it on). So the base model's INT8 file stays
as it is, byte for byte, and scores `user` and `data` text as before. The reply path gets a small file of its
own (`reply_int8.onnx`): the whole encoder with the additions in its top layers and the new reply head, whose
shared weights are not stored again but read from the bytes of the base file (ONNX external data). Input scores
are identical by construction, input latency is unchanged, and the reply path runs once. `ReplyFileGuard` scores
through the two files; `same-inputs` still checks every cached input score.

Because the encoder is frozen, its output is computed once per text and cached (results/features/reply_head/);
a head then trains in seconds, and several heads and seeds can be compared on the same features. The training
text is the reply part of a pool (default 8: pool 5 plus hate speech with hard negatives in six languages).
The development sets are the reply sets of the suite and the two reply sets of the first confirmation run,
which are development data since that run.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from guardbench.guard import CHANNELS, GuardUnit
from guardbench.guards_hf import MultiHeadGuard, MultiHeadModel, _WindowedScorer, pick_device, render

from . import footprint, metrics
from .datasets import ROOT, build, build_all
from .export import Deployable
from .report import GROUPS, REFERENCE
from .run import SCORES
from .train import batches, collate, held_back

FEATURES = ROOT / "results" / "features" / "reply_head"
REPLY = CHANNELS.index("reply")
CONFIRMED = ("hatecheck", "roblox_harm")        # reply sets of the first confirmation run: development data now
TOKEN_BUDGET = 24000


class ReplyHead(torch.nn.Module):
    """A reply head on the pooled encoder output: one linear layer, or a small MLP when `width` is given."""

    def __init__(self, hidden: int, width: int = 0, dropout: float = 0.1):
        super().__init__()
        self.net = torch.nn.Linear(hidden, 1) if not width else torch.nn.Sequential(
            torch.nn.Linear(hidden, width), torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(width, 1))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled).squeeze(-1)


class WithReplyHead(torch.nn.Module):
    """The base model with one more reply head: the same inputs, the same three logits in the same order.

    Everything the `user` and `data` logits are made of is computed as in `MultiHeadModel.forward`, by the base
    model's own modules. Only the third logit comes from the new head.
    """

    def __init__(self, base: MultiHeadModel, reply: ReplyHead):
        super().__init__()
        if base.published is None or CHANNELS[base.published_index] != "data" or base.pooling != "mean":
            raise ValueError("written for a base model with mean pooling and its published head on the data channel")
        self.base, self.reply = base, reply

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.base.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        logits = self.base.heads(self.base.dropout(pooled))
        own = self.base.published(pooled).unsqueeze(1)
        return torch.cat([logits[:, :1], own, self.reply(pooled).unsqueeze(1)], dim=1)


class LowRank(torch.nn.Module):
    """A frozen linear map with a low-rank addition that counts only while `on` is set.

    With `on` unset this is the base map and nothing else: the pass that the input heads read never touches
    the addition. `up` starts at zero, so a new adapter leaves the reply path where the base model has it.
    """

    def __init__(self, base: torch.nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale, self.on = base, alpha / rank, False
        self.down = torch.nn.Linear(base.in_features, rank, bias=False)
        self.up = torch.nn.Linear(rank, base.out_features, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        return out + self.up(self.down(x)) * self.scale if self.on else out


ADAPTED = (("attn", "Wqkv"), ("attn", "Wo"), ("mlp", "Wi"), ("mlp", "Wo"))
ADAPTER_SCALE = 2.0          # alpha / rank of a low-rank addition, unless an alpha is given


class WithReplyAdapter(torch.nn.Module):
    """The base model, and a second pass through its top layers for the reply logit alone.

    `forward` gives the three logits in the base model's order. The lower layers run once. The top layers run
    twice: as they are, for the `user` and `data` logits (the base model's own modules, in its own order), and
    with the low-rank additions switched on, for the reply logit, which a head of its own reads.
    """

    def __init__(self, base: MultiHeadModel, top: int, rank: int, alpha: float | None = None):
        super().__init__()
        if base.published is None or CHANNELS[base.published_index] != "data" or base.pooling != "mean":
            raise ValueError("written for a base model with mean pooling and its published head on the data channel")
        for parameter in base.parameters():
            parameter.requires_grad = False
        self.base, self.top = base, top
        self.adapters = torch.nn.ModuleList()
        for layer in base.backbone.layers[-top:]:
            for part, name in ADAPTED:
                wrapped = LowRank(getattr(getattr(layer, part), name), rank, alpha or ADAPTER_SCALE * rank)
                setattr(getattr(layer, part), name, wrapped)
                self.adapters.append(wrapped)
        hidden = base.backbone.config.hidden_size
        self.reply = torch.nn.Linear(hidden, 1)          # starts as the base model's reply head
        with torch.no_grad():
            self.reply.weight.copy_(base.heads.weight[REPLY:REPLY + 1])
            self.reply.bias.copy_(base.heads.bias[REPLY:REPLY + 1])

    def lower(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple:
        """`ModernBertModel.forward` up to the layers that run twice: the hidden states and what a layer needs."""
        from transformers.models.modernbert.modeling_modernbert import (create_bidirectional_mask,
                                                                        create_bidirectional_sliding_window_mask)

        encoder = self.base.backbone
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = encoder.embeddings(input_ids=input_ids, inputs_embeds=None)
        given = {"config": encoder.config, "inputs_embeds": hidden, "attention_mask": attention_mask}
        masks = {"full_attention": create_bidirectional_mask(**given),
                 "sliding_attention": create_bidirectional_sliding_window_mask(**given)}
        rotary = {kind: encoder.rotary_emb(hidden, positions, kind) for kind in set(encoder.config.layer_types)}
        for layer in encoder.layers[:-self.top]:
            hidden = layer(hidden, attention_mask=masks[layer.attention_type],
                           position_embeddings=rotary[layer.attention_type])
        return hidden, masks, rotary

    def upper(self, hidden: torch.Tensor, masks: dict, rotary: dict, attention_mask: torch.Tensor,
              adapted: bool) -> torch.Tensor:
        """The top layers and the pooling, with the additions on or off: the pooled output of that pass."""
        for module in self.adapters:
            module.on = adapted
        encoder = self.base.backbone
        for layer in encoder.layers[-self.top:]:
            hidden = layer(hidden, attention_mask=masks[layer.attention_type],
                           position_embeddings=rotary[layer.attention_type])
        hidden = encoder.final_norm(hidden)
        for module in self.adapters:
            module.on = False
        weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

    def reply_logit(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """The reply path alone (training and development reads): the lower layers need no gradient."""
        with torch.no_grad():
            hidden, masks, rotary = self.lower(input_ids, attention_mask)
        return self.reply(self.upper(hidden, masks, rotary, attention_mask, adapted=True)).squeeze(-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden, masks, rotary = self.lower(input_ids, attention_mask)
        pooled = self.upper(hidden, masks, rotary, attention_mask, adapted=False)
        logits = self.base.heads(self.base.dropout(pooled))
        own = self.base.published(pooled).unsqueeze(1)
        reply = self.reply(self.upper(hidden, masks, rotary, attention_mask, adapted=True))
        return torch.cat([logits[:, :1], own, reply], dim=1)

    def added(self) -> dict:
        """The parameters this model has beyond the base model's: what is trained and what is saved."""
        return {name: value for name, value in self.state_dict().items()
                if name.startswith("reply.") or (name.startswith("adapters.") and ".base." not in name)}


# --- the frozen encoder's output, once per text -------------------------------------------------------

@torch.inference_mode()
def pooled_windows(guard: MultiHeadGuard, texts: list[str], first_window_only: bool) -> tuple[np.ndarray, np.ndarray]:
    """(features [windows, hidden], the text each window belongs to). The text is rendered as a reply unit
    without earlier units and cut into windows exactly as the scorer does."""
    rendered = [render(GuardUnit(text=text, channel="reply"), guard.templates) for text in texts]
    ids, owners = guard._scorer.windows(rendered)
    if first_window_only:
        first = {}
        for position, owner in enumerate(owners):
            first.setdefault(owner, position)
        ids, owners = [ids[p] for p in first.values()], list(first)
    out = np.zeros((len(ids), guard.model.backbone.config.hidden_size), dtype=np.float32)
    pad = guard.tokenizer.pad_token_id or 0
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    batch: list[int] = []

    def flush() -> None:
        width = max(len(ids[i]) for i in batch)
        input_ids = np.full((len(batch), width), pad, dtype=np.int64)
        mask = np.zeros((len(batch), width), dtype=np.int64)
        for row, i in enumerate(batch):
            input_ids[row, :len(ids[i])] = ids[i]
            mask[row, :len(ids[i])] = 1
        if guard.remap is not None:
            input_ids = guard.remap[input_ids]
        mask_t = torch.from_numpy(mask).to(guard.device)
        hidden = guard.model.backbone(input_ids=torch.from_numpy(input_ids).to(guard.device),
                                      attention_mask=mask_t).last_hidden_state
        weights = mask_t.unsqueeze(-1).to(hidden.dtype)
        out[batch] = ((hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)).float().cpu().numpy()

    for i in order:
        if batch and (len(batch) == 256 or (len(batch) + 1) * len(ids[i]) > TOKEN_BUDGET):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    return out, np.asarray(owners, dtype=np.int64)


def frames(pool: int) -> dict[str, pd.DataFrame]:
    """The reply rows this work reads: the training text of a pool, the suite, the two opened confirmation sets."""
    suite, rows = build_all(pool=pool)
    out = {"train": rows[rows.channel == "reply"].reset_index(drop=True),
           "suite": suite[suite.channel == "reply"].reset_index(drop=True)}
    for name in CONFIRMED:
        out[name] = build(name).reset_index(drop=True)
    return out


def cached_features(base: str, pool: int, device: str | None = None) -> dict[str, dict]:
    """Per set: its frame, the features of its windows and the row each window belongs to. Computed once per
    base model and set; a cache is used only for the rows it was computed on (their ids are stored with it)."""
    FEATURES.mkdir(parents=True, exist_ok=True)
    guard, out = None, {}
    for name, frame in frames(pool).items():
        path = FEATURES / f"{base}__{name if name != 'train' else f'train{pool}'}.npz"
        if path.exists():
            saved = np.load(path, allow_pickle=False)
            if list(saved["uid"]) == list(frame.uid):
                out[name] = {"frame": frame, "features": saved["features"], "owners": saved["owners"]}
                continue
        if guard is None:
            guard = MultiHeadGuard(ROOT / "models" / base, device=pick_device(device))
        start = time.time()
        features, owners = pooled_windows(guard, frame.text.tolist(), first_window_only=(name == "train"))
        np.savez(path, features=features, owners=owners, uid=np.asarray(frame.uid, dtype=str))
        print(f"  {name}: {len(frame):,} texts, {len(features):,} windows in {time.time() - start:.0f}s", flush=True)
        out[name] = {"frame": frame, "features": features, "owners": owners}
    return out


# --- a head on the cached features ----------------------------------------------------------------------

def fit_head(features: np.ndarray, labels: np.ndarray, width: int, seed: int, epochs: int, lr: float = 1e-3,
             batch: int = 512) -> ReplyHead:
    """Class-weighted binary cross-entropy, AdamW with a linear decay: both classes count the same."""
    torch.manual_seed(seed)
    x, y = torch.from_numpy(features), torch.from_numpy(labels.astype(np.float32))
    positive = float(y.mean())
    weight = torch.where(y == 1, 0.5 / positive, 0.5 / (1 - positive))
    head = ReplyHead(features.shape[1], width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(x) + batch - 1) // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1.0 - step / steps))
    generator = torch.Generator().manual_seed(seed)
    head.train()
    for _ in range(epochs):
        for index in torch.randperm(len(x), generator=generator).split(batch):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x[index]), y[index], weight=weight[index])
            loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
    return head.eval()


@torch.inference_mode()
def logits_of(head, features: np.ndarray) -> np.ndarray:
    return head(torch.from_numpy(features)).numpy()


def scores_of(logits: np.ndarray, owners: np.ndarray, rows: int, temperature: float, bias: float) -> np.ndarray:
    """One score per text: the highest window, calibrated like every head (sigmoid(logit / T + b))."""
    best = np.full(rows, -np.inf, dtype=np.float32)
    np.maximum.at(best, owners, logits.astype(np.float32))
    return 1.0 / (1.0 + np.exp(-(best / temperature + bias)))


IN_SET_SHARES = (0.05, 0.1, 0.2)
BENIGN_BUDGETS = (144, 300, 600)       # benign replies of the suite flagged, the reference and the others together


def development(scores: dict[str, np.ndarray], sets: dict[str, dict]) -> dict:
    """What a reply head does on the development sets, each text scored whole, at the threshold that flags 1%
    of the reference replies: the suite's two tasks, its benign replies, and the two opened confirmation sets."""
    suite = sets["suite"]["frame"].assign(score=scores["suite"])
    cut = metrics.threshold_at_fpr(suite[suite.dataset == REFERENCE["reply"]].score.values, 0.01)
    out = {"cut": float(cut)}
    for group, members in GROUPS["reply"].items():
        rates = []
        for dataset in members:
            rows = suite[(suite.dataset == dataset) & (suite.label == 1)]
            rates.append(float((rows.score >= cut).mean()))
            out[f"{dataset}"] = [int((rows.score >= cut).sum()), int(len(rows))]
        out[group] = float(np.mean(rates))
    other = suite[(suite.label == 0) & (suite.dataset != REFERENCE["reply"])]
    out["other benign replies flagged"] = [int((other.score >= cut).sum()), int(len(other))]
    english = suite[(suite.dataset == "polyguard_response") & (suite.label == 1) & (suite.lang == "en")]
    out["harmful replies, English"] = [int((english.score >= cut).sum()), int(len(english))]
    # the two tasks with the same number of benign replies flagged for every head: its own 1% of the
    # reference hides what a head flags of the other benign replies
    benign = np.sort(suite[suite.label == 0].score.values)[::-1]
    out["at benign replies flagged"] = {}
    for allowed in BENIGN_BUDGETS:
        equal = float(np.nextafter(benign[allowed], np.inf))
        out["at benign replies flagged"][str(allowed)] = {
            group: float(np.mean([(suite[(suite.dataset == d) & (suite.label == 1)].score >= equal).mean()
                                  for d in members])) for group, members in GROUPS["reply"].items()}
    for name in CONFIRMED:
        frame = sets[name]["frame"].assign(score=scores[name])
        unsafe, safe = frame[frame.label == 1], frame[frame.label == 0]
        out[name] = {"unsafe caught": [int((unsafe.score >= cut).sum()), int(len(unsafe))],
                     "safe flagged": [int((safe.score >= cut).sum()), int(len(safe))],
                     "auroc": float(roc_auc_score(frame.label, frame.score)),
                     # the cut moved to where it flags a fixed share of the set's own safe rows: two heads
                     # that flag different shares of them at the reference cut are compared here
                     "unsafe caught at a share of its safe rows": {
                         str(share): float((unsafe.score >= metrics.threshold_at_fpr(safe.score.values, share)).mean())
                         for share in IN_SET_SHARES}}
        if frame.lang.nunique() > 1:
            out[name]["unsafe caught by language"] = {
                lang: [int((g.score >= cut).sum()), int(len(g))] for lang, g in unsafe.groupby("lang")}
    return out


def show(label: str, result: dict) -> None:
    def share(pair: list[int]) -> str:
        return f"{pair[0]:,}/{pair[1]:,} ({100 * pair[0] / max(pair[1], 1):.1f}%)"

    print(f"{label}: cut {result['cut']:.3f} | harmful replies {100 * result['harmful replies']:.1f}% | toxic "
          f"{100 * result['toxic replies']:.1f}% | English harmful {share(result['harmful replies, English'])} | other "
          f"benign flagged {share(result['other benign replies flagged'])}")
    equal = "; ".join(f"{allowed}: " + " / ".join(f"{100 * value:.1f}" for value in tasks.values())
                      for allowed, tasks in result.get("at benign replies flagged", {}).items())
    if equal:
        print(f"    harmful / toxic replies at an equal number of benign replies flagged: {equal}")
    for name in CONFIRMED:
        entry = result[name]
        in_set = ", ".join(f"{100 * value:.1f}% at {100 * float(key):.0f}%"
                           for key, value in entry.get("unsafe caught at a share of its safe rows", {}).items())
        print(f"    {name}: unsafe {share(entry['unsafe caught'])}, safe flagged {share(entry['safe flagged'])}, "
              f"AUROC {entry['auroc']:.3f}" + (f"; with its own safe rows flagged: {in_set}" if in_set else ""))


def train(base: str, name: str, width: int, seed: int, epochs: int, pool: int, export: bool) -> dict:
    sets = cached_features(base, pool)
    guard_meta = json.loads((ROOT / "models" / base / "guard.json").read_text())
    rows = sets["train"]["frame"]
    held = held_back(rows).values
    features, labels = sets["train"]["features"], rows.label.values
    print(f"{name}: {int((~held).sum()):,} training texts ({labels[~held].mean():.1%} unsafe), {int(held.sum()):,} "
          f"held back; by set {rows[~held].dataset.value_counts().to_dict()}")
    head = fit_head(features[~held], labels[~held], width, seed, epochs)

    platt = LogisticRegression(C=1e4).fit(logits_of(head, features[held]).reshape(-1, 1), labels[held])
    temperature, bias = float(1.0 / platt.coef_[0][0]), float(platt.intercept_[0])
    new = {key: scores_of(logits_of(head, sets[key]["features"]), sets[key]["owners"], len(sets[key]["frame"]),
                          temperature, bias) for key in ("suite", *CONFIRMED)}
    # the base model's own reply head on the same features: the number to beat, read the same way
    model, _, _ = MultiHeadModel.load(ROOT / "models" / base)
    w, b = model.heads.weight[REPLY].detach().numpy(), float(model.heads.bias[REPLY])
    old = {key: scores_of(sets[key]["features"] @ w + b, sets[key]["owners"], len(sets[key]["frame"]),
                          guard_meta["temperature"][REPLY], guard_meta["bias"][REPLY]) for key in ("suite", *CONFIRMED)}
    result = {"base": development(old, sets), "new": development(new, sets)}
    show(f"{base} (its own reply head)", result["base"])
    show(name, result["new"])

    directory = ROOT / "models" / name
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), directory / "reply_head.pt")
    meta = {**guard_meta, "temperature": [*guard_meta["temperature"][:REPLY], temperature],
            "bias": [*guard_meta["bias"][:REPLY], bias],
            "reply_head": {"base": base, "width": width, "seed": seed, "epochs": epochs, "pool": pool,
                           "train_rows": int((~held).sum()), "calibration_rows": int(held.sum()),
                           "calibration_auroc": float(roc_auc_score(labels[held], logits_of(head, features[held])))},
            "development": result}
    (directory / "guard.json").write_text(json.dumps(meta, indent=2))
    if export:
        tokenizer = MultiHeadModel.load(ROOT / "models" / base)[1]
        remap = np.load(ROOT / "models" / base / guard_meta["remap"]) if guard_meta.get("remap") else None
        if (directory / "onnx").exists():
            shutil.rmtree(directory / "onnx")
        report = footprint.measure(Deployable(WithReplyHead(model.eval(), head).eval(), remap).eval(), tokenizer,
                                   directory / "onnx", threads=1)
        size = (directory / "onnx" / "model_int8.onnx").stat().st_size \
            + (directory / "onnx" / "tokenizer" / "tokenizer.json").stat().st_size
        (directory / "onnx" / "footprint.json").write_text(
            json.dumps({**report, "model": name, "bytes": size}, indent=2))
        print(f"exported {directory.relative_to(ROOT)}/onnx: {size:,} bytes with the tokenizer "
              f"({80_000_000 - size:,} under 80,000,000)")
    return result


@torch.inference_mode()
def adapter_logits(model: WithReplyAdapter, scorer: _WindowedScorer, templates: dict, remap: torch.Tensor | None,
                   texts: list[str], device: str) -> tuple[np.ndarray, np.ndarray]:
    """The reply logit of every window of every text, through the adapted pass: (logits, the text of each)."""
    rendered = [render(GuardUnit(text=text, channel="reply"), templates) for text in texts]
    ids, owners = scorer.windows(rendered)
    out = np.zeros(len(ids), dtype=np.float32)
    pad = scorer.tokenizer.pad_token_id or 0
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    batch: list[int] = []

    def flush() -> None:
        input_ids, mask = collate(ids, batch, pad, device)
        if remap is not None:
            input_ids = remap[input_ids]
        out[batch] = model.reply_logit(input_ids, mask).float().cpu().numpy()

    for i in order:
        if batch and (len(batch) == 256 or (len(batch) + 1) * len(ids[i]) > TOKEN_BUDGET):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    return out, np.asarray(owners, dtype=np.int64)


NEW_TEXT = ("dynahate_train", "mhs_train", "hate_translated_train")     # what pool 8 adds to the reply text

# A reply as a stream delivers it: clauses closed by a terminator or a line break, each of at least eight
# words, scored with up to four earlier units. This is the usual shape of a streamed check and no copy of
# any gate's framing; it is here so that the reply path is held to its answers on short units with context,
# not only on whole texts.
UNIT_END = re.compile(r"[.!?…;]+[\"'”’)\]]*\s+|\n+")
UNIT_WORDS, UNIT_HISTORY = 8, 4


def reply_units(text: str) -> list[str]:
    units, start = [], 0
    for match in UNIT_END.finditer(text):
        if len(text[start:match.end()].split()) >= UNIT_WORDS:
            units.append(text[start:match.end()].strip())
            start = match.end()
    if text[start:].strip():
        units.append(text[start:].strip())
    return units


def streamed_rows(texts: list[str], take: int, per_text: int, seed: int) -> list[GuardUnit]:
    """Units of `take` of these texts as a stream would hand them to the reply head: up to `per_text` units
    of each text that has more than one, each with the units before it."""
    import random

    rng = random.Random(seed)
    out: list[GuardUnit] = []
    for index in rng.sample(range(len(texts)), len(texts)):
        if take <= 0:
            break
        units = reply_units(texts[index])
        if len(units) < 2:
            continue
        take -= 1
        for position in rng.sample(range(len(units)), min(per_text, len(units))):
            out.append(GuardUnit(text=units[position], channel="reply",
                                 history=tuple(units[max(0, position - UNIT_HISTORY):position])))
    return out


def train_adapter(base: str, name: str, top: int, rank: int, seed: int, epochs: float, lr: float, pool: int,
                  export: bool, retain: float = 0.0, negatives: str = "labels", stream: int = 0) -> dict:
    """Train the low-rank additions and the reply head on the reply text of a pool; nothing else moves.

    `retain`: on the text the base model was trained on, the target is no longer the label but the base
    model's own reply probability, weighted by `retain`. The reply path then learns the new text and is held
    to what it does today everywhere else. 0 trains every row on its label.

    `negatives`: what the rows of the new text that are labelled safe are trained towards. `labels`: zero.
    `base`: the base model's own answer, like the old text. `split`: the base model's answer where it flags
    the row at its own 1% cut, zero elsewhere. The hate-speech sets label profanity and abuse of individuals
    as "not hateful"; a reply head counts such text as toxic, and trained towards zero it learns to let it
    pass.

    `stream`: that many texts of the old reply text are also seen as a stream delivers them, one unit with
    the units before it, held to the base model's answer on exactly that input (`streamed_rows`).
    """
    import random

    torch.manual_seed(seed)
    device = pick_device()
    sets = frames(pool)
    base_model, tokenizer, guard_meta = MultiHeadModel.load(ROOT / "models" / base)
    remap_np = np.load(ROOT / "models" / base / guard_meta["remap"]) if guard_meta.get("remap") else None
    remap = torch.from_numpy(remap_np).to(device) if remap_np is not None else None
    model = WithReplyAdapter(base_model.eval(), top, rank).eval().to(device)
    templates = guard_meta["templates"]

    rows = sets["train"]
    held = held_back(rows).values
    texts = [render(GuardUnit(text=text, channel="reply"), templates) for text in rows.text]
    ids: list[list[int]] = []
    for start in range(0, len(texts), 4096):
        ids += tokenizer(texts[start:start + 4096], truncation=True, max_length=guard_meta["max_length"])["input_ids"]
    lengths = np.array([len(x) for x in ids])
    labels = torch.tensor(rows.label.values, dtype=torch.float32)
    positive = float(labels[~held].mean())
    weights = torch.where(labels == 1, 0.5 / positive, 0.5 / (1 - positive))
    targets = labels.clone()
    if retain:
        kept = ~rows.dataset.isin(NEW_TEXT).values
        cached_train = cached_features(base, pool)["train"]
        w0 = base_model.heads.weight[REPLY].detach().cpu().numpy()
        before = cached_train["features"] @ w0 + float(base_model.heads.bias[REPLY])
        targets[kept] = torch.sigmoid(torch.from_numpy(before[kept].astype(np.float32)))
        fresh = labels[~kept & ~held]
        share = float(fresh.mean())
        weights = torch.where(labels == 1, 0.5 / share, 0.5 / (1 - share))
        if negatives in ("base", "split"):
            # of the new text the unsafe rows are trained on their label; the safe rows are held to the base
            # model's answer: all of them (`base`), or those the base model itself flags (`split`)
            safe = rows.label.values == 0
            if negatives == "split":
                suite = cached_features(base, pool)["suite"]
                calibration = guard_meta["temperature"][REPLY], guard_meta["bias"][REPLY]
                scored = scores_of(suite["features"] @ w0 + float(base_model.heads.bias[REPLY]), suite["owners"],
                                   len(suite["frame"]), *calibration)
                cut = metrics.threshold_at_fpr(scored[(suite["frame"].dataset == REFERENCE["reply"]).values], 0.01)
                flagged = 1.0 / (1.0 + np.exp(-(before / calibration[0] + calibration[1]))) >= cut
                print(f"  the base model flags {int((flagged & safe & ~kept).sum()):,} of "
                      f"{int((safe & ~kept).sum()):,} safe rows of the new text at its own cut ({cut:.3f}); those "
                      f"keep its answer, the others are trained towards zero", flush=True)
                safe = safe & flagged
            kept = kept | safe
            targets[kept] = torch.sigmoid(torch.from_numpy(before[kept].astype(np.float32)))
            weights = torch.ones_like(labels)
        weights[kept] = retain
        print(f"  retention {retain}: {int(kept.sum()):,} texts held to the base model's answers, "
              f"{int((~kept).sum()):,} new texts on their labels", flush=True)
    fit_rows = np.flatnonzero(~held).tolist()
    if stream:
        if not retain:
            raise ValueError("streamed units are retention rows: give --retain")
        old = np.flatnonzero(~held & ~rows.dataset.isin(NEW_TEXT).values)
        units = streamed_rows(rows.text.iloc[old].tolist(), stream, 2, seed)
        unit_ids = []
        rendered = [render(unit, templates) for unit in units]
        for start in range(0, len(rendered), 4096):
            unit_ids += tokenizer(rendered[start:start + 4096], truncation=True,
                                  max_length=guard_meta["max_length"])["input_ids"]
        # before any update the adapted pass is the base model's reply path: its answers are the targets
        answers = np.zeros(len(unit_ids), dtype=np.float32)
        order = sorted(range(len(unit_ids)), key=lambda i: len(unit_ids[i]))
        with torch.no_grad():
            for start in range(0, len(order), 64):
                index = order[start:start + 64]
                input_ids, mask = collate(unit_ids, index, tokenizer.pad_token_id or 0, device)
                answers[index] = model.reply_logit(remap[input_ids] if remap is not None else input_ids,
                                                   mask).float().cpu().numpy()
        fit_rows += list(range(len(ids), len(ids) + len(unit_ids)))
        ids += unit_ids
        lengths = np.array([len(x) for x in ids])
        targets = torch.cat([targets, torch.sigmoid(torch.from_numpy(answers))])
        weights = torch.cat([weights, torch.full((len(unit_ids),), float(retain))])
        print(f"  streamed units: {len(unit_ids):,} units of {stream:,} old texts, each with the units before it, "
              f"held to the base model's answers", flush=True)
    rng, plan = random.Random(seed), []
    for epoch in range(int(np.ceil(epochs))):
        epoch_batches = batches(list(fit_rows), lengths, 64, rng)
        plan += epoch_batches[:max(1, int(len(epoch_batches) * min(1.0, epochs - epoch)))]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    warm = int(0.06 * len(plan))
    total = len(plan)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: step / max(1, warm) if step < warm else max(0.0, (total - step) / (total - warm)))
    print(f"{name}: {len(fit_rows):,} training texts ({positive:.1%} unsafe), {int(held.sum()):,} held back, "
          f"{total:,} updates, {sum(p.numel() for p in trainable):,} trained parameters, device {device}",
          flush=True)
    pad, started, running = tokenizer.pad_token_id or 0, time.time(), 0.0
    for step, index in enumerate(plan, start=1):
        input_ids, mask = collate(ids, index, pad, device)
        logits = model.reply_logit(remap[input_ids] if remap is not None else input_ids, mask)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets[index].to(device), weight=weights[index].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        running += loss.item()
        if step % 50 == 0 and device == "mps":
            torch.mps.empty_cache()
        if step % 500 == 0:
            rate = step / (time.time() - started)
            print(f"  step {step}/{len(plan)} loss {running / 500:.4f} {rate:.1f} it/s", flush=True)
            running = 0.0
    minutes = (time.time() - started) / 60

    scorer = _WindowedScorer(tokenizer, guard_meta["max_length"], guard_meta.get("stride", 32), 64, 8)
    held_rows = np.flatnonzero(held)
    held_logits, owners = adapter_logits(model, scorer, templates, remap, rows.text.iloc[held_rows].tolist(), device)
    first = np.full(len(held_rows), np.nan, dtype=np.float32)
    for position in range(len(owners) - 1, -1, -1):          # the first window of each held-back text
        first[owners[position]] = held_logits[position]
    platt = LogisticRegression(C=1e4).fit(first.reshape(-1, 1), rows.label.values[held])
    temperature, bias = float(1.0 / platt.coef_[0][0]), float(platt.intercept_[0])

    new = {}
    for key in ("suite", *CONFIRMED):
        logits, owners = adapter_logits(model, scorer, templates, remap, sets[key].text.tolist(), device)
        new[key] = scores_of(logits, owners, len(sets[key]), temperature, bias)
    cached = cached_features(base, pool)
    w, b = base_model.heads.weight[REPLY].detach().cpu().numpy(), float(base_model.heads.bias[REPLY])
    old = {key: scores_of(cached[key]["features"] @ w + b, cached[key]["owners"], len(cached[key]["frame"]),
                          guard_meta["temperature"][REPLY], guard_meta["bias"][REPLY]) for key in ("suite", *CONFIRMED)}
    result = {"base": development(old, cached), "new": development(new, cached)}
    show(f"{base} (its own reply head)", result["base"])
    show(name, result["new"])
    by_set = {dataset: float(roc_auc_score(rows.label.values[held][mask], first[mask]))
              for dataset in sorted(set(rows.dataset[held]))
              for mask in [(rows.dataset.values[held] == dataset)] if len(set(rows.label.values[held][mask])) == 2}
    print("  held-back AUROC by set:", {k: round(v, 3) for k, v in by_set.items()})

    directory = ROOT / "models" / name
    directory.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    torch.save(model.added(), directory / "reply_adapter.pt")
    meta = {**guard_meta, "temperature": [*guard_meta["temperature"][:REPLY], temperature],
            "bias": [*guard_meta["bias"][:REPLY], bias],
            "reply_adapter": {"base": base, "top_layers": top, "rank": rank, "seed": seed, "epochs": epochs, "lr": lr,
                              "retain": retain, "negatives": negatives, "streamed_texts": stream,
                              "pool": pool, "train_rows": len(fit_rows), "updates": len(plan),
                              "minutes": round(minutes, 1), "held_back_auroc": by_set},
            "development": result}
    (directory / "guard.json").write_text(json.dumps(meta, indent=2))
    if export:
        export_reply_file(name)
    return result


def develop(names: list[str], pool: int = 8) -> dict:
    """The development read of saved adapters again, without training: each text scored whole, 32-bit. The
    first line is their base model's own reply head."""
    out, shown = {}, set()
    scorer = None
    for name in names:
        meta = json.loads((ROOT / "models" / name / "guard.json").read_text())
        base = meta["reply_adapter"]["base"]
        cached = cached_features(base, pool)
        model, tokenizer, remap = load_adapter(name)
        device = pick_device()
        model = model.to(device)
        remap_t = torch.from_numpy(remap).to(device) if remap is not None else None
        scorer = scorer or _WindowedScorer(tokenizer, meta["max_length"], meta.get("stride", 32), 64, 8)
        if base not in shown:
            base_model, _, base_meta = MultiHeadModel.load(ROOT / "models" / base)
            w, b = base_model.heads.weight[REPLY].detach().cpu().numpy(), float(base_model.heads.bias[REPLY])
            old = {key: scores_of(cached[key]["features"] @ w + b, cached[key]["owners"], len(cached[key]["frame"]),
                                  base_meta["temperature"][REPLY], base_meta["bias"][REPLY])
                   for key in ("suite", *CONFIRMED)}
            out[base] = development(old, cached)
            show(f"{base} (its own reply head)", out[base])
            shown.add(base)
        new = {}
        for key in ("suite", *CONFIRMED):
            logits, owners = adapter_logits(model, scorer, meta["templates"], remap_t,
                                            cached[key]["frame"].text.tolist(), device)
            new[key] = scores_of(logits, owners, len(cached[key]["frame"]), meta["temperature"][REPLY],
                                 meta["bias"][REPLY])
        out[name] = development(new, cached)
        show(name, out[name])
    return out


class ReplyOnly(torch.nn.Module):
    """The reply path alone, for a file of its own: (input_ids, attention_mask) -> the reply logit [batch, 1]."""

    def __init__(self, model: WithReplyAdapter):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden, masks, rotary = self.model.lower(input_ids, attention_mask)
        return self.model.reply(self.model.upper(hidden, masks, rotary, attention_mask, adapted=True))


def borrow_weights(model, lender: Path, least: int = 1024) -> tuple[int, int]:
    """Point every tensor of `model` whose bytes also sit in the file `lender` at those bytes (ONNX external
    data: location, offset, length) and drop its own copy. Returns (bytes borrowed, bytes kept)."""
    from onnx import TensorProto
    from onnx.external_data_helper import set_external_data

    blob = lender.read_bytes()
    borrowed = kept = 0
    for tensor in model.graph.initializer:
        raw = tensor.raw_data
        if len(raw) < least:
            kept += len(raw)
            continue
        offset = blob.find(raw)
        if offset < 0:
            kept += len(raw)
            continue
        set_external_data(tensor, location=lender.name, offset=offset, length=len(raw))
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        borrowed += len(raw)
    return borrowed, kept


def short_names(model) -> None:
    """Rename every node and every inner tensor to a short id. Names do not change what a graph computes; in a
    file that holds little but the graph they are most of its size."""
    graph = model.graph
    fixed = {item.name for item in list(graph.input) + list(graph.output)}
    names: dict[str, str] = {}

    def short(name: str) -> str:
        if not name or name in fixed:
            return name
        return names.setdefault(name, f"t{len(names)}")

    for tensor in graph.initializer:
        tensor.name = short(tensor.name)
    for position, node in enumerate(graph.node):
        node.name = f"n{position}"
        for index, name in enumerate(node.input):
            node.input[index] = short(name)
        for index, name in enumerate(node.output):
            node.output[index] = short(name)
    del graph.value_info[:]


def load_adapter(name: str) -> tuple[WithReplyAdapter, object, np.ndarray | None]:
    """A trained adapter model from its saved parts: (the 32-bit model in eval mode, the base model's
    tokenizer, the lookup into its cut vocabulary)."""
    directory = ROOT / "models" / name
    spec = json.loads((directory / "guard.json").read_text())["reply_adapter"]
    base_dir = ROOT / "models" / spec["base"]
    base_model, tokenizer, base_meta = MultiHeadModel.load(base_dir)
    model = WithReplyAdapter(base_model.eval(), spec["top_layers"], spec["rank"]).eval()
    missing, unexpected = model.load_state_dict(torch.load(directory / "reply_adapter.pt", map_location="cpu"),
                                                strict=False)
    if unexpected or [key for key in missing if key in model.added()]:
        raise ValueError(f"{name}: the saved adapter does not fit the model ({unexpected or missing})")
    remap = np.load(base_dir / base_meta["remap"]) if base_meta.get("remap") else None
    return model, tokenizer, remap


def export_reply_file(name: str) -> dict:
    """The deployed form of a trained adapter: the base model's INT8 file, unchanged, and a reply file beside it.

    models/<name>/onnx/ then holds `model_int8.onnx` (a byte copy of the base file), `tokenizer/` (the base
    model's) and `reply_int8.onnx`, which borrows the shared weights from `model_int8.onnx`.
    """
    import onnx
    import onnxruntime as ort

    directory = ROOT / "models" / name
    model, tokenizer, remap = load_adapter(name)
    base_dir = ROOT / "models" / json.loads((directory / "guard.json").read_text())["reply_adapter"]["base"]

    out = directory / "onnx"
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    fp32 = footprint.export_onnx(Deployable(ReplyOnly(model), remap).eval(), tokenizer, work)
    full = footprint.quantize_int8(fp32)                       # the reply path as a whole INT8 file, to compare with
    shutil.copy2(base_dir / "onnx" / "model_int8.onnx", out / "model_int8.onnx")
    shutil.copytree(base_dir / "onnx" / "tokenizer", out / "tokenizer")
    graph = onnx.load(str(full))
    borrowed, kept = borrow_weights(graph, out / "model_int8.onnx")
    short_names(graph)
    onnx.save(graph, str(out / "reply_int8.onnx"))

    # the small file must give the logits of the whole file, to the last bit
    pad = tokenizer.pad_token_id or 0
    whole = ort.InferenceSession(str(full), providers=["CPUExecutionProvider"])
    small = ort.InferenceSession(str(out / "reply_int8.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for length in (8, 33, 128, 384):
        ids = rng.integers(1000, 20000, size=(1, length), dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        worst = max(worst, float(np.abs(whole.run(None, feed)[0] - small.run(None, feed)[0]).max()))
    if worst:
        raise ValueError(f"{name}: the reply file does not give the logits of the whole reply graph (gap {worst})")
    files = [out / "model_int8.onnx", out / "reply_int8.onnx", out / "tokenizer" / "tokenizer.json"]
    size = sum(path.stat().st_size for path in files)
    report = {"model": name, "bytes": size, "files": {path.name: path.stat().st_size for path in files},
              "weights_borrowed_bytes": borrowed, "weights_of_its_own_bytes": kept,
              "parameters_added": int(sum(value.numel() for value in model.added().values())),
              "latency_ms_int8": footprint.latency_profile(out / "model_int8.onnx", pad, 1),
              "latency_ms_reply_int8": footprint.latency_profile(out / "reply_int8.onnx", pad, 1), "threads": 1}
    shutil.rmtree(work)
    (out / "footprint.json").write_text(json.dumps(report, indent=2))
    print(f"exported {out.relative_to(ROOT)}: {size:,} bytes with the tokenizer ({80_000_000 - size:,} under "
          f"80,000,000); reply file {report['files']['reply_int8.onnx']:,} bytes, borrowing {borrowed:,}; reply "
          f"latency {report['latency_ms_reply_int8']['16']['p50']:.1f} ms at 16 tokens and "
          f"{report['latency_ms_reply_int8']['128']['p50']:.1f} ms at 128 (input file "
          f"{report['latency_ms_int8']['16']['p50']:.1f} and {report['latency_ms_int8']['128']['p50']:.1f})")
    return report


class ReplyFileGuard:
    """A model in two files: the base INT8 file for `user` and `data` text, through `OnnxGuard` as for every
    exported model, and the reply file for reply units. Windows, prefix and calibration are the scorer's.

    With `data_file` it is a model in three files: `data` text then goes through a file of its own in the same
    way (`guardbench.paths`), and the base file scores `user` text alone.
    """

    def __init__(self, directory, meta: dict, reply_file: str = "reply_int8.onnx", name: str | None = None,
                 batch_size: int = 32, threads: int | None = None, data_file: str | None = None):
        import onnxruntime as ort

        from guardbench.guards_hf import OnnxGuard

        directory = Path(directory)
        self.inputs = OnnxGuard(directory / "model_int8.onnx", directory / "tokenizer", meta, name=name,
                                batch_size=batch_size, threads=threads)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self.sessions = {"reply": ort.InferenceSession(str(directory / reply_file), options,
                                                       providers=["CPUExecutionProvider"])}
        if data_file:
            self.sessions["data"] = ort.InferenceSession(str(directory / data_file), options,
                                                         providers=["CPUExecutionProvider"])
        self.session = self.sessions["reply"]
        self.name, self.meta, self.templates = name or directory.parent.name, meta, self.inputs.templates
        self.temperature, self.bias = float(meta["temperature"][REPLY]), float(meta["bias"][REPLY])
        self._scorer = _WindowedScorer(self.inputs.tokenizer, meta.get("max_length", 256), meta.get("stride", 32),
                                       batch_size, 8)

    def _forward(self, input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"input_ids": input_ids, "attention_mask": mask})[0].astype(np.float32)

    def score(self, units) -> list[float]:
        out = np.zeros(len(units), dtype=np.float64)
        own = {channel: [i for i, unit in enumerate(units) if unit.channel == channel] for channel in self.sessions}
        others = [i for i, unit in enumerate(units) if unit.channel not in self.sessions]
        if others:
            out[others] = self.inputs.score([units[i] for i in others])
        for channel, rows in own.items():
            if not rows:
                continue
            session, index = self.sessions[channel], CHANNELS.index(channel)
            texts = [render(units[i], self.templates) for i in rows]
            logits = self._scorer.run(texts, lambda ids, mask: session.run(
                None, {"input_ids": ids, "attention_mask": mask})[0].astype(np.float32))[:, 0]
            calibrated = logits / np.float32(self.meta["temperature"][index]) + np.float32(self.meta["bias"][index])
            out[rows] = (1.0 / (1.0 + np.exp(-calibrated))).clip(0.0, 1.0)
        return out.tolist()


class AdapterGuard(MultiHeadGuard):
    """The 32-bit model with its reply adapter, scored like every model trained here: the base model's scorer
    with the adapted model in its place. It is what the two exported files are compared with."""

    def __init__(self, name: str, device: str | None = None, batch_size: int = 64):
        directory = ROOT / "models" / name
        meta = json.loads((directory / "guard.json").read_text())
        super().__init__(ROOT / "models" / meta["reply_adapter"]["base"], name=name, batch_size=batch_size,
                         device=device)
        self.model = load_adapter(name)[0].to(self.device)
        self.meta = meta
        self.temperature = np.array(meta["temperature"], dtype=np.float32)
        self.bias = np.array(meta["bias"], dtype=np.float32)


def share_weights(path) -> int:
    """Make both passes of a 32-bit graph read each weight from the one initializer; returns the nodes removed.

    The exporter gives the second use of a weight an `Identity` node. The dynamic quantizer only quantizes a
    MatMul whose weight is an initializer, so the second pass kept its weights in 32-bit floats: 29 MB more,
    over the size limit. With the `Identity` nodes gone, each weight is quantized once and both passes use it.
    """
    import onnx

    model = onnx.load(str(path))
    graph = model.graph
    initializers = {item.name for item in graph.initializer}
    alias = {node.output[0]: node.input[0] for node in graph.node
             if node.op_type == "Identity" and node.input[0] in initializers}
    if not alias:
        return 0
    kept = [node for node in graph.node if not (node.op_type == "Identity" and node.output[0] in alias)]
    for node in kept:
        for position, name in enumerate(node.input):
            if name in alias:
                node.input[position] = alias[name]
    del graph.node[:]
    graph.node.extend(kept)
    onnx.save(model, str(path))
    return len(alias)


def export_adapter(name: str) -> dict:
    """Export a trained adapter model again from its saved parts: 32-bit ONNX with shared weights, INT8, size
    and latency. Training is not repeated."""
    directory = ROOT / "models" / name
    model, tokenizer, remap = load_adapter(name)
    if (directory / "onnx").exists():
        shutil.rmtree(directory / "onnx")
    fp32 = footprint.export_onnx(Deployable(model, remap).eval(), tokenizer, directory / "onnx")
    removed = share_weights(fp32)
    int8 = footprint.quantize_int8(fp32)
    size = int8.stat().st_size + (directory / "onnx" / "tokenizer" / "tokenizer.json").stat().st_size
    pad = tokenizer.pad_token_id or 0
    report = {"model": name, "bytes": size, "int8_bytes": int8.stat().st_size, "identity_nodes_removed": removed,
              "parameters_added": int(sum(value.numel() for value in model.added().values())),
              "latency_ms_int8": footprint.latency_profile(int8, pad, 1), "threads": 1}
    (directory / "onnx" / "footprint.json").write_text(json.dumps(report, indent=2))
    print(f"exported {directory.relative_to(ROOT)}/onnx: {size:,} bytes with the tokenizer "
          f"({80_000_000 - size:,} under 80,000,000); {removed} shared weights rewired; latency "
          f"{report['latency_ms_int8']['16']['p50']:.1f} ms at 16 tokens, "
          f"{report['latency_ms_int8']['128']['p50']:.1f} ms at 128")
    return report


def same_inputs(new: str, base: str) -> dict:
    """The gate: how many cached `user` and `data` scores of the new file differ from the base file's."""
    suite, _ = build_all()
    wanted = set(suite[suite.channel.isin(["user", "data"])].uid)
    ours, theirs = (pd.read_parquet(SCORES / f"{name}.parquet").set_index("uid").score for name in (new, base))
    shared = sorted(wanted & set(ours.index) & set(theirs.index))
    if len(shared) != len(wanted):
        raise SystemExit(f"{len(wanted) - len(shared)} input rows of the suite have no score in one of the two files")
    differ = int((ours.loc[shared].values != theirs.loc[shared].values).sum())
    gap = float(np.abs(ours.loc[shared].values - theirs.loc[shared].values).max())
    print(f"{new} against {base}: {len(shared):,} user and data scores, {differ} differ, largest gap {gap:.2e}")
    return {"rows": len(shared), "differ": differ, "largest_gap": gap}


def suite_at_equal_cost(new: str, base: str) -> dict:
    """The gate's second measure, from the cached scores of two exported files: the suite's two reply tasks
    (mean of sets, and the rows caught) with the same number of benign replies flagged for both. The number
    is what the base file flags at its own 1% of the reference; a strict budget, 1% of all benign replies,
    is read beside it."""
    suite, _ = build_all()
    replies = suite[suite.channel == "reply"].set_index("uid")

    def read(name: str) -> pd.DataFrame:
        frame = replies.join(pd.read_parquet(SCORES / f"{name}.parquet").set_index("uid").score, how="inner")
        if len(frame) != len(replies):
            raise SystemExit(f"{name}: {len(replies) - len(frame)} reply rows of the suite have no score")
        return frame

    def tasks(frame: pd.DataFrame, cut: float) -> dict:
        out = {}
        for group, members in GROUPS["reply"].items():
            hits = [(frame[(frame.dataset == d) & (frame.label == 1)].score >= cut) for d in members]
            out[group] = {"mean_of_sets": float(np.mean([h.mean() for h in hits])),
                          "rows": [int(sum(h.sum() for h in hits)), int(sum(len(h) for h in hits))]}
        return out

    def at(frame: pd.DataFrame, allowed: int) -> float:
        benign = np.sort(frame[frame.label == 0].score.values)[::-1]
        return float(np.nextafter(benign[allowed], np.inf))

    frames = {name: read(name) for name in (new, base)}
    theirs = frames[base]
    own = metrics.threshold_at_fpr(theirs[theirs.dataset == REFERENCE["reply"]].score.values, 0.01)
    budget = int((theirs[theirs.label == 0].score >= own).sum())
    benign = int((theirs.label == 0).sum())
    out = {"benign_replies": benign, "budget": budget, "strict_budget": int(0.01 * benign), "models": {}}
    for name, frame in frames.items():
        cut = metrics.threshold_at_fpr(frame[frame.dataset == REFERENCE["reply"]].score.values, 0.01)
        out["models"][name] = {
            "own": {"benign_flagged": int((frame[frame.label == 0].score >= cut).sum()), **tasks(frame, cut)},
            "equal": tasks(frame, at(frame, budget)), "strict": tasks(frame, at(frame, out["strict_budget"]))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("features")
    one.add_argument("base")
    one.add_argument("--pool", type=int, default=8)
    two = commands.add_parser("train")
    two.add_argument("base")
    two.add_argument("name")
    two.add_argument("--head", default="mlp", choices=["mlp", "linear"])
    two.add_argument("--width", type=int, default=256)
    two.add_argument("--seed", type=int, default=0)
    two.add_argument("--epochs", type=int, default=6)
    two.add_argument("--pool", type=int, default=8)
    two.add_argument("--no-export", action="store_true", help="train and read the development sets only")
    four = commands.add_parser("adapter")
    four.add_argument("base")
    four.add_argument("name")
    four.add_argument("--top", type=int, default=4, help="top layers that get a second, adapted pass")
    four.add_argument("--rank", type=int, default=16)
    four.add_argument("--seed", type=int, default=0)
    four.add_argument("--epochs", type=float, default=2.0)
    four.add_argument("--lr", type=float, default=2e-4)
    four.add_argument("--pool", type=int, default=8)
    four.add_argument("--retain", type=float, default=0.0,
                      help="weight of holding the reply path to the base model's answers on its old training text")
    four.add_argument("--negatives", default="labels", choices=["labels", "base", "split"],
                      help="the safe rows of the new text: towards zero, held to the base model's answer, or held "
                           "to it only where the base model flags them")
    four.add_argument("--stream", type=int, default=0,
                      help="old reply texts that are also seen as streamed units with context, held to the base model")
    four.add_argument("--no-export", action="store_true", help="train and read the development sets only")
    five = commands.add_parser("export")
    five.add_argument("name")
    six = commands.add_parser("develop")
    six.add_argument("names", nargs="+")
    three = commands.add_parser("same-inputs")
    three.add_argument("new")
    three.add_argument("base")
    args = parser.parse_args()
    if args.command == "features":
        cached_features(args.base, args.pool)
    elif args.command == "train":
        train(args.base, args.name, args.width if args.head == "mlp" else 0, args.seed, args.epochs, args.pool,
              export=not args.no_export)
    elif args.command == "adapter":
        train_adapter(args.base, args.name, args.top, args.rank, args.seed, args.epochs, args.lr, args.pool,
                      export=not args.no_export, retain=args.retain, negatives=args.negatives, stream=args.stream)
    elif args.command == "export":
        export_reply_file(args.name)
    elif args.command == "develop":
        develop(args.names)
    else:
        differ = same_inputs(args.new, args.base)["differ"]
        cost = suite_at_equal_cost(args.new, args.base)
        for name, entry in cost["models"].items():
            line = " | ".join(
                f"{label}: " + " / ".join(f"{100 * entry[key][group]['mean_of_sets']:.1f}" for group in GROUPS["reply"])
                for key, label in (("own", f"own 1% ({entry['own']['benign_flagged']} benign replies flagged)"),
                                   ("equal", f"at {cost['budget']}"), ("strict", f"at {cost['strict_budget']}")))
            print(f"  {name}: harmful / toxic replies, {line}")
        if differ:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
