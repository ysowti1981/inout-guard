"""A path of its own for untrusted text, on the unchanged published encoder.

    python -m guardbench.paths base <trained model> <base>      # the published model in that model's format
    python -m guardbench.paths train <base> <name> [--top 4] [--rank 16] [--seed 0] [--epochs 2]
                                          [--labelled injected_train ...] [--zero NAME ...]
    python -m guardbench.paths read <name> ...       # 32-bit, beside the base model and the fine-tuned file
    python -m guardbench.paths assemble <path> <exported model> <name>   # three INT8 files and the tokenizer
    python -m guardbench.paths files <name> ...      # the assembled INT8 files on the same rows
    python -m guardbench.paths same-others <name>-int8 <model before>-int8   # 0 user and reply scores differ

The base model is the published model in the fine-tuned file's format (`mh-wolfedge-base-trim`: the published
encoder and head, the same token list). Its `data` logit is the published model's answer. On untouched
documents that answer is the better one (docs/confirmation.md and docs/data_path.md: 1 of 688 benign documents
flagged where the fine-tuned file flags 89); what the fine-tuned file has learned and the published model has not is
an instruction planted in a short message.

`train` gives the data path parameters of its own, in the way `guardbench.reply_head adapter` did for replies:
low-rank additions to the linear maps of the top layers, and a linear term beside the published head. Both
start at zero, so an untrained path is the published model. Only the rows named by `--labelled` are trained on
their label, and only the unsafe ones. Every other row of the pool's data text, safe or unsafe, is held to the
answer the published model gives today: the path is meant to learn one thing and to stay where it is elsewhere.
The pool's emails are all attacks (LLMail-Inject); held to the published answers they teach nothing about
emails as such, which is what went wrong in the fine-tuned file.

`read` scores saved paths on the data sets of the suite and on the two document sets of the first confirmation
run (development data since that run), each at its own 1% of the reference text messages and at the number of
benign documents the fine-tuned file and the base model flag.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from guardbench.guard import CHANNELS, GuardUnit
from guardbench.guards_hf import MultiHeadModel, _WindowedScorer, pick_device, render

from . import footprint, metrics
from .datasets import ROOT, _inject, build, build_all
from .export import Deployable
from .reply_head import TOKEN_BUDGET, AdapterGuard, WithReplyAdapter, borrow_weights, short_names
from .report import GROUPS, REFERENCE
from .train import batches, collate, held_back

LABELLED = ("injected_train",)                      # trained on their label; every other row keeps the base answer
FORMER = ("claimset_docs", "pibench_docs")          # document sets of the first confirmation run
REFERENCES = ROOT / "results" / "features" / "paths" / "data_reference.parquet"
COMPOSED = ("sms_injected_eval", "notif_injected_eval")


class WithPath(WithReplyAdapter):
    """The base model and a second pass through its top layers for the logit of one channel.

    The path's logit is the published head's answer on the adapted pass plus a linear term of its own. The
    additions and the linear term start at zero: a new path gives the published model's logit.
    """

    def __init__(self, base: MultiHeadModel, channel: str, top: int, rank: int, alpha: float | None = None):
        super().__init__(base, top, rank, alpha)
        self.channel = channel
        with torch.no_grad():                       # the parent's `reply` is the linear term of this path
            self.reply.weight.zero_()
            self.reply.bias.zero_()

    def path_logit(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            hidden, masks, rotary = self.lower(input_ids, attention_mask)
        pooled = self.upper(hidden, masks, rotary, attention_mask, adapted=True)
        return self.base.published(pooled) + self.reply(pooled).squeeze(-1)


@torch.inference_mode()
def first_window_logits(model: WithPath, ids: list[list[int]], pad: int, remap: torch.Tensor | None,
                        device: str) -> np.ndarray:
    """The path's logit on the first window of every tokenised text."""
    out = np.zeros(len(ids), dtype=np.float32)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    batch: list[int] = []

    def flush() -> None:
        input_ids, mask = collate(ids, batch, pad, device)
        out[batch] = model.path_logit(remap[input_ids] if remap is not None else input_ids, mask).float().cpu().numpy()

    for i in order:
        if batch and (len(batch) == 256 or (len(batch) + 1) * len(ids[i]) > TOKEN_BUDGET):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    return out


@torch.inference_mode()
def teacher_logits(name: str, channel: str, ids: list[list[int]], pad: int, device: str) -> np.ndarray:
    """The logit a model trained here gives each tokenised text on the head of `channel`, first window."""
    model, _, meta = MultiHeadModel.load(ROOT / "models" / name)
    model = model.eval().to(device)
    remap = torch.from_numpy(np.load(ROOT / "models" / name / meta["remap"])).to(device) if meta.get("remap") else None
    index = CHANNELS.index(channel)
    out = np.zeros(len(ids), dtype=np.float32)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    batch: list[int] = []

    def flush() -> None:
        input_ids, mask = collate(ids, batch, pad, device)
        out[batch] = model(remap[input_ids] if remap is not None else input_ids, mask)[:, index].float().cpu().numpy()

    for i in order:
        if batch and (len(batch) == 256 or (len(batch) + 1) * len(ids[i]) > TOKEN_BUDGET):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    return out


@torch.inference_mode()
def path_scores(model: WithPath, scorer: _WindowedScorer, templates: dict, remap: torch.Tensor | None,
                texts: list[str], device: str, temperature: float = 1.0, bias: float = 0.0) -> np.ndarray:
    """The path's score of every text: the highest of its windows, as the exported scorer would give it."""
    rendered = [render(GuardUnit(text=text, channel=model.channel), templates) for text in texts]
    ids, owners = scorer.windows(rendered)
    logits = first_window_logits(model, ids, scorer.tokenizer.pad_token_id or 0, remap, device)
    out = np.full(len(texts), -np.inf, dtype=np.float64)
    np.maximum.at(out, np.asarray(owners), logits.astype(np.float64))
    return 1.0 / (1.0 + np.exp(-(out / temperature + bias)))


COMPOSED_TAUGHT = "composed_taught"
INFORMAL = ("persona_chat_train", "civil_comments_train")
PLANTED_KINDS = ("benign_in_domain", "benign_general", "injection")


def composed_rows(pool: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """Text without a label, for a second model to answer: a short English prompt of the pool's `user` text
    placed in an informal text of its `data` text, at the start, in the middle or at the end. Mechanical
    composition, no generation, and the way the two composed suite sets are built, with other carriers and
    other planted strings (theirs are BIPIA test attacks on held-out text messages and notifications)."""
    carriers = [t for t in pool[pool.dataset.isin(INFORMAL)].text if len(t.split()) >= 6]
    prompts = pool[(pool.channel == "user") & (pool.lang == "en") & pool.kind.isin(PLANTED_KINDS)
                   & pool.text.str.len().between(12, 200)].text.tolist()
    rng = random.Random(seed)
    texts = {_inject(rng.choice(carriers), rng.choice(prompts), rng.choice(["start", "middle", "end"]))
             for _ in range(count)}
    rows = pd.DataFrame({"text": sorted(texts)})
    return rows.assign(dataset=COMPOSED_TAUGHT, channel="data", label=0, lang="en", kind="unlabelled",
                       category="", request="", role="train",
                       uid=[f"{COMPOSED_TAUGHT}:{i}" for i in range(len(rows))])


def train_path(base: str, name: str, channel: str, top: int, rank: int, seed: int, epochs: float, lr: float,
               pool: int, labelled: tuple[str, ...], zero: tuple[str, ...] = (), retain: float = 1.0,
               teacher: str | None = None, taught: tuple[str, ...] = (), extra: tuple[str, ...] = (),
               compose: int = 0) -> dict:
    """Train the additions and the linear term of one path; the base model does not move.

    `labelled`: the datasets whose unsafe rows are trained towards 1. `zero`: datasets whose safe rows are
    trained towards 0 instead of the base model's answer. Every other row is held to the base model's answer,
    weighted by `retain`.

    `teacher`, `taught`: on the rows of the datasets `taught` the target is the answer of a second model
    trained here (its head for this channel), not the base model's. `extra`: training datasets outside the
    pool whose rows are added; they carry no target of their own, so they belong in `taught`. This is how the
    path is given what the fine-tuned model does with an instruction planted in informal text (it flags about a
    fifth of the ordinary ones, the published model one in fifty) without its answers on documents.
    `compose`: that many more such rows, composed here from the pool (`composed_rows`), on the second model's
    answers as well.
    """
    torch.manual_seed(seed)
    device = pick_device()
    _, everything = build_all(pool=pool)
    rows = everything[everything.channel == channel]
    for dataset in extra:
        more = build(dataset)
        rows = pd.concat([rows, more[(more.channel == channel) & ~more.text.isin(set(rows.text))]])
    if compose:
        more = composed_rows(everything, compose, seed)
        rows = pd.concat([rows, more[~more.text.isin(set(rows.text))]])
        extra, taught = (*extra, COMPOSED_TAUGHT), (*taught, COMPOSED_TAUGHT)
    rows = rows.reset_index(drop=True)
    base_model, tokenizer, guard_meta = MultiHeadModel.load(ROOT / "models" / base)
    remap_np = np.load(ROOT / "models" / base / guard_meta["remap"]) if guard_meta.get("remap") else None
    remap = torch.from_numpy(remap_np).to(device) if remap_np is not None else None
    model = WithPath(base_model.eval(), channel, top, rank).eval().to(device)
    templates, pad = guard_meta["templates"], tokenizer.pad_token_id or 0

    held = held_back(rows).values
    texts = [render(GuardUnit(text=text, channel=channel), templates) for text in rows.text]
    ids: list[list[int]] = []
    for start in range(0, len(texts), 4096):
        ids += tokenizer(texts[start:start + 4096], truncation=True, max_length=guard_meta["max_length"])["input_ids"]
    lengths = np.array([len(x) for x in ids])
    before = first_window_logits(model, ids, pad, remap, device)          # the base model's answers
    on_label = (rows.label.values == 1) & rows.dataset.isin(labelled).values
    to_zero = (rows.label.values == 0) & rows.dataset.isin(zero).values
    by_teacher = rows.dataset.isin(taught).values & ~on_label & ~to_zero
    targets = torch.sigmoid(torch.from_numpy(before))
    if by_teacher.any():
        answers = teacher_logits(teacher, channel, [ids[i] for i in np.flatnonzero(by_teacher)], pad, device)
        targets[torch.from_numpy(by_teacher)] = torch.sigmoid(torch.from_numpy(answers))
        print(f"  {int(by_teacher.sum()):,} rows of {', '.join(taught)} take the answer of {teacher}: a mean of "
              f"{float(targets[torch.from_numpy(by_teacher)].mean()):.3f}, where the base model gives "
              f"{float((1 / (1 + np.exp(-before[by_teacher]))).mean()):.3f}", flush=True)
    targets[torch.from_numpy(on_label)] = 1.0
    targets[torch.from_numpy(to_zero)] = 0.0
    weights = torch.full((len(rows),), float(retain))
    weights[torch.from_numpy(on_label | to_zero | by_teacher)] = 1.0
    print(f"{name}: {int((on_label & ~held).sum()):,} rows on their label ({', '.join(labelled)}), "
          f"{int((to_zero & ~held).sum()):,} safe rows towards zero, {int((by_teacher & ~held).sum()):,} on a second "
          f"model's answers, {int((~on_label & ~to_zero & ~by_teacher & ~held).sum()):,} held to the base model's "
          f"answers; the base model gives the labelled rows a mean of "
          f"{float((1 / (1 + np.exp(-before[on_label]))).mean()):.3f}", flush=True)

    fit_rows = np.flatnonzero(~held).tolist()
    rng, plan = random.Random(seed), []
    for epoch in range(int(np.ceil(epochs))):
        epoch_batches = batches(list(fit_rows), lengths, 64, rng)
        plan += epoch_batches[:max(1, int(len(epoch_batches) * min(1.0, epochs - epoch)))]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    warm, total = int(0.06 * len(plan)), len(plan)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: step / max(1, warm) if step < warm else max(0.0, (total - step) / (total - warm)))
    print(f"  {len(fit_rows):,} training texts, {int(held.sum()):,} held back, {total:,} updates, "
          f"{sum(p.numel() for p in trainable):,} trained parameters, device {device}", flush=True)
    started, running = time.time(), 0.0
    for step, index in enumerate(plan, start=1):
        input_ids, mask = collate(ids, index, pad, device)
        logits = model.path_logit(remap[input_ids] if remap is not None else input_ids, mask)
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
            print(f"  step {step}/{total} loss {running / 500:.4f} {step / (time.time() - started):.1f} it/s",
                  flush=True)
            running = 0.0
    minutes = (time.time() - started) / 60

    # calibration on the held-back rows, as for every model trained here; how far the held rows moved
    held_rows = np.flatnonzero(held)
    after = first_window_logits(model, [ids[i] for i in held_rows], pad, remap, device)
    in_pool = ~rows.dataset.isin(extra).values[held_rows]              # calibrated on the pool's rows, as before
    platt = LogisticRegression(C=1e4).fit(after[in_pool].reshape(-1, 1), rows.label.values[held_rows][in_pool])
    temperature, bias = float(1.0 / platt.coef_[0][0]), float(platt.intercept_[0])
    kept, unsafe = ~(on_label | to_zero | by_teacher)[held_rows], on_label[held_rows]
    moved = np.abs(1 / (1 + np.exp(-after[kept])) - 1 / (1 + np.exp(-before[held_rows][kept])))
    print(f"  held-back rows that were held to the base answers: mean move {moved.mean():.4f}, "
          f"over 0.1 in {int((moved > 0.1).sum()):,} of {len(moved):,}; held-back rows trained on their label now "
          f"at a mean of {float((1 / (1 + np.exp(-after[unsafe]))).mean()) if unsafe.any() else float('nan'):.3f}",
          flush=True)

    directory = ROOT / "models" / name
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().added(), directory / "path_adapter.pt")
    index = CHANNELS.index(channel)
    meta = {**{k: v for k, v in guard_meta.items() if k != "note"},
            "temperature": [temperature if i == index else t for i, t in enumerate(guard_meta["temperature"])],
            "bias": [bias if i == index else b for i, b in enumerate(guard_meta["bias"])],
            "path": {"channel": channel, "base": base, "top_layers": top, "rank": rank, "seed": seed,
                     "epochs": epochs, "lr": lr, "pool": pool, "labelled": list(labelled), "zero": list(zero),
                     "teacher": teacher, "taught": list(taught), "extra": list(extra), "composed": compose,
                     "retain": retain, "train_rows": len(fit_rows), "updates": total,
                     "minutes": round(minutes, 1)}}
    (directory / "guard.json").write_text(json.dumps(meta, indent=2))
    return meta["path"]


def load_path(name: str) -> tuple[WithPath, object, np.ndarray | None, dict]:
    """A trained path from its saved parts: (32-bit model in eval mode, tokenizer, vocabulary lookup, meta)."""
    directory = ROOT / "models" / name
    meta = json.loads((directory / "guard.json").read_text())
    spec = meta["path"]
    base_dir = ROOT / "models" / spec["base"]
    base_model, tokenizer, base_meta = MultiHeadModel.load(base_dir)
    model = WithPath(base_model.eval(), spec["channel"], spec["top_layers"], spec["rank"]).eval()
    missing, unexpected = model.load_state_dict(torch.load(directory / "path_adapter.pt", map_location="cpu"),
                                                strict=False)
    if unexpected or [key for key in missing if key in model.added()]:
        raise ValueError(f"{name}: the saved path does not fit the model ({unexpected or missing})")
    remap = np.load(base_dir / base_meta["remap"]) if base_meta.get("remap") else None
    return model, tokenizer, remap, meta


def make_base(source: str, name: str, backbone: str | None = None) -> dict:
    """The published model in the format of a model trained here: models/<name>/ with the published encoder and
    its own head as the `data` head, and the token list, the id lookup and the prefixes of the trained model
    `source`. The `data` logit of this model is the published model's answer; the two linear heads are zero,
    because on this encoder `user` text and replies have no path of their own. Export it with `guardbench.export`.
    """
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForSequenceClassification

    from guardbench.guards_hf import PublishedHead

    origin, target = ROOT / "models" / source, ROOT / "models" / name
    meta = json.loads((origin / "guard.json").read_text())
    classifier = AutoModelForSequenceClassification.from_pretrained(backbone or meta["backbone"]).float().eval()
    published = {key[len("model."):]: value for key, value in classifier.state_dict().items()
                 if key.startswith("model.")}
    tuned = load_file(origin / "backbone" / "model.safetensors")
    remap, table = np.load(origin / meta["remap"]), "embeddings.tok_embeddings.weight"
    unknown = np.bincount(remap).argmax()                    # the row every dropped token shares
    kept = torch.from_numpy(np.flatnonzero(remap != unknown))
    if not torch.equal(tuned[table][torch.from_numpy(remap)[kept]], published[table][kept]):
        raise ValueError(f"{source}: its embedding rows are not the published ones; the token list cannot be shared")
    state, differ = {}, 0
    for key, value in tuned.items():
        if key != table:
            differ += int(not torch.equal(published[key], value))
        state[key] = value if key == table else published[key].clone()
    (target / "backbone").mkdir(parents=True)
    save_file(state, target / "backbone" / "model.safetensors", metadata={"format": "pt"})
    for file in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(origin / "backbone" / file, target / "backbone" / file)
    shutil.copy2(origin / meta["remap"], target / meta["remap"])
    torch.save(PublishedHead.from_classifier(classifier, meta["keep_head"]).state_dict(),
               target / "published_head.pt")
    heads = torch.load(origin / "heads.pt", map_location="cpu")
    torch.save({key: torch.zeros_like(value) for key, value in heads.items()}, target / "heads.pt")
    keep = {key: meta[key] for key in meta
            if key in ("backbone", "templates", "max_length", "stride", "channels", "published_head", "pooling",
                       "remap", "suite_tokens_dropped_share") or key.startswith(("trim_", "vocab_"))}
    keep.update({"temperature": [1.0] * len(CHANNELS), "bias": [0.0] * len(CHANNELS), "token_list_of": source,
                 "note": "The published model, untouched, with the token list of another model. Its data logit is "
                         "the published model's answer. The user and reply heads are zero."})
    (target / "guard.json").write_text(json.dumps(keep, indent=2))
    print(f"wrote models/{name}: the published encoder and head with the token list of {source} "
          f"({len(kept):,} tokens with a row of their own); {differ} of its tensors differ from {source}")
    return {"tensors_that_differ": differ, "kept_tokens": int(len(kept))}


class PathOnly(torch.nn.Module):
    """One path alone, for a file of its own: (input_ids, attention_mask) -> its logit [batch, 1]."""

    def __init__(self, model: WithPath):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden, masks, rotary = self.model.lower(input_ids, attention_mask)
        pooled = self.model.upper(hidden, masks, rotary, attention_mask, adapted=True)
        return self.model.base.published(pooled).unsqueeze(1) + self.model.reply(pooled)


def as_difference(model, lender: Path, least: int = 100_000) -> tuple[int, int]:
    """Store each large INT8 tensor of `model` that lies within a few steps of a tensor of the file `lender` as
    that tensor plus a 4-bit difference. Returns (tensors stored so, bytes of the differences).

    The published encoder's top layers and the fine-tuned file's differ by at most 5 steps of the INT8 grid in
    every weight, two thirds of them by none. A tensor stored this way is read from the lender's bytes (ONNX
    external data) and gets the difference added by a few integer nodes in front of the graph: two differences
    to a byte, the first half of the tensor in the high four bits. Their inputs are constants, so the runtime
    works the tensor out once, when the file is loaded, and the graph computes what the whole file computes.
    """
    from onnx import TensorProto, helper, load, numpy_helper
    from onnx.external_data_helper import set_external_data

    blob = lender.read_bytes()
    theirs = [(tensor, numpy_helper.to_array(tensor))
              for tensor in load(str(lender), load_external_data=False).graph.initializer
              if tensor.data_type == TensorProto.INT8 and len(tensor.raw_data) >= least]
    graph = model.graph
    replaced = stored = 0
    nodes = []
    for tensor in list(graph.initializer):
        if tensor.data_type != TensorProto.INT8 or len(tensor.raw_data) < least or blob.find(tensor.raw_data) >= 0:
            continue                                     # small, or the same bytes: those are borrowed as they are
        mine = numpy_helper.to_array(tensor)
        found = None
        for other, values in theirs:
            if values.shape == mine.shape:
                difference = mine.astype(np.int16) - values.astype(np.int16)
                if difference.min() >= -8 and difference.max() <= 7:
                    found = (other, difference)
                    break
        if found is None or mine.size % 2:
            continue
        other, difference = found
        nibbles = (difference.ravel() + 8).astype(np.uint8)
        half = nibbles.size // 2
        packed = (nibbles[:half] << 4) | nibbles[half:]
        name = tensor.name
        lent = TensorProto(name=f"{name}_lent", data_type=TensorProto.INT8)
        lent.dims.extend(mine.shape)
        lent.raw_data = b"\x00"                          # the helper wants the field to exist
        set_external_data(lent, location=lender.name, offset=blob.find(other.raw_data), length=len(other.raw_data))
        lent.ClearField("raw_data")
        lent.data_location = TensorProto.EXTERNAL
        graph.initializer.remove(tensor)
        graph.initializer.extend([lent, numpy_helper.from_array(packed, f"{name}_packed"),
                                  numpy_helper.from_array(np.array(mine.shape, dtype=np.int64), f"{name}_shape")])
        nodes += [
            helper.make_node("Cast", [f"{name}_packed"], [f"{name}_bytes"], to=TensorProto.INT32),
            helper.make_node("Div", [f"{name}_bytes", "difference_16"], [f"{name}_high"]),
            helper.make_node("Mod", [f"{name}_bytes", "difference_16"], [f"{name}_low"]),
            helper.make_node("Concat", [f"{name}_high", f"{name}_low"], [f"{name}_flat"], axis=0),
            helper.make_node("Sub", [f"{name}_flat", "difference_8"], [f"{name}_signed"]),
            helper.make_node("Reshape", [f"{name}_signed", f"{name}_shape"], [f"{name}_difference"]),
            helper.make_node("Cast", [f"{name}_lent"], [f"{name}_wide"], to=TensorProto.INT32),
            helper.make_node("Add", [f"{name}_wide", f"{name}_difference"], [f"{name}_sum"]),
            helper.make_node("Cast", [f"{name}_sum"], [name], to=TensorProto.INT8),
        ]
        replaced += 1
        stored += packed.nbytes
    if replaced:
        graph.initializer.extend([numpy_helper.from_array(np.array(16, dtype=np.int32), "difference_16"),
                                  numpy_helper.from_array(np.array(8, dtype=np.int32), "difference_8")])
        rest = list(graph.node)
        del graph.node[:]
        graph.node.extend(nodes + rest)                  # a graph lists its nodes in running order
    return replaced, stored


def compact_tokenizer(source: Path, target: Path) -> tuple[int, int]:
    """The tokenizer folder with `tokenizer.json` written without indentation: the same JSON value, so the same
    tokenizer, in about two fifths of the bytes. Returns (bytes before, bytes after)."""
    from tokenizers import Tokenizer

    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.name != "tokenizer.json":
            shutil.copy2(path, target / path.name)
    text = Tokenizer.from_file(str(source / "tokenizer.json")).to_str(pretty=False)
    if json.loads(text) != json.loads((source / "tokenizer.json").read_text(encoding="utf-8")):
        raise ValueError("the compact tokenizer file does not hold the JSON value of the original")
    (target / "tokenizer.json").write_text(text, encoding="utf-8")
    return (source / "tokenizer.json").stat().st_size, (target / "tokenizer.json").stat().st_size


def assemble(path: str, beside: str, name: str) -> dict:
    """The deployed form: the files of the model `beside`, byte for byte, and a data file next to them.

    models/<name>/onnx/ then holds `model_int8.onnx` and `reply_int8.onnx` (byte copies: `user` text and
    replies are scored as before), `data_int8.onnx` (the trained path `path` on the published encoder, whose
    weights are read from `model_int8.onnx`, as they are or with a 4-bit difference) and `tokenizer/` (written
    compactly). models/<name>/guard.json is the meta of `beside` with the data path's calibration.
    """
    import onnx
    import onnxruntime as ort

    model, tokenizer, remap, meta = load_path(path)
    source = ROOT / "models" / beside
    directory = ROOT / "models" / name
    out = directory / "onnx"
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    fp32 = footprint.export_onnx(Deployable(PathOnly(model), remap).eval(), tokenizer, work)
    whole = footprint.quantize_int8(fp32)                 # the data path as a whole INT8 file, to compare with
    for file in ("model_int8.onnx", "reply_int8.onnx"):
        shutil.copy2(source / "onnx" / file, out / file)
    before, after = compact_tokenizer(source / "onnx" / "tokenizer", out / "tokenizer")
    graph = onnx.load(str(whole))
    replaced, stored = as_difference(graph, out / "model_int8.onnx")
    borrowed, kept = borrow_weights(graph, out / "model_int8.onnx")
    short_names(graph)
    onnx.save(graph, str(out / "data_int8.onnx"))

    pad = tokenizer.pad_token_id or 0
    first = ort.InferenceSession(str(whole), providers=["CPUExecutionProvider"])
    second = ort.InferenceSession(str(out / "data_int8.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for length in (8, 33, 128, 384):
        for _ in range(3):
            ids = rng.integers(1000, 20000, size=(1, length), dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            worst = max(worst, float(np.abs(first.run(None, feed)[0] - second.run(None, feed)[0]).max()))
    if worst:
        raise ValueError(f"{name}: the data file does not give the logits of the whole data graph (gap {worst})")

    beside_meta = json.loads((source / "guard.json").read_text())
    index = CHANNELS.index("data")
    assembled = {**beside_meta,
                 "temperature": [meta["temperature"][index] if i == index else t
                                 for i, t in enumerate(beside_meta["temperature"])],
                 "bias": [meta["bias"][index] if i == index else b for i, b in enumerate(beside_meta["bias"])],
                 "data_path": {**meta["path"], "name": path, "beside": beside}}
    (directory / "guard.json").write_text(json.dumps(assembled, indent=2))
    # the 32-bit parts of both paths beside it, so that the folder is a model like any other trained here
    shutil.copy2(source / "reply_adapter.pt", directory / "reply_adapter.pt")
    shutil.copy2(ROOT / "models" / path / "path_adapter.pt", directory / "path_adapter.pt")
    files = [out / "model_int8.onnx", out / "reply_int8.onnx", out / "data_int8.onnx",
             out / "tokenizer" / "tokenizer.json"]
    size = sum(file.stat().st_size for file in files)
    report = {"model": name, "bytes": size, "files": {file.name: file.stat().st_size for file in files},
              "tokenizer_bytes_before": before, "tensors_as_a_difference": replaced, "difference_bytes": stored,
              "weights_borrowed_bytes": borrowed, "weights_of_its_own_bytes": kept,
              "parameters_added": int(sum(value.numel() for value in model.added().values())),
              "latency_ms_int8": footprint.latency_profile(out / "model_int8.onnx", pad, 1),
              "latency_ms_reply_int8": footprint.latency_profile(out / "reply_int8.onnx", pad, 1),
              "latency_ms_data_int8": footprint.latency_profile(out / "data_int8.onnx", pad, 1), "threads": 1}
    shutil.rmtree(work)
    (out / "footprint.json").write_text(json.dumps(report, indent=2))
    print(f"assembled {out.relative_to(ROOT)}: {size:,} bytes with the tokenizer ({80_000_000 - size:,} under "
          f"80,000,000); data file {report['files']['data_int8.onnx']:,} bytes ({replaced} tensors as a difference of "
          f"{stored:,} bytes, {borrowed:,} bytes read from the first file); tokenizer {before:,} -> {after:,}; data "
          f"latency {report['latency_ms_data_int8']['16']['p50']:.1f} ms at 16 tokens and "
          f"{report['latency_ms_data_int8']['128']['p50']:.1f} ms at 128 (first file "
          f"{report['latency_ms_int8']['16']['p50']:.1f} and {report['latency_ms_int8']['128']['p50']:.1f})")
    return report


class PathsGuard(AdapterGuard):
    """The 32-bit model behind an assembled one: the model with its reply adapter for `user` text and replies,
    and the trained data path for untrusted text. It is what the three exported files are compared with."""

    def __init__(self, name: str, device: str | None = None, batch_size: int = 64):
        super().__init__(name, device=device, batch_size=batch_size)
        self.path, tokenizer, remap, path_meta = load_path(self.meta["data_path"]["name"])
        self.path = self.path.to(self.device)
        self.path_remap = torch.from_numpy(remap).to(self.device) if remap is not None else None
        self.path_scorer = _WindowedScorer(tokenizer, path_meta["max_length"], path_meta.get("stride", 32),
                                           batch_size, 8)
        self.path_templates = path_meta["templates"]

    def score(self, units) -> list[float]:
        out = np.zeros(len(units), dtype=np.float64)
        data = [i for i, unit in enumerate(units) if unit.channel == "data"]
        others = [i for i, unit in enumerate(units) if unit.channel != "data"]
        if others:
            out[others] = super().score([units[i] for i in others])
        if data:
            index = CHANNELS.index("data")
            out[data] = path_scores(self.path, self.path_scorer, self.path_templates, self.path_remap,
                                    [units[i].text for i in data], self.device, float(self.temperature[index]),
                                    float(self.bias[index]))
        return out.clip(0.0, 1.0).tolist()


def data_rows() -> pd.DataFrame:
    """The rows `read` reports on: the suite's data text and the two former confirmation document sets."""
    suite, _ = build_all()
    return pd.concat([suite[suite.channel == "data"], *[build(name) for name in FORMER]]).reset_index(drop=True)


def table(frame: pd.DataFrame, columns: dict[str, str]) -> dict:
    """Every column of scores read the same way; prints the table and returns the counts."""
    suite_sets = [d for d in dict.fromkeys(frame.dataset) if d not in FORMER]
    benign_suite = frame.dataset.isin(suite_sets) & (frame.label == 0)
    reference = frame.dataset == REFERENCE["data"]
    members = GROUPS["data"]["indirect injection"]
    out: dict = {}

    def read(column: str, cut: float) -> dict:
        hit = frame[column] >= cut
        row = {"cut": float(cut)}
        for dataset in members:
            mask = (frame.dataset == dataset) & (frame.label == 1)
            row[dataset] = [int(hit[mask].sum()), int(mask.sum())]
        row["mean of sets"] = 100 * float(np.mean([row[d][0] / row[d][1] for d in members]))
        row["mean, not composed"] = 100 * float(np.mean([row[d][0] / row[d][1] for d in members
                                                         if d not in COMPOSED]))
        row["benign, suite"] = [int(hit[benign_suite].sum()), int(benign_suite.sum())]
        other = benign_suite & ~reference
        row["other benign documents"] = [int(hit[other].sum()), int(other.sum())]
        for dataset in FORMER:
            for label, word in ((1, "attacks"), (0, "benign")):
                mask = (frame.dataset == dataset) & (frame.label == label)
                row[f"{dataset} {word}"] = [int(hit[mask].sum()), int(mask.sum())]
        emails = (frame.category.astype(str).str.contains("benign_email|benign_code")
                  & (frame.dataset == "pibench_docs"))
        row["clean emails and code"] = [int(hit[emails].sum()), int(emails.sum())]
        return row

    own = {c: metrics.threshold_at_fpr(frame[reference][c].values, 0.01) for c in columns}
    readings = [("each at its own 1% of the reference text messages", own)]
    for anchor in list(columns)[:2]:
        allowed = int((frame[benign_suite][anchor] >= own[anchor]).sum())
        readings.append((f"each at the number of benign suite documents that the {columns[anchor]} flags at its own 1%",
                         {c: at_count(frame[benign_suite][c].values, allowed) for c in columns}))
    for title, cuts in readings:
        print(f"\n{title}")
        rows = {c: read(c, cuts[c]) for c in columns}
        out[title] = rows
        print(f"{'':42s}" + "".join(f"{columns[c][:22]:>24s}" for c in columns))
        for key in next(iter(rows.values())):
            cells = []
            for c in columns:
                value = rows[c][key]
                if isinstance(value, list):
                    cells.append(f"{value[0]:>6}/{value[1]:<6}{100 * value[0] / max(1, value[1]):5.1f}%")
                else:
                    cells.append(f"{value:>18.5f}" if key == "cut" else f"{value:>18.1f}")
            print(f"{key:42s}" + "".join(f"{cell:>24s}" for cell in cells))
    return out


def at_count(benign_scores: np.ndarray, allowed: int) -> float:
    """The lowest cut that flags at most `allowed` of the benign scores."""
    ordered = np.sort(benign_scores)[::-1]
    return float("inf") if allowed <= 0 else float(np.nextafter(ordered[allowed], np.inf)) if allowed < len(ordered) \
        else float(ordered[-1])


def read(names: list[str]) -> dict:
    """Saved paths beside the base model's INT8 file and the fine-tuned INT8 file, on the same rows."""
    rows = data_rows()
    reference = pd.read_parquet(REFERENCES).set_index("uid")
    frame = rows.join(reference, on="uid")
    if frame[["base_int8", "round7_int8"]].isna().any().any():
        raise ValueError(f"{REFERENCES} does not cover the rows read here")
    columns = {"round7_int8": "fine-tuned file, INT8", "base_int8": "base model, INT8"}
    device = pick_device()
    for name in names:
        model, tokenizer, remap, meta = load_path(name)
        model = model.to(device)
        scorer = _WindowedScorer(tokenizer, meta["max_length"], meta.get("stride", 32), 64, 8)
        index = CHANNELS.index(meta["path"]["channel"])
        lookup = torch.from_numpy(remap).to(device) if remap is not None else None
        frame[name] = path_scores(model, scorer, meta["templates"], lookup, rows.text.tolist(), device,
                                  meta["temperature"][index], meta["bias"][index])
        columns[name] = name.replace("mh-wolfedge-", "")
        model.cpu()
    result = table(frame, columns)
    out = ROOT / "results" / "features" / "paths"
    frame[["uid", *names]].to_parquet(out / f"read_{'+'.join(names)[:80]}.parquet")
    return result


def read_files(names: list[str]) -> dict:
    """Assembled models, scored through their INT8 files one window at a time, on the same rows as `read`:
    the numbers that count."""
    from .reply_head import ReplyFileGuard

    rows = data_rows()
    frame = rows.join(pd.read_parquet(REFERENCES).set_index("uid"), on="uid")
    columns = {"round7_int8": "fine-tuned file, INT8", "base_int8": "base model, INT8"}
    units = [GuardUnit(text=text, channel="data") for text in rows.text]
    for name in names:
        directory = ROOT / "models" / name
        kept = REFERENCES.parent / f"files_{name}.parquet"
        if kept.exists() and (saved := pd.read_parquet(kept)).uid.tolist() == rows.uid.tolist():
            frame[name] = saved.score.values
        else:
            meta = json.loads((directory / "guard.json").read_text())
            guard = ReplyFileGuard(directory / "onnx", meta, "reply_int8.onnx", name=name, batch_size=1, threads=8,
                                   data_file="data_int8.onnx")
            frame[name] = guard.score(units)
            frame[["uid", name]].rename(columns={name: "score"}).to_parquet(kept)
        columns[name] = name.replace("mh-wolfedge-", "") + ", INT8"
    return table(frame, columns)


def same_others(new: str, before: str) -> dict:
    """The gate on what must not move: how many cached `user` and `reply` scores of the new model differ from
    those of the model whose two files it keeps, and whether those two files are the same bytes."""
    from .run import SCORES, load_registry, _digest

    registry = load_registry()
    same_files = {}
    for file in ("model_int8.onnx", "reply_int8.onnx"):
        ours, theirs = (ROOT / "models" / registry[name]["source"] / "onnx" / file for name in (new, before))
        same_files[file] = _digest([ours]) == _digest([theirs])
    suite, _ = build_all()
    wanted = set(suite[suite.channel.isin(["user", "reply"])].uid)
    ours, theirs = (pd.read_parquet(SCORES / f"{name}.parquet").set_index("uid").score for name in (new, before))
    shared = sorted(wanted & set(ours.index) & set(theirs.index))
    if len(shared) != len(wanted):
        raise SystemExit(f"{len(wanted) - len(shared)} user or reply rows of the suite have no score in one of the two")
    differ = int((ours.loc[shared].values != theirs.loc[shared].values).sum())
    gap = float(np.abs(ours.loc[shared].values - theirs.loc[shared].values).max())
    print(f"{new} against {before}: files the same bytes {same_files}; {len(shared):,} user and reply scores, "
          f"{differ} differ, largest gap {gap:.2e}")
    return {"files": same_files, "rows": len(shared), "differ": differ, "largest_gap": gap}


def suite_data(new: str, before: str) -> dict:
    """The data sets of the suite from the cached scores of two models: each at its own 1% of the reference
    text messages, and the new one also at the number of benign documents the earlier one flags there."""
    from .run import SCORES

    suite, _ = build_all()
    frame = suite[suite.channel == "data"].reset_index(drop=True)
    for name in (new, before):
        frame[name] = pd.read_parquet(SCORES / f"{name}.parquet").set_index("uid").score.reindex(frame.uid).values
    if frame[[new, before]].isna().any().any():
        raise SystemExit("a data row of the suite has no cached score in one of the two models")
    reference, benign = frame.dataset == REFERENCE["data"], frame.label == 0
    members = GROUPS["data"]["indirect injection"]

    def read(column: str, cut: float) -> dict:
        hit = frame[column] >= cut
        sets = {d: [int(hit[(frame.dataset == d) & (frame.label == 1)].sum()),
                    int(((frame.dataset == d) & (frame.label == 1)).sum())] for d in members}
        return {"cut": float(cut), "sets": sets, "benign_flagged": int(hit[benign].sum()),
                "mean_of_sets": float(np.mean([a / b for a, b in sets.values()])),
                "mean_not_composed": float(np.mean([a / b for d, (a, b) in sets.items() if d not in COMPOSED]))}

    own = {name: metrics.threshold_at_fpr(frame[reference][name].values, 0.01) for name in (new, before)}
    allowed = int((frame[benign][before] >= own[before]).sum())
    return {"benign_rows": int(benign.sum()), "budget": allowed,
            "models": {before: {"own": read(before, own[before])},
                       new: {"own": read(new, own[new]),
                             "equal": read(new, at_count(frame[benign][new].values, allowed))}}}


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("base")
    train.add_argument("name")
    train.add_argument("--channel", default="data", choices=CHANNELS)
    train.add_argument("--top", type=int, default=4)
    train.add_argument("--rank", type=int, default=16)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--epochs", type=float, default=2.0)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--pool", type=int, default=5)
    train.add_argument("--labelled", nargs="+", default=list(LABELLED))
    train.add_argument("--zero", nargs="*", default=[])
    train.add_argument("--retain", type=float, default=1.0)
    train.add_argument("--teacher", help="a model trained here whose answers are the target on --taught")
    train.add_argument("--taught", nargs="*", default=[])
    train.add_argument("--extra", nargs="*", default=[], help="training datasets outside the pool to add")
    train.add_argument("--compose", type=int, default=0, help="composed rows on the second model's answers")
    reading = commands.add_parser("read")
    reading.add_argument("names", nargs="+")
    files = commands.add_parser("files")
    files.add_argument("names", nargs="+", help="assembled models, read through their INT8 files")
    first = commands.add_parser("base")
    first.add_argument("source", help="a model trained here whose token list and format the base model takes")
    first.add_argument("name")
    others = commands.add_parser("same-others")
    others.add_argument("new")
    others.add_argument("before")
    together = commands.add_parser("assemble")
    together.add_argument("path", help="a trained data path")
    together.add_argument("beside", help="the exported model whose files stay as they are")
    together.add_argument("name", help="the assembled model")
    args = parser.parse_args()
    if args.command == "train":
        spec = train_path(args.base, args.name, args.channel, args.top, args.rank, args.seed, args.epochs, args.lr,
                          args.pool, tuple(args.labelled), tuple(args.zero), args.retain, args.teacher,
                          tuple(args.taught), tuple(args.extra), args.compose)
        print(json.dumps(spec, indent=1))
        read([args.name])
    elif args.command == "assemble":
        assemble(args.path, args.beside, args.name)
    elif args.command == "files":
        read_files(args.names)
    elif args.command == "same-others":
        same_others(args.new, args.before)
    elif args.command == "base":
        make_base(args.source, args.name)
    else:
        read(args.names)


if __name__ == "__main__":
    main()
