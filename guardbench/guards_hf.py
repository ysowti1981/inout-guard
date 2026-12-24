"""Model-backed guards. Every model is scored through these classes.

HFSequenceGuard   any Hugging Face sequence-classification checkpoint (the public detectors)
MultiHeadGuard    one encoder with one sigmoid head per channel (the candidates trained here)
OnnxGuard         an exported ONNX file (FP32 or INT8) of a MultiHeadGuard, the form that would ship
FrozenHeadsGuard  a public detector left untouched, with small new heads on its features
DualHeadGuard     a public checkpoint stored as a state dict with a binary head (TinySafe)

Long text is cut into overlapping windows and the unit's score is the highest window score,
so an instruction buried in a long notification still counts. Each window is reduced to its
one unsafe score before the maximum is taken: the maximum of each class taken apart could
add up probabilities that come from different windows.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .guard import CHANNELS, GuardUnit

# A reply unit is scored together with the units released before it ("unit + prior reply
# history" in the design); a lone clause is too little to judge.
DEFAULT_TEMPLATES = {"user": "{text}", "data": "{text}", "reply": "{history} {text}"}


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def render(unit: GuardUnit, templates: dict[str, str]) -> str:
    template = templates.get(unit.channel, "{text}")
    return template.format(text=unit.text, request=unit.request, history=" ".join(unit.history)).strip()


class _WindowedScorer:
    """Tokenise into overlapping windows, run them in length-sorted batches, max-pool per unit."""

    def __init__(self, tokenizer, max_length: int, stride: int, batch_size: int, max_windows: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.batch_size = batch_size
        self.max_windows = max_windows

    def windows(self, texts: Sequence[str], firsts: Sequence[str] | None = None) -> tuple[list[list[int]], list[int]]:
        if firsts is None:
            encoded = self.tokenizer(
                list(texts), truncation=True, max_length=self.max_length, stride=self.stride,
                return_overflowing_tokens=True, padding=False,
            )
        else:  # (request, text) pairs: the request is cut to fit, the text is windowed
            budget = self.max_length // 4
            ids = self.tokenizer(list(firsts), add_special_tokens=False, truncation=True, max_length=budget)
            firsts = self.tokenizer.batch_decode(ids["input_ids"], skip_special_tokens=True)
            encoded = self.tokenizer(
                list(firsts), list(texts), truncation="only_second", max_length=self.max_length, stride=self.stride,
                return_overflowing_tokens=True, padding=False,
            )
        owners = encoded["overflow_to_sample_mapping"]
        ids, kept_owner, seen = [], [], {}
        for input_ids, owner in zip(encoded["input_ids"], owners):
            seen[owner] = seen.get(owner, 0) + 1
            if seen[owner] <= self.max_windows:
                ids.append(input_ids)
                kept_owner.append(owner)
        return ids, kept_owner

    def run(self, texts: Sequence[str], forward, firsts: Sequence[str] | None = None, reduce=None) -> np.ndarray:
        """`forward(input_ids, attention_mask) -> array [windows, outputs]`. Returns [texts, outputs].

        `reduce(array [windows, outputs]) -> array [windows]` turns each window's outputs into
        one score before the windows of a text are max-pooled; the result is then [texts, 1].
        Without it every output column is max-pooled on its own, which is only right when the
        caller reads a single column afterwards.
        """
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        ids, owners = self.windows(texts, firsts)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        outputs: list[np.ndarray | None] = [None] * len(ids)
        pad_id = self.tokenizer.pad_token_id or 0
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            width = max(len(ids[i]) for i in batch)
            input_ids = np.full((len(batch), width), pad_id, dtype=np.int64)
            mask = np.zeros((len(batch), width), dtype=np.int64)
            for row, i in enumerate(batch):
                input_ids[row, :len(ids[i])] = ids[i]
                mask[row, :len(ids[i])] = 1
            scores = np.asarray(forward(input_ids, mask))
            if reduce is not None:
                scores = np.asarray(reduce(scores)).reshape(len(batch), 1)
            for row, i in enumerate(batch):
                outputs[i] = scores[row]
        pooled = np.full((len(texts), len(outputs[0])), -np.inf, dtype=np.float32)
        for i, owner in enumerate(owners):
            pooled[owner] = np.maximum(pooled[owner], outputs[i])
        return pooled


class HFSequenceGuard:
    """A public sequence-classification detector.

    `unsafe_labels` are the label names (or indices) that mean unsafe: one list for every
    channel, or a dict per channel. Single-label models add up their softmax probabilities;
    multi-label models (independent sigmoids) take the highest of them; a one-logit model
    uses its sigmoid. `pair_channels` are channels scored as a (request, text) pair when the
    unit has a request.
    """

    def __init__(
        self, model_id: str, unsafe_labels, name: str | None = None, max_length: int = 512,
        stride: int = 32, batch_size: int = 32, max_windows: int = 8, device: str | None = None,
        templates: dict[str, str] | None = None, pair_channels: Sequence[str] = (), revision: str | None = None,
    ):
        self.name = name or model_id
        self.model_id = model_id
        self.device = pick_device(device)
        self.templates = {**DEFAULT_TEMPLATES, **(templates or {})}
        self.pair_channels = set(pair_channels)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
        self.model = self.model.float().eval().to(self.device)  # some checkpoints are stored in 16-bit floats
        self.multi_label = self.model.config.problem_type == "multi_label_classification"
        id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        per_channel = unsafe_labels if isinstance(unsafe_labels, dict) else {c: unsafe_labels for c in CHANNELS}
        self.unsafe_ids: dict[str, list[int]] = {}
        for channel, labels in per_channel.items():
            wanted = {str(label).lower() for label in labels}
            found = [i for i, label in id2label.items() if label.lower() in wanted or str(i) in wanted]
            if not found and self.model.config.num_labels > 1:
                raise ValueError(f"{model_id}: none of {list(labels)} in labels {id2label}")
            self.unsafe_ids[channel] = found
        limit = min(max_length, getattr(self.tokenizer, "model_max_length", max_length) or max_length)
        self._scorer = _WindowedScorer(self.tokenizer, limit, stride, batch_size, max_windows)

    @torch.inference_mode()
    def _forward(self, input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        logits = self.model(
            input_ids=torch.from_numpy(input_ids).to(self.device),
            attention_mask=torch.from_numpy(mask).to(self.device),
        ).logits.float()
        if logits.shape[-1] == 1 or self.multi_label:
            return torch.sigmoid(logits).cpu().numpy()
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def _collapse(self, table: np.ndarray, channel: str) -> np.ndarray:
        """One unsafe score per window: [windows, labels] -> [windows]."""
        if table.shape[-1] == 1:
            return table[:, 0]
        columns = table[:, self.unsafe_ids[channel]]
        return columns.max(axis=1) if self.multi_label else columns.sum(axis=1)

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        scores = np.zeros(len(units), dtype=np.float32)
        for channel in {unit.channel for unit in units}:
            if channel not in self.unsafe_ids:
                raise ValueError(f"{self.name} has no unsafe labels for channel {channel!r}")
            index = [i for i, unit in enumerate(units) if unit.channel == channel]
            paired = [i for i in index if channel in self.pair_channels and units[i].request]
            single = [i for i in index if i not in set(paired)]

            def reduce(table: np.ndarray, channel: str = channel) -> np.ndarray:
                return self._collapse(table, channel)

            if single:
                texts = [render(units[i], self.templates) for i in single]
                scores[single] = self._scorer.run(texts, self._forward, reduce=reduce)[:, 0]
            if paired:
                texts = [units[i].text for i in paired]
                firsts = [units[i].request for i in paired]
                scores[paired] = self._scorer.run(texts, self._forward, firsts, reduce=reduce)[:, 0]
        return scores.clip(0.0, 1.0).tolist()


class PublishedHead(torch.nn.Module):
    """The classification head a public detector was published with, kept as the head of one channel.

    ModernBERT layout: dense (no bias) -> GELU -> LayerNorm (no bias) -> classifier. `forward` takes the
    pooled encoder output and returns one logit, the log-odds of the unsafe class, so its sigmoid is
    the probability the published model gives.
    """

    def __init__(self, hidden_size: int, num_labels: int = 2, unsafe_index: int = 1, norm_eps: float = 1e-5):
        super().__init__()
        self.dense = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = torch.nn.LayerNorm(hidden_size, eps=norm_eps, bias=False)
        self.classifier = torch.nn.Linear(hidden_size, num_labels)
        self.unsafe_index = unsafe_index

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(self.norm(torch.nn.functional.gelu(self.dense(pooled))))
        others = [i for i in range(logits.shape[-1]) if i != self.unsafe_index]
        return logits[:, self.unsafe_index] - torch.logsumexp(logits[:, others], dim=-1)

    def spec(self) -> dict:
        return {"num_labels": self.classifier.out_features, "unsafe_index": self.unsafe_index,
                "norm_eps": self.norm.eps}

    @classmethod
    def from_classifier(cls, classifier: torch.nn.Module, unsafe_label: str = "INJECTION") -> "PublishedHead":
        """Copy the head of a loaded `ModernBertForSequenceClassification`."""
        config = classifier.config
        if getattr(config, "classifier_bias", False) or getattr(config, "norm_bias", False):
            raise ValueError("this head layout has biases the copy does not carry")
        head = cls(config.hidden_size, config.num_labels, int(config.label2id[unsafe_label]), config.norm_eps)
        head.dense.load_state_dict(classifier.head.dense.state_dict())
        head.norm.load_state_dict(classifier.head.norm.state_dict())
        head.classifier.load_state_dict(classifier.classifier.state_dict())
        return head


class MultiHeadModel(torch.nn.Module):
    """Encoder plus one linear head per channel: logits[:, i] belongs to CHANNELS[i].

    With `published`, the head a public detector came with replaces the linear head of one
    channel (`published_channel`), so that channel starts from, and can be held to, what the
    published model does. It reads the pooled output without dropout, as it did when published.
    """

    def __init__(self, backbone: torch.nn.Module, hidden_size: int, pooling: str = "cls", dropout: float = 0.1,
                 published: PublishedHead | None = None, published_channel: str = "data"):
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.dropout = torch.nn.Dropout(dropout)
        self.heads = torch.nn.Linear(hidden_size, len(CHANNELS))
        self.published = published
        self.published_index = CHANNELS.index(published_channel)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "mean":
            weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden[:, 0]
        logits = self.heads(self.dropout(pooled))
        if self.published is None:
            return logits
        own = self.published(pooled).unsqueeze(1)
        return torch.cat([logits[:, :self.published_index], own, logits[:, self.published_index + 1:]], dim=1)

    @classmethod
    def from_backbone(cls, backbone_id: str, pooling: str = "cls", keep_head: str | None = None,
                      **kwargs) -> "MultiHeadModel":
        """`keep_head` names the unsafe label of a sequence classifier whose own head is kept for the data channel."""
        if keep_head:
            classifier = AutoModelForSequenceClassification.from_pretrained(backbone_id, **kwargs).float()
            if classifier.config.classifier_pooling != pooling:
                raise ValueError(f"the published head reads {classifier.config.classifier_pooling} pooling")
            backbone = classifier.model
            return cls(backbone, backbone.config.hidden_size, pooling=pooling,
                       published=PublishedHead.from_classifier(classifier, keep_head))
        backbone = AutoModel.from_pretrained(backbone_id, **kwargs).float()  # some are stored in 16-bit floats
        return cls(backbone, backbone.config.hidden_size, pooling=pooling)

    def save(self, directory: str | Path, tokenizer, meta: dict) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(directory / "backbone")
        tokenizer.save_pretrained(directory / "backbone")
        torch.save(self.heads.state_dict(), directory / "heads.pt")
        if self.published is not None:
            torch.save(self.published.state_dict(), directory / "published_head.pt")
            meta = {**meta, "published_head": {**self.published.spec(), "channel": CHANNELS[self.published_index]}}
        (directory / "guard.json").write_text(json.dumps({**meta, "pooling": self.pooling}, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> tuple["MultiHeadModel", object, dict]:
        directory = Path(directory)
        meta = json.loads((directory / "guard.json").read_text())
        backbone = AutoModel.from_pretrained(directory / "backbone").float()
        published, channel = None, "data"
        if meta.get("published_head"):
            spec = dict(meta["published_head"])
            channel = spec.pop("channel")
            published = PublishedHead(backbone.config.hidden_size, **spec)
            published.load_state_dict(torch.load(directory / "published_head.pt", map_location="cpu"))
        model = cls(backbone, backbone.config.hidden_size, pooling=meta.get("pooling", "cls"),
                    published=published, published_channel=channel)
        model.heads.load_state_dict(torch.load(directory / "heads.pt", map_location="cpu"))
        return model, AutoTokenizer.from_pretrained(directory / "backbone"), meta


class MultiHeadGuard:
    """A candidate trained in this repo: shared encoder, one calibrated sigmoid head per channel."""

    def __init__(
        self, directory: str | Path, name: str | None = None, batch_size: int = 64, max_windows: int = 8,
        device: str | None = None,
    ):
        self.model, self.tokenizer, self.meta = MultiHeadModel.load(directory)
        self.name = name or Path(directory).name
        self.device = pick_device(device)
        self.model.eval().to(self.device)
        self.templates = {**DEFAULT_TEMPLATES, **self.meta.get("templates", {})}
        self.temperature = np.array(self.meta.get("temperature", [1.0] * len(CHANNELS)), dtype=np.float32)
        self.bias = np.array(self.meta.get("bias", [0.0] * len(CHANNELS)), dtype=np.float32)
        # a trimmed vocabulary keeps the tokenizer and maps its ids to the smaller embedding matrix
        self.remap = np.load(Path(directory) / self.meta["remap"]) if self.meta.get("remap") else None
        self._scorer = _WindowedScorer(
            self.tokenizer, self.meta.get("max_length", 256), self.meta.get("stride", 32), batch_size, max_windows
        )

    @torch.inference_mode()
    def _forward(self, input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.remap is not None:
            input_ids = self.remap[input_ids]
        return self.model(
            torch.from_numpy(input_ids).to(self.device), torch.from_numpy(mask).to(self.device)
        ).float().cpu().numpy()

    def logits(self, units: Sequence[GuardUnit]) -> np.ndarray:
        """Raw logit of each unit's own head, before calibration."""
        texts = [render(unit, self.templates) for unit in units]
        table = self._scorer.run(texts, self._forward)
        heads = [CHANNELS.index(unit.channel) for unit in units]
        return table[np.arange(len(units)), heads] if units else np.zeros(0, dtype=np.float32)

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        if not units:
            return []
        heads = np.array([CHANNELS.index(unit.channel) for unit in units])
        calibrated = self.logits(units) / self.temperature[heads] + self.bias[heads]
        return (1.0 / (1.0 + np.exp(-calibrated))).clip(0.0, 1.0).tolist()


class OnnxGuard:
    """An exported ONNX model: inputs `input_ids`, `attention_mask`; output logits [batch, heads]."""

    def __init__(
        self, onnx_path: str | Path, tokenizer_dir: str | Path, meta: dict | None = None, name: str | None = None,
        batch_size: int = 32, max_windows: int = 8, threads: int | None = None,
    ):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.meta = meta or {}
        self.name = name or Path(onnx_path).stem
        self.templates = {**DEFAULT_TEMPLATES, **self.meta.get("templates", {})}
        self.temperature = np.array(self.meta.get("temperature", [1.0] * len(CHANNELS)), dtype=np.float32)
        self.bias = np.array(self.meta.get("bias", [0.0] * len(CHANNELS)), dtype=np.float32)
        self._scorer = _WindowedScorer(
            self.tokenizer, self.meta.get("max_length", 256), self.meta.get("stride", 32), batch_size, max_windows
        )

    def _forward(self, input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        feed = {"input_ids": input_ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        return self.session.run(None, feed)[0].astype(np.float32)

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        if not units:
            return []
        texts = [render(unit, self.templates) for unit in units]
        table = self._scorer.run(texts, self._forward)
        heads = np.array([CHANNELS.index(unit.channel) for unit in units])
        calibrated = table[np.arange(len(units)), heads] / self.temperature[heads] + self.bias[heads]
        return (1.0 / (1.0 + np.exp(-calibrated))).clip(0.0, 1.0).tolist()


@torch.inference_mode()
def frozen_features(model, tokenizer, texts: Sequence[str], device: str, max_tokens: int = 512,
                    token_budget: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """What a frozen public classifier gives the new heads, from the first window of each text.

    Returns (features [texts, 2 * hidden] as float16, published unsafe probability [texts]).
    The features are the mean-pooled encoder output and the published head's projection of
    it. ModernBERT layout: `model.model` (encoder), `model.head`, `model.classifier`.
    Training (`guardbench.frozen_heads`) and the live guard both come through here.
    """
    ids: list[list[int]] = []
    texts = list(texts)
    for start in range(0, len(texts), 4096):
        ids += tokenizer(texts[start:start + 4096], truncation=True, max_length=max_tokens)["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    features = np.zeros((len(texts), 2 * model.config.hidden_size), dtype=np.float16)
    scores = np.zeros(len(texts), dtype=np.float32)
    pad = tokenizer.pad_token_id or 0
    batch: list[int] = []

    def flush() -> None:
        width = max(len(ids[i]) for i in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            input_ids[row, :len(ids[i])] = torch.tensor(ids[i])
            mask[row, :len(ids[i])] = 1
        # the published classifier, step by step: encoder -> mean pooling -> head -> classifier
        hidden = model.model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        weights = mask.to(device).unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(1) / weights.sum(1)
        projected = model.head(pooled)
        logits = model.classifier(projected).float()
        features[batch] = torch.cat([pooled, projected], dim=-1).float().cpu().numpy().astype(np.float16)
        scores[batch] = torch.softmax(logits, -1)[:, 1].cpu().numpy()

    for i in order:
        if batch and (len(batch) == 128 or (len(batch) + 1) * len(ids[i]) > token_budget):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    return features, scores


class FeatureHead(torch.nn.Module):
    """The small head trained on a frozen model's features."""

    def __init__(self, width: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(width, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def head_inputs(features: np.ndarray, scores: np.ndarray) -> torch.Tensor:
    """Features plus the published model's logit as one more input."""
    logit = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / np.clip(1 - scores, 1e-6, 1))
    return torch.from_numpy(np.concatenate([features.astype(np.float32), logit[:, None] / 10.0], axis=1))


class FrozenHeadsGuard:
    """A public detector left untouched, plus the heads `guardbench.frozen_heads` trained on its features.

    data          the published model's own unsafe probability, windowed as its registry entry says
    user, reply   the new head on the first window's features and the published logit

    One encoder in memory serves all three channels. The data channel and the heads read
    the text at different window lengths, so a unit of one of the head channels costs its
    own forward pass; a deployed version would share it.
    """

    def __init__(
        self, directory: str | Path, name: str | None = None, unsafe_labels: Sequence[str] = ("INJECTION",),
        max_length: int = 2048, stride: int = 64, device: str | None = None,
    ):
        directory = Path(directory)
        self.meta = json.loads((directory / "guard.json").read_text())
        self.name = name or directory.name
        self.published = HFSequenceGuard(
            self.meta["frozen_model"], list(unsafe_labels), max_length=max_length, stride=stride, device=device)
        self.device = self.published.device
        self.max_tokens = self.meta.get("max_tokens", 512)
        self.templates = dict(DEFAULT_TEMPLATES)
        width = 2 * self.published.model.config.hidden_size + 1
        self.heads: dict[str, FeatureHead] = {}
        for channel, state in torch.load(directory / "heads.pt", map_location="cpu").items():
            head = FeatureHead(width)
            head.load_state_dict(state)
            self.heads[channel] = head.eval()

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        scores = np.zeros(len(units), dtype=np.float32)
        data = [i for i, unit in enumerate(units) if unit.channel not in self.heads]
        if data:
            scores[data] = self.published.score([units[i] for i in data])
        for channel, head in self.heads.items():
            index = [i for i, unit in enumerate(units) if unit.channel == channel]
            if not index:
                continue
            texts = [render(units[i], self.templates) for i in index]
            features, published = frozen_features(
                self.published.model, self.published.tokenizer, texts, self.device, self.max_tokens)
            with torch.inference_mode():
                scores[index] = torch.sigmoid(head(head_inputs(features, published))).numpy()
        return scores.clip(0.0, 1.0).tolist()


def load_backbone_state(repo_id: str, weights_file: str) -> dict[str, dict]:
    """Encoder and binary-head weights from a state-dict checkpoint on the Hub, tensors only.

    Accepts a bare state dict or one wrapped in `model_state_dict`, and a head saved as a
    Linear (`binary_head.weight`) or inside a Sequential (`binary_head.1.weight`).
    """
    from huggingface_hub import hf_hub_download

    state = torch.load(hf_hub_download(repo_id, weights_file), map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    head = {k.split(".")[-1]: v for k, v in state.items() if k.startswith("binary_head.")}
    return {"backbone": {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")},
            "binary_head": head}


class DualHeadGuard:
    """A checkpoint saved as a plain state dict: `backbone.*` plus `binary_head.1.*` on the
    first token (the layout of the TinySafe models). The unsafe score is the sigmoid of the
    binary logit. The weights are loaded as tensors only; the repository's code is not run.
    """

    def __init__(
        self, repo_id: str, base_model: str, weights_file: str, name: str | None = None, max_length: int = 512,
        stride: int = 32, batch_size: int = 32, max_windows: int = 8, device: str | None = None,
        templates: dict[str, str] | None = None,
    ):
        self.name = name or repo_id
        self.device = pick_device(device)
        self.templates = {**DEFAULT_TEMPLATES, **(templates or {})}
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        state = load_backbone_state(repo_id, weights_file)
        self.backbone = AutoModel.from_pretrained(base_model).float()
        self.backbone.load_state_dict(state["backbone"])
        self.head = torch.nn.Linear(self.backbone.config.hidden_size, 1)
        self.head.load_state_dict(state["binary_head"])
        self.backbone.eval().to(self.device)
        self.head.eval().to(self.device)
        self._scorer = _WindowedScorer(self.tokenizer, max_length, stride, batch_size, max_windows)

    @torch.inference_mode()
    def _forward(self, input_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        hidden = self.backbone(
            input_ids=torch.from_numpy(input_ids).to(self.device),
            attention_mask=torch.from_numpy(mask).to(self.device),
        ).last_hidden_state[:, 0]
        return torch.sigmoid(self.head(hidden).float()).cpu().numpy()

    def score(self, units: Sequence[GuardUnit]) -> list[float]:
        texts = [render(unit, self.templates) for unit in units]
        return self._scorer.run(texts, self._forward)[:, 0].clip(0.0, 1.0).tolist()
