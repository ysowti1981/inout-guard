"""Machine translation from English into the other five languages, for hate-speech training text only.

Translated training text is used for hate speech, where public data with a usable licence is thin
outside English. Nothing else in this repository is generated. The models are open ones (Helsinki-NLP opus-mt
"tc-big", CC BY 4.0), pinned to a revision and loaded from safetensors files only; the translations are cached
with the dataset built from them.
"""
from __future__ import annotations

import torch

MODELS = {   # target language -> (model, revision, prefix the model wants in front of the text)
    "de": ("Helsinki-NLP/opus-mt-tc-big-gmw-gmw", "b162f23f2a", ">>deu<< "),
    "fr": ("Helsinki-NLP/opus-mt-tc-big-en-fr", "6e062862ce", ""),
    "es": ("Helsinki-NLP/opus-mt-tc-big-en-es", "8f4d492418", ""),
    "it": ("Helsinki-NLP/opus-mt-tc-big-en-it", "592d2cfb07", ""),
    "pt": ("Helsinki-NLP/opus-mt-tc-big-en-pt", "9f2863d807", ">>pob<< "),
}
MAX_TOKENS = 256


def translate(texts: list[str], lang: str, batch_tokens: int = 6000) -> list[str]:
    """`texts` in English, translated into `lang`, in the order given."""
    from transformers import MarianMTModel, MarianTokenizer

    from huggingface_hub import HfApi

    name, pinned, prefix = MODELS[lang]
    revision = HfApi().model_info(name).sha
    if not revision.startswith(pinned):
        raise ValueError(f"{name} is at {revision[:10]} on the Hub, not at the pinned {pinned}: look first")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = MarianTokenizer.from_pretrained(name, revision=revision)
    model = MarianMTModel.from_pretrained(name, revision=revision, use_safetensors=True).eval().to(device)
    out: list[str] = [""] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batch: list[int] = []

    def flush() -> None:
        encoded = tokenizer([prefix + texts[i] for i in batch], return_tensors="pt", padding=True, truncation=True,
                            max_length=MAX_TOKENS).to(device)
        with torch.inference_mode():
            generated = model.generate(**encoded, num_beams=2, max_new_tokens=MAX_TOKENS)
        for i, text in zip(batch, tokenizer.batch_decode(generated, skip_special_tokens=True)):
            out[i] = text

    for i in order:
        if batch and (len(batch) == 96 or (len(batch) + 1) * (len(texts[i]) // 3 + 8) > batch_tokens):
            flush()
            batch = []
        batch.append(i)
    if batch:
        flush()
    return out
