"""Cut a fine-tuned multilingual model's vocabulary down to the tokens six languages use.

    python -m guardbench.trim <model name> [--min-count 2] [--max-tokens N] [--wiki-articles 3000]

Writes models/<name>-trim/. The tokenizer stays as it is; a lookup table (`remap.npy`) maps
every original token id to its row in the smaller embedding matrix, and ids that were
dropped go to the unknown token. So kept tokens behave exactly as before, and the only
change is for text that uses a dropped token.

`--max-tokens N` keeps the N most frequent tokens only: the embedding matrix is half of the INT8
file, so this is the handle on the deployed size (384 bytes per token for wolf-edge).

Tokens are counted on the pool the model was trained on plus Wikipedia text in the six
languages. The evaluation suite is used only afterwards, to report how often it hits a
dropped token. Models trimmed before 2026-12-23 were counted on the latest pool of that day
(a superset of their own, so they kept more tokens, never fewer); their guard.json has no
"trim_pool" key.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import torch
from datasets import load_dataset

from guardbench.guards_hf import MultiHeadModel

from .datasets import LANGS, ROOT, build_all


def wikipedia_text(lang: str, articles: int, max_chars: int = 3000) -> list[str]:
    stream = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    texts = []
    for i, row in enumerate(stream):
        if i >= articles:
            break
        texts.append(row["text"][:max_chars])
    return texts


def count_tokens(tokenizer, texts: list[str]) -> Counter:
    counts: Counter = Counter()
    for start in range(0, len(texts), 2000):
        for ids in tokenizer(texts[start:start + 2000], add_special_tokens=False, truncation=True,
                             max_length=1024)["input_ids"]:
            counts.update(ids)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--min-count", type=int, default=2, help="keep tokens seen at least this often")
    parser.add_argument("--max-tokens", type=int, help="keep at most this many tokens, the most frequent first")
    parser.add_argument("--wiki-articles", type=int, default=3000, help="Wikipedia articles per language")
    parser.add_argument("--pool", type=int, help="pool version to count tokens on; default: the pool the model "
                                                 "was trained on (guard.json)")
    args = parser.parse_args()

    source, target = ROOT / "models" / args.name, ROOT / "models" / f"{args.name}-trim"
    model, tokenizer, meta = MultiHeadModel.load(source)
    pool_version = args.pool or meta.get("pool")
    if pool_version is None:
        raise SystemExit(f"{args.name}: guard.json does not say which pool it was trained on; pass --pool")
    suite, pool = build_all(pool=pool_version)

    counts = count_tokens(tokenizer, pool.text.tolist())
    for lang in LANGS:
        counts.update(count_tokens(tokenizer, wikipedia_text(lang, args.wiki_articles)))
    frequent = [token for token, n in counts.most_common() if n >= args.min_count]
    # template words and bare characters must survive whatever the corpus looked like
    always = set(tokenizer.all_special_ids)
    for text in list(meta.get("templates", {}).values()) + [chr(c) for c in range(32, 127)]:
        always.update(tokenizer(text, add_special_tokens=False)["input_ids"])
    if args.max_tokens:
        frequent = [token for token in frequent if token not in always][:max(args.max_tokens - len(always), 0)]
    keep = sorted(set(frequent) | always)

    embedding = model.backbone.get_input_embeddings()
    original_size, width = embedding.weight.shape
    unknown = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else tokenizer.pad_token_id
    remap = np.full(original_size, keep.index(unknown), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    padding = getattr(embedding, "padding_idx", None)
    smaller = torch.nn.Embedding(len(keep), width, padding_idx=None if padding is None else int(remap[padding]))
    with torch.no_grad():
        smaller.weight.copy_(embedding.weight[torch.tensor(keep)])
    model.backbone.set_input_embeddings(smaller)
    model.backbone.config.vocab_size = len(keep)
    if getattr(model.backbone.config, "pad_token_id", None) is not None:
        model.backbone.config.pad_token_id = int(remap[model.backbone.config.pad_token_id])

    hit_unknown = {}
    for lang in LANGS:
        rows = suite[(suite.lang == lang) & (suite.label == 0)].text.tolist()[:3000]
        seen = count_tokens(tokenizer, rows)
        total = sum(seen.values())
        dropped = sum(n for token, n in seen.items() if remap[token] == remap[unknown] and token != unknown)
        hit_unknown[lang] = round(dropped / max(total, 1), 5)
    meta = {**meta, "trimmed_from": args.name, "vocab_original": int(original_size), "vocab_kept": len(keep),
            "trim_min_count": args.min_count, "trim_max_tokens": args.max_tokens, "trim_pool": pool_version,
            "trim_tokens_seen_often_enough": len(frequent) if not args.max_tokens else None,
            "suite_tokens_dropped_share": hit_unknown,
            "remap": "remap.npy"}
    model.save(target, tokenizer, meta)
    np.save(target / "remap.npy", remap)
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({"model": target.name, "vocab": f"{original_size} -> {len(keep)}",
                      "parameters_m": round(parameters / 1e6, 2), "suite_tokens_dropped_share": hit_unknown}, indent=1))


if __name__ == "__main__":
    main()
