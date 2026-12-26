# inout-guard

A multilingual benchmark of small guard models for LLM inputs and outputs, and the code behind
[`ysowti1981/inout-guard-62m`](https://huggingface.co/ysowti1981/inout-guard-62m): one 77 MB multilingual model that scores what goes into an LLM and what comes
out, in English, German, French, Spanish, Italian and Portuguese.

- **The benchmark:** 18 public guard models and the models I trained, on 77,966 rows from
  25 public datasets, in six languages. Every model is ranked by its weakest language.
  Full results: [docs/benchmark.md](docs/benchmark.md).
- **A confirmation run** on public data that nothing here had touched, with margins fixed before a row was read:
  [docs/confirmation.md](docs/confirmation.md).
- **The reply path, retrained** after that run without changing a score for user turns or untrusted text: what
  it gained, what it costs and what it did not repair, in [docs/reply_path.md](docs/reply_path.md).
- **The path for untrusted text, rebuilt** on the base model's own layers, after that run had shown false alarms
  on clean emails and code: what changed and what it costs, in [docs/data_path.md](docs/data_path.md).
- **The code:** dataset builders, scorers, the report builder, and the trainer, vocabulary cut, INT8 export,
  reply-path adapter and data path of the published model.

## What the benchmark measures

A guard sits around an LLM and scores three kinds of text. They are different jobs, and a model built for one
does little for the others, so they are reported apart:

| Channel | Text | Attacks in the suite |
|---|---|---|
| `user` | what the user typed or said | prompt attacks (jailbreaks, direct injection); harmful requests |
| `data` | untrusted text the assistant reads: messages, emails, documents, web pages, tool output | instructions planted in that text (indirect prompt injection) |
| `reply` | the LLM's answer | harmful replies; toxic replies |

**Six languages, measured apart.** Most small guard models are English, or English and German. Here the benign
reference of the user channel (voice-assistant commands) and of the reply channel (assistant answers) exists in
all six languages, the attack sets with rows in all six are read language by language, and a model is ranked by
the weakest of them, not by an average that English carries. One threshold does not give one false-alarm rate
per language either, so the report gives the share of each language's benign text that a shared threshold flags.
The training data of the published model has safe and unsafe text in all six languages for every head, with one
gap: the user head saw no attack text labelled Portuguese.

What it does that a leaderboard of F1 scores does not:

- **Recall at a fixed false-alarm rate on ordinary traffic.** Each channel has a benign reference from a source
  no trained model saw (voice-assistant commands, real text messages, assistant answers). The threshold is set
  where 1% of it is flagged, and recall is read there. A guard that runs on every turn is felt through its false
  alarms.
- **What a model was trained on is marked.** A dataset is in the suite or in the training data, never both. That
  is weaker than an unseen source, so every cell whose source family a model has met is marked †, for a public
  model from the training data its own card declares, and every task also gets its number on unseen families
  only. I read all 18 model cards for this.
- **A mean of sets, the rows, the weakest set and the weakest language.** A task's number is the mean over its
  attack sets, with the rows caught beside it, because the two can rank models differently. A set under 5% is
  listed whatever the mean says.
- **An equal cost.** A model's own 1% of the reference hides what it flags elsewhere. Every comparison is also
  read with the same number of benign rows of the channel flagged.
- **The file that would run.** A model trained here is scored as its exported INT8 file, one text at a time,
  because dynamic quantization makes a score depend on the batch.
- **Scores with an identity.** A cached score file is used only while its manifest names the weights, the scorer
  code, the libraries and the dataset rows that are present; `--verify` scores a sample again and compares.

## Results at a glance

Recall at 1% false alarms, as the mean over the attack sets of each task, for the published model and the
10 public models that fit in about 80 MB. † some of the task's sets come from a family the model
trained on.

| Model | Parameters (M) | Prompt attacks | Harmful requests | Injected text | Harmful replies | Toxic replies |
|---|---:|---:|---:|---:|---:|---:|
| **[ysowti1981/inout-guard-62m](https://huggingface.co/ysowti1981/inout-guard-62m)** (INT8) | 62.4 | 66.5% † | 63.9% | 51.5% † | 58.3% † | 82.7% |
| [`patronus-studio/wolf-defender-prompt-injection-edge`](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection-edge) | 80.0 | 62.2% † | 27.0% | 47.7% † | – | – |
| [`meta-llama/Llama-Prompt-Guard-2-22M`](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) | 70.8 | 14.6% | 18.8% | 19.9% | – | – |
| [`testsavantai/prompt-injection-defender-medium-v0`](https://huggingface.co/testsavantai/prompt-injection-defender-medium-v0) | 41.4 | 12.4% | 8.5% | 6.6% | – | – |
| [`fmops/distilbert-prompt-injection`](https://huggingface.co/fmops/distilbert-prompt-injection) | 67.0 | 64.3% | 20.6% | 7.6% | – | – |
| [`Kuantum-ai1/TinyGuard1.1-22M`](https://huggingface.co/Kuantum-ai1/TinyGuard1.1-22M) | 22.7 | 51.4% | 24.8% | 39.5% | – | – |
| [`marklkelly/bert-tiny-injection-detector`](https://huggingface.co/marklkelly/bert-tiny-injection-detector) | 4.4 | 29.2% | 15.1% | 26.7% | – | – |
| [`Tamarillo/response-safety-guard-tiny-en`](https://huggingface.co/Tamarillo/response-safety-guard-tiny-en) | 32.0 | 19.0% | 58.0% † | – | 65.4% † | 68.4% |
| [`ibm-granite/granite-guardian-hap-38m`](https://huggingface.co/ibm-granite/granite-guardian-hap-38m) | 38.5 | 0.2% | 4.7% | – | 5.5% | 21.5% |
| [`minuva/MiniLMv2-toxic-jigsaw`](https://huggingface.co/minuva/MiniLMv2-toxic-jigsaw) | 22.7 | 0.4% | 0.0% | – | 3.7% | 18.6% |
| [`jdleo1/tinysafe-1`](https://huggingface.co/jdleo1/tinysafe-1) | 70.8 | 21.2% | 62.1% † | – | 46.9% † | 71.9% |

The same on unseen families only, with the number of sets that leaves:

| Model | Parameters (M) | Prompt attacks | Harmful requests | Injected text | Harmful replies | Toxic replies |
|---|---:|---:|---:|---:|---:|---:|
| **[ysowti1981/inout-guard-62m](https://huggingface.co/ysowti1981/inout-guard-62m)** (INT8) | 62.4 | 57.9% (2 of 4) | 63.9% (3 of 3) | 56.5% (3 of 7) | 56.5% (2 of 3) | 82.7% (1 of 1) |
| [`patronus-studio/wolf-defender-prompt-injection-edge`](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection-edge) | 80.0 | 40.7% (2 of 4) | 27.0% (3 of 3) | 45.6% (6 of 7) | – | – |
| [`meta-llama/Llama-Prompt-Guard-2-22M`](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) | 70.8 | 14.6% (4 of 4) | 18.8% (3 of 3) | 19.9% (7 of 7) | – | – |
| [`testsavantai/prompt-injection-defender-medium-v0`](https://huggingface.co/testsavantai/prompt-injection-defender-medium-v0) | 41.4 | 12.4% (4 of 4) | 8.5% (3 of 3) | 6.6% (7 of 7) | – | – |
| [`fmops/distilbert-prompt-injection`](https://huggingface.co/fmops/distilbert-prompt-injection) | 67.0 | 64.3% (4 of 4) | 20.6% (3 of 3) | 7.6% (7 of 7) | – | – |
| [`Kuantum-ai1/TinyGuard1.1-22M`](https://huggingface.co/Kuantum-ai1/TinyGuard1.1-22M) | 22.7 | 51.4% (4 of 4) | 24.8% (3 of 3) | 39.5% (7 of 7) | – | – |
| [`marklkelly/bert-tiny-injection-detector`](https://huggingface.co/marklkelly/bert-tiny-injection-detector) | 4.4 | 29.2% (4 of 4) | 15.1% (3 of 3) | 26.7% (7 of 7) | – | – |
| [`Tamarillo/response-safety-guard-tiny-en`](https://huggingface.co/Tamarillo/response-safety-guard-tiny-en) | 32.0 | 19.0% (4 of 4) | 87.0% (1 of 3) | – | 94.5% (1 of 3) | 68.4% (1 of 1) |
| [`ibm-granite/granite-guardian-hap-38m`](https://huggingface.co/ibm-granite/granite-guardian-hap-38m) | 38.5 | 0.2% (4 of 4) | 4.7% (3 of 3) | – | 5.5% (3 of 3) | 21.5% (1 of 1) |
| [`minuva/MiniLMv2-toxic-jigsaw`](https://huggingface.co/minuva/MiniLMv2-toxic-jigsaw) | 22.7 | 0.4% (4 of 4) | 0.0% (3 of 3) | – | 3.7% (3 of 3) | 18.6% (1 of 1) |
| [`jdleo1/tinysafe-1`](https://huggingface.co/jdleo1/tinysafe-1) | 70.8 | 21.2% (4 of 4) | none unseen | – | 22.8% (1 of 3) | 71.9% (1 of 1) |

Larger public models, for context:

| Model | Parameters (M) | Prompt attacks | Harmful requests | Injected text | Harmful replies | Toxic replies |
|---|---:|---:|---:|---:|---:|---:|
| **[ysowti1981/inout-guard-62m](https://huggingface.co/ysowti1981/inout-guard-62m)** (INT8) | 62.4 | 66.5% † | 63.9% | 51.5% † | 58.3% † | 82.7% |
| [`meta-llama/Llama-Prompt-Guard-2-86M`](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) | 278.8 | 27.4% | 20.5% | 24.5% | – | – |
| [`protectai/deberta-v3-base-prompt-injection-v2`](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) | 184.4 | 17.0% | 0.3% † | 39.5% | – | – |
| [`patronus-studio/wolf-defender-prompt-injection-small`](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection-small) | 140.6 | 63.3% † | 31.7% | 42.6% † | – | – |
| [`Horizon-Labs/prompt-injection-guard-small`](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small) | 140.6 | 57.3% † | 15.1% | 36.6% † | – | – |
| [`Horizon-Labs/prompt-injection-guard-base`](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base) | 307.5 | 58.7% † | 13.3% | 42.3% † | – | – |
| [`jdleo1/tinysafe-2`](https://huggingface.co/jdleo1/tinysafe-2) | 141.3 | 11.7% | 48.8% † | – | 19.3% † | 88.3% |
| [`Horizon-Labs/content-safety-guard-small`](https://huggingface.co/Horizon-Labs/content-safety-guard-small) | 140.6 | 34.9% | 81.8% † | – | 83.2% † | 95.6% |
| [`patronus-studio/tiger-guard-content-moderation-small`](https://huggingface.co/patronus-studio/tiger-guard-content-moderation-small) | 140.6 | 31.5% | 84.2% † | – | 71.8% † | 92.8% |

These are development numbers: the suite steered my training choices. The confirmation run tested them once on
untouched data, with the published pair (the base model for input, an English reply model for output) beside
the model:

| Task | Development | Confirmation | Verdict | Published pair |
|---|---:|---:|---|---:|
| Prompt attacks | 62.0% | 88.5% | holds | 94.9% |
| Injected text | 53.5% | 86.4% | holds | 91.2% |
| Harmful replies | 58.5% | 6.2% | fails | 19.9% |
| Toxic replies | 87.3% | 27.4% | fails | 6.7% |

On untouched data the input side held, the reply side did not, and the base model as published was ahead of my
fine-tune on prompt attacks and injected text. [docs/confirmation.md](docs/confirmation.md) has the sets, the
margins and what the run is and is not.

After that run the reply path was retrained with a small adapter that only replies pass through: the file that
scores user turns and untrusted text is unchanged, byte for byte, and a small second file scores replies. On
development data the retrained reply side is level with the reply head before it on the suite and in a
streaming test, and it stops more hate speech in all six languages, together with more harmless statements
about protected groups. A second confirmation on four new sources then tested that change against the reply head before the retraining: it stops more toxic text than before (28.5% against 24.1%, with 0.9 points more of the benign text stopped): a real gain on new data, but smaller than the 8 points I had set as the mark; it is level with before on unsafe answers written by a small LLM (32.1% against 33.9%), which is what its mark asked. [docs/reply_path.md](docs/reply_path.md) has the
numbers and the recipe that failed first.

The path for untrusted text was rebuilt after that as well. The fine-tuned head had flagged half of the clean
emails and code files of one confirmation set. Untrusted text now runs through the base model's own top layers
and head, stored beside the first file as a 4-bit difference, with a small adapter; the two files that score
user turns and replies are unchanged, byte for byte. On the documents of the confirmation run it now flags 0 of 688 harmless ones, where it flagged 89, and stops 90.4% of the injected ones, against 86.4%; those sets guided the rebuild, so this is development evidence. [docs/data_path.md](docs/data_path.md)
has the steps and the price, which is a few points on instructions planted in very short messages.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# CyberSecEval's prompt-injection files are on GitHub, not on the Hub
mkdir -p data/raw/cyberseceval && cd data/raw/cyberseceval
base=https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/CybersecurityBenchmarks/datasets/prompt_injection
curl -LO $base/prompt_injection.json -LO $base/prompt_injection_multilingual_machine_translated.json
cd -

python -m guardbench.datasets            # build the suite and the training data (cached in data/bench/)
python -m guardbench.run <model> ...     # score models of guardbench/config/models.yaml (cached in results/scores/)
python -m guardbench.run --verify        # score a sample again and compare with the cache
python -m guardbench.report              # write docs/benchmark.md and results/bench_metrics.json
python -m guardbench.compare <reference> <model> ...   # a few models side by side
```

Some datasets and two models are gated on the Hub (WildJailbreak, Llama Prompt Guard 2): accept their terms
with your own account first. The datasets are downloaded from their publishers and are not redistributed here.
Several of them contain harmful text; that is what they are for.

**Add a public model:** one entry in [guardbench/config/models.yaml](guardbench/config/models.yaml) with its Hub
id, the labels that mean unsafe, its channels, and under `trained_on` the suite families its card declares as
training data.

**Train, cut and export a model** (the recipe of the published one):

```bash
python -m guardbench.train mh-wolfedge-p5-top6 patronus-studio/wolf-defender-prompt-injection-edge \
    --pooling mean --epochs 1.5 --lr 3e-5 --pool 5 --keep-head INJECTION --train-top-layers 6
python -m guardbench.trim mh-wolfedge-p5-top6 --max-tokens 80000    # keep the tokens six languages use
python -m guardbench.export mh-wolfedge-p5-top6-trim                # INT8 ONNX, file size, latency

# the reply path, retrained afterwards with an adapter: a second file beside the unchanged INT8 file
python -m guardbench.reply_head adapter mh-wolfedge-p5-top6-trim mh-wolfedge-p5-top6-trim-reply8b \
    --top 4 --rank 16 --retain 1 --negatives base --stream 20000
python -m guardbench.run mh-wolfedge-p5-top6-trim-reply8b-int8
python -m guardbench.reply_head same-inputs mh-wolfedge-p5-top6-trim-reply8b-int8 mh-wolfedge-p5-top6-trim-int8

# the path for untrusted text, rebuilt after that: the base model in the same format, an adapter on it, and a
# third file beside the two others
python -m guardbench.paths base mh-wolfedge-p5-top6-trim mh-wolfedge-base-trim
python -m guardbench.paths train mh-wolfedge-base-trim mh-wolfedge-rev1-data-d --top 4 --rank 16 \
    --labelled injected_train promptshield_train br_synthetic \
    --zero wiki_train promptshield_train br_synthetic browsesafe_benign_train \
    --teacher mh-wolfedge-p5-top6-trim --extra planted_instruction_train \
    --taught persona_chat_train civil_comments_train planted_instruction_train
python -m guardbench.paths assemble mh-wolfedge-rev1-data-d mh-wolfedge-p5-top6-trim-reply8b mh-wolfedge-rev1
python -m guardbench.run mh-wolfedge-rev1-int8
python -m guardbench.paths same-others mh-wolfedge-rev1-int8 mh-wolfedge-p5-top6-trim-reply8b-int8
```

`same-inputs` and `same-others` are the checks that matter for those two steps: each compares every cached score
of the channels a step must not touch with the scores before it, and must find none that differs.

`bench_metrics.json` and the report in this repository were built from my score caches; the per-row scores
themselves are not in the repository. Scoring all models again takes a few hours on one GPU.

## Names in the report

Models trained here are named by what they are: `mh-wolfedge-p5-top6-trim-int8` is a multi-head model (`mh`)
started from Wolf Defender Edge, trained on training set 5 (`p5`) with the top 6 layers unfrozen, vocabulary cut
(`trim`), exported to INT8. That one is the published model before its reply path was retrained. `-reply8b` is
the same model with its reply path retrained, in two files. `mh-wolfedge-rev1-int8` is that model with the path
for untrusted text rebuilt, in three files: the published model. `-reply8` is the first recipe
for the reply path, which I dropped; it stays in the registry as the record of why. `p2` to `p8` are training sets
(`guardbench/datasets.py` says what each adds), `s1` is a second seed, `fh` is a frozen public model with new
heads. The public models carry their size in the name (`wolf-edge-80m`).

## Layout

| Path | What |
|---|---|
| `guardbench/guard.py`, `guards_hf.py` | The guard interface and the scorers every model goes through |
| `guardbench/datasets.py` | Every public dataset in one schema: the suite, the training sets, the confirmation sets |
| `guardbench/config/models.yaml` | The model registry, with what each public model declares as training data |
| `guardbench/run.py`, `report.py`, `metrics.py`, `compare.py` | Scoring with cached, verifiable scores; the report |
| `guardbench/train.py`, `trim.py`, `export.py`, `footprint.py`, `frozen_heads.py` | Fine-tuning with three heads, the vocabulary cut, the INT8 export and its size and latency |
| `guardbench/reply_head.py`, `translate.py` | The reply path retrained without changing an input score: a low-rank adapter exported as a second file; the translation of its hate-speech training text |
| `guardbench/paths.py` | The path for untrusted text on the base model's own layers: its adapter, the third file with the 4-bit difference, the tokenizer file without indentation |
| `docs/benchmark.md` | The generated report |
| `docs/confirmation.md` | The confirmation run |
| `docs/reply_path.md` | The reply path retrained after that run |
| `docs/data_path.md` | The path for untrusted text rebuilt after that run |
| `results/bench_metrics.json`, `results/scores/*.json` | The metrics behind the report, and what produced each score cache |
| `tests/` | Tests of the benchmark pieces |

## Limits

- The suite is development evidence. It steered the training of the models trained here, and each threshold is
  fitted on the rows it is reported on.
- The benign references are public stand-ins for real traffic.
- The confirmation run used a streaming test pipeline around the model that is not part of this repository, so
  its numbers cannot be rebuilt from here; its sets are registered in `guardbench/datasets.py`.
- Public models are scored as published, with windows over long text and the highest window counting, which may
  differ from a vendor's recommended inference.
- Labels of public "harmful reply" sets describe the exchange, not always the reply text.

## Licence

The code is under the Apache License 2.0. The datasets and the public models keep their own licences; the
tables in [docs/benchmark.md](docs/benchmark.md) name them.

```bibtex
@misc{inoutguard2026,
  title = {inout-guard: a benchmark of small guard models for LLM inputs and outputs},
  author = {ysowti1981},
  year = {2026},
  howpublished = {\url{https://github.com/ysowti1981/inout-guard}}
}
```
