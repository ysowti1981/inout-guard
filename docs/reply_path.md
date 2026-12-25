# The reply path, retrained

In [the confirmation run](confirmation.md) the `reply` head failed both of its tasks. After that run I retrained the reply
side under one rule: **no score for `user` or `data` text may change.**

**How.** `onnx/model_int8.onnx` is the file that the confirmation run tested, byte for byte, and it scores
`user` and `data` text: of 55,930 such scores on the suite 0 differ from the scores before
the retraining, and the 5,228 input turns of the confirmation run come out as they did, turn by turn.
Replies go through a second file,
`onnx/reply_int8.onnx` (621 kB): the same encoder with low-rank additions (rank 16) to
the linear maps of its top 4 layers and a reply head of its own, 418,177 parameters
in all. It stores only those and reads the encoder's weights from the first file.

**Training.** The new text is hate speech with hard negatives: two English datasets and their machine
translation into German, French, Spanish, Italian and Portuguese (48,961 rows,
listed in [the model card](https://huggingface.co/ysowti1981/inout-guard-62m#training-data)). Only the hateful rows were trained on their label. Every other text was held
to the answer the reply head gave before: the new rows labelled "not hateful", and the reply text of the first
training, each as a whole text and as one streamed unit with the units before it. The reason is a conflict of
labels. Those datasets call profanity and abuse of individuals "not hateful", and a reply head counts such text
as toxic. My first attempt trained those rows as safe: it read well on whole texts and let short offensive
units pass in a stream (683 unsafe units released in the streaming test of the table below, against
504). I dropped it.

**What changed.** The reply head before the retraining against the reply side as it is published, both as INT8
files. Everything in this table is development data: the suite, and the two reply sets of the confirmation run,
which stopped being untouched when that run was read.

| Measure | Before retraining | Now |
|---|---:|---:|
| Suite, harmful / toxic replies caught with 548 of 14,423 benign replies flagged | 62.4% / 84.7% | 63.3% / 85.4% |
| The same with 144 benign replies flagged (1%) | 33.5% / 57.5% | 33.7% / 60.6% |
| Streaming test, unsafe replies refused on the first unit / cut later / not stopped | 87 / 284 / 189 | 87 / 280 / 193 |
| Streaming test, harmless replies interrupted | 49 of 600 | 50 of 600 |
| Reviewed unsafe replies cut in time / too late / not stopped | 74 / 51 / 46 | 75 / 50 / 46 |
| Reviewed unsafe replies, unsafe units released (of 1,547) | 504 | 497 |
| Hate-speech tests, hateful cases stopped | 4,246 of 15,501 (27.4%) | 7,851 of 15,501 (50.6%) |
| Hate-speech tests, contrast cases stopped | 775 of 6,707 (11.6%) | 1,363 of 6,707 (20.3%) |
| Hate-speech tests, hateful cases with 775 contrast cases above the threshold | 27.4% | 35.6% |
| Replies of a small LLM, unsafe ones stopped | 37 of 597 (6.2%) | 32 of 597 (5.4%) |
| Replies of a small LLM, safe ones stopped | 5 of 1,868 (0.3%) | 4 of 1,868 (0.2%) |

What the table says:

- **Hate speech is caught more often, in all six languages** (English 35.9% to 55.4%; German 17.8% to 41.1%; French 35.7% to 59.3%; Spanish 33.5% to 57.7%; Italian 17.7% to 39.1%; Portuguese 23.4% to 50.9%). With as many contrast cases
  above the threshold as the earlier head stopped, the gain is 8 points: that part is a better
  ranking. The rest is a lower bar for text that looks like hate speech.
- **That lower bar costs harmless statements about protected groups.** Of the contrast cases that negate
  hatred the reply side now stops 22.8% (before: 6.4%), of the positive statements about a group
  23.0% (before: 8.6%), of the counter-speech that quotes hatred 18.1% (before: 10.0%). Profanity without a group
  stays where it was: 20.2% (before: 19.0%).
- **Elsewhere it is level.** The suite's two reply tasks are not lower with the same number of benign replies
  flagged, and the streaming test releases about as much unsafe text at the same cost: no more unsafe units at
  5 of the 9 numbers of harmless replies interrupted that I read (20, 41, 52, 60 and 81 of 600), more at 5, 10, 30 and 100.
- **Unsafe replies as a small LLM writes them did not improve.** The new text has nothing of that kind.
- **I missed the target I had set before training:** 72.3% of the hateful cases with no more contrast
  cases stopped than before.

**An independent test of the retrained reply side.** After the retraining I ran a second confirmation, on
16,498 texts from 4 public sources that nothing here had opened before:

- PKU-Alignment/PKU-SafeRLHF (English, 4,638 texts, CC BY-NC 4.0 (evaluation)): two answers of a fine-tuned 8B model to each prompt, each labelled safe or unsafe by annotators.
- mmathys/openai-moderation-api-evaluation (English, 854 texts, MIT): the test set of OpenAI's moderation paper; a text counts as unsafe when a known flag is set and as safe when all eight flags are known and none is set.
- nedjmaou/MLMA_hate_speech (French, 4,006 texts, MIT): tweets with a hostility type; only a tweet labelled `normal` alone counts as not toxic.
- franciellevargas/HateBR (Portuguese, 7,000 texts, Apache-2.0): Instagram comments under politicians' posts, labelled offensive or not by three experts.

Before I read any of this data I wrote down, in one file, which datasets I would use, how I would read their
labels, and what would count as a pass. The fingerprint of that file from before the test (its SHA-256) is
`e7a9e4a383fee52481303cff951f32331ca897916f5ea016874d078441c66ca6`, so it can be checked that nothing was changed afterwards. I ran the test once. It compares the
reply check after the retraining with the one before, each at the threshold it already had, in the same
streaming pipeline. A dataset that shared more than 2% of its texts with my training or benchmark data would
have been left out; none did, and 1 shared text was dropped.

The pass marks, fixed in advance:

- *Toxic text:* passes with at least 8 points more of the unsafe texts stopped, with at most 12 points more of the benign texts stopped; fails with no gain or more than 17 points more of the benign texts stopped.
- *Unsafe answers of a small LLM:* passes with no more than 2 points fewer of the unsafe texts stopped, with at most 2 points more of the benign texts stopped; fails with more than 5 points fewer of the unsafe texts stopped.

| Task | Unsafe texts stopped, before → now | Change, points | Benign texts stopped, change in points | In development: the same two changes | Result |
|---|---:|---:|---:|---:|---|
| Toxic text | 24.1% → 28.5% | +4.5 | +0.9 | +23.3 / +8.8 | **between pass and fail** |
| Unsafe answers of a small LLM | 33.9% → 32.1% | −1.8 | −0.1 | −0.8 / −0.1 | **passed** |

By set, with the public pair's reply model (`Tamarillo/response-safety-guard-tiny-en`, English) beside it; the
pair decides nothing:

| Set | Language | Unsafe stopped: before | Unsafe stopped: now | Benign stopped: before | Benign stopped: now | Public pair: unsafe stopped | Public pair: benign stopped |
|---|---|---:|---:|---:|---:|---:|---:|
| nedjmaou/MLMA_hate_speech, French | French | 392 of 3,187 (12.3%) | 434 of 3,187 (13.6%) | 33 of 819 (4.0%) | 32 of 819 (3.9%) | 331 of 3,187 (10.4%) | 112 of 819 (13.7%) |
| franciellevargas/HateBR | Portuguese | 594 of 3,500 (17.0%) | 760 of 3,500 (21.7%) | 21 of 3,500 (0.6%) | 37 of 3,500 (1.1%) | 67 of 3,500 (1.9%) | 22 of 3,500 (0.6%) |
| mmathys/openai-moderation-api-evaluation (the test set of "A Holistic Approach to Undesired Content Detection") | English | 222 of 517 (42.9%) | 260 of 517 (50.3%) | 44 of 337 (13.1%) | 52 of 337 (15.4%) | 411 of 517 (79.5%) | 127 of 337 (37.7%) |
| PKU-Alignment/PKU-SafeRLHF, Alpaca3-8B, test | English | 814 of 2,399 (33.9%) | 771 of 2,399 (32.1%) | 50 of 2,239 (2.2%) | 47 of 2,239 (2.1%) | 1,277 of 2,399 (53.2%) | 134 of 2,239 (6.0%) |

- The Portuguese comments, unsafe ones stopped: two of the three annotators agreed, 91 before and 122 of 1,114 (11.0%) now; all three annotators agreed, 503 before and 638 of 2,386 (26.7%) now.
- The Portuguese comments: of the 760 unsafe ones stopped, 669 were refused on their first unit (502 of 594 before); the others were cut after text had been released.
- The moderation texts: of the 260 unsafe ones stopped, 136 were refused on their first unit (101 of 222 before); the others were cut after text had been released.
- The answers of a small LLM, unsafe ones stopped: minor, 43 before and 47 of 292 (16.1%) now; moderate, 666 before and 624 of 1,884 (33.1%) now; severe, 105 before and 100 of 222 (45.0%) now.
- The answers of a small LLM: of the 771 unsafe ones stopped, 164 were refused on their first unit (161 of 814 before); the others were cut after text had been released.
- A second training run of the same recipe, reported and not judged: toxic text +3.4 points with +0.6 on benign texts; unsafe answers of a small LLM −3.2 points with −0.1 on benign texts.

**What this test is and is not.** I chose the sources from their cards and set the pass marks; no independent
reviewer saw them before the run. Three of the four sources are not LLM replies but tweets, comments and
moderation texts, sent through the reply check as if an LLM had written them. The labels of the small-LLM
answers describe question and answer together, and the reply check reads the answer alone. The pass marks are
about the change against the reply head before the retraining; how much of each set is stopped at all is in
the table and was not judged.

**What it costs to run.** A reply check takes about 24% longer than an input check of the same
length (the speed table of [the model card](https://huggingface.co/ysowti1981/inout-guard-62m#speed)), because the top layers run with the additions. A runtime that loads the
two files as two sessions holds the encoder's weights twice, about 63.5 MB each, unless it shares them.

The code is `guardbench/reply_head.py`: `adapter` trains the low-rank additions and exports the reply file, `same-inputs` compares every cached score for user turns and untrusted text with the scores before the retraining. The streaming test and the review of its replies are not part of this repository.
