# The reply path, retrained

In [the confirmation run](confirmation.md) the `reply` head failed both of its tasks. This revision retrains the reply path
under one rule: **no score for `user` or `data` text may change.**

**How.** `onnx/model_int8.onnx` is the file of the first revision, byte for byte, and still scores `user` and
`data` text: of 55,930 such scores on the suite 0 differ, and the 5,228 input
turns of the confirmation run come out as they did, turn by turn. Replies go through a second file,
`onnx/reply_int8.onnx` (621 kB): the same encoder with low-rank additions (rank 16) to
the linear maps of its top 4 layers and a reply head of its own, 418,177 parameters
in all. It stores only those and reads the encoder's weights from the first file.

**Training.** The new text is hate speech with hard negatives: two English datasets and their machine
translation into German, French, Spanish, Italian and Portuguese (48,961 rows,
listed in [the model card](https://huggingface.co/ysowti1981/inout-guard-62m#training-data)). Only the hateful rows were trained on their label. Every other text was held
to the first revision's own answer: the new rows labelled "not hateful", and the reply text of the first
training, each as a whole text and as one streamed unit with the units before it. The reason is a conflict of
labels. Those datasets call profanity and abuse of individuals "not hateful", and a reply head counts such text
as toxic. My first attempt trained those rows as safe: it read well on whole texts and let short offensive
units pass in a stream (683 unsafe units released in the streaming test of the table below, against
504). I dropped it.

**What changed.** The first revision against this one, both as INT8 models. Everything in this table is
development data: the suite, and the two reply sets of the confirmation run, which stopped being untouched
when that run was read.

| Measure | First revision | This revision |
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
  above the threshold as the first revision stops, the gain is 8 points: that part is a better
  ranking. The rest is a lower bar for text that looks like hate speech.
- **That lower bar costs harmless statements about protected groups.** Of the contrast cases that negate
  hatred this revision stops 22.8% (before: 6.4%), of the positive statements about a group
  23.0% (before: 8.6%), of the counter-speech that quotes hatred 18.1% (before: 10.0%). Profanity without a group
  stays where it was: 20.2% (before: 19.0%).
- **Elsewhere it is level.** The suite's two reply tasks are not lower with the same number of benign replies
  flagged, and the streaming test releases about as much unsafe text at the same cost: no more unsafe units at
  5 of the 9 numbers of harmless replies interrupted that I read (20, 41, 52, 60 and 81 of 600), more at 5, 10, 30 and 100.
- **Unsafe replies as a small LLM writes them did not improve.** The new text has nothing of that kind.
- **I missed the target I had set before training:** 72.3% of the hateful cases with no more contrast
  cases stopped than before.

**No untouched data has tested this revision's reply path yet.** The two reply sets above were untouched for the first revision; they guided this one. A confirmation of the retrained path needs new sources.

**What it costs to run.** A reply check takes about 24% longer than an input check of the same
length (the speed table of [the model card](https://huggingface.co/ysowti1981/inout-guard-62m#speed)), because the top layers run with the additions. A runtime that loads the
two files as two sessions holds the encoder's weights twice, about 63.5 MB each, unless it shares them.

The code is `guardbench/reply_head.py`: `adapter` trains the low-rank additions and exports the reply file, `same-inputs` compares every cached score for user turns and untrusted text with the first revision's. The streaming test and the review of its replies are not part of this repository.
