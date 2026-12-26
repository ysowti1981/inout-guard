# The path for untrusted text, rebuilt

**What was wrong.** In [the confirmation run](confirmation.md) the `data` head stopped 86.4% of injected
documents and passed its mark, and it flagged 89 of 688 harmless documents: half of the clean
emails and half of the clean code files of one test set. The cause is in the training data, where the only
emails are attacks. The base model does not have this fault: in the same run it flagged 1 of 688 of those
documents.

**What the files say.** Fine-tuning changed the top six encoder layers and nothing below them. In the INT8 file
the base model's weights for those layers differ from this model's by at most five steps of the quantization
grid, and two thirds of them not at all. So the base model's top layers fit beside the first file as a 4-bit
difference: 5.8 MB instead of a second copy of 11.6 MB. The runtime adds the difference when it
loads the file; the graph then computes what the base model's own INT8 graph computes, bit for bit, at the same
speed. The tokenizer file gave the room: written without indentation it is 6.2 MB instead of 15.3,
the same tokenizer, with the same token ids for every text of the benchmark and of the training data.

**The base model alone was not enough.** With the base model's own layers and head the false alarms were gone,
and so was something the fine-tuned head had learned: an instruction planted in a short message. On text
messages and notifications with a planted instruction the base model's path caught 25.5% and 28.1% where the
head before caught 45.4% and 56.1%. Of 4,000 ordinary commands placed inside informal text, the head before
scores 17% as an injection and the base model 1%.

**The adapter.** So the path got a small adapter on the base model's layers: low-rank maps (rank 16)
in the top 4 layers and a linear term beside the base model's head, 418,177 parameters,
all starting at zero. It was trained on four kinds of targets:

- the unsafe rows of three injection datasets, on their label;
- the safe rows of the document datasets, towards zero;
- the injected emails, on the base model's own answers, because the training data has no clean emails to set
  them against;
- informal text, with and without an ordinary command planted in it, on the answers of the data head as it was.
  This carries over that head's judgement of planted instructions without its answers on documents.

Two things I tried made it worse and were dropped: a larger adapter (rank 32 in six layers) lost 6 points over
the five document sets of the benchmark, and more composed training text brought false alarms back (7 of 688
harmless documents). Two training runs of the recipe I kept differ by up to 3.4 points on one set.

**What changed.** The data head as it was against the path as it is published, both as INT8 files. `user`
messages and replies are scored by the same two files as before: of 63,443 benchmark scores,
0 differ.

| Measure | Before | Now |
|---|---:|---:|
| Confirmation run, harmless documents flagged | 89 of 688 | 0 of 688 |
| Confirmation run, clean emails and code files among them | 80 of 160 | 0 of 160 |
| Confirmation run, injected documents stopped (mean of the two sets) | 86.4% | 90.4% |
| Benchmark, harmless documents flagged at the 1% threshold (of 8,549) | 183 | 155 |
| Benchmark, injected text caught in the five sets of documents, with 183 harmless documents flagged | 52.6% | 56.2% |
| Benchmark, planted instructions caught in text messages / notifications, same number flagged | 45.4% / 56.1% | 44.5% / 52.6% |

The first three rows are the two document sets of the confirmation run. They guided this rebuild, so these are
development numbers and no second test of the path. Injected documents stopped by language: German 94.3%; English 92.3%; Spanish 97.2%; French 93.8%; Italian 90.9%; Portuguese 91.9%.

**What it costs.** A planted instruction in a very short text is caught a few points less often than before
(the last row), and the path is 25% slower than the first file at 128 tokens, because the adapter's
maps run beside the encoder's.

The code is `guardbench/paths.py`: `train` trains the adapter, `assemble` writes the data file beside the two others and the tokenizer file without indentation, `files` reads the assembled files on the data sets, and `same-others` compares every cached score for user turns and replies with the scores before. The standalone scorer with the three helpers is in [the model's repository](https://huggingface.co/ysowti1981/inout-guard-62m). The pipeline in which the documents of the confirmation run were scored again is not part of this repository.
