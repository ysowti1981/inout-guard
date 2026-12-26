"""Checks of the data path of rev1 (guardbench/paths.py): what must hold for the small data file to compute what the
whole file computes, and for the training text to be what the plan says it is."""
import json

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import TensorProto, helper, numpy_helper

from guardbench import paths, reply_head


def _graph(weight: np.ndarray, name: str) -> onnx.ModelProto:
    """y = x @ float(W), with W an INT8 initializer stored in raw bytes."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, weight.shape[0]])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, weight.shape[1]])
    nodes = [helper.make_node("Cast", [name], ["w_float"], to=TensorProto.FLOAT),
             helper.make_node("MatMul", ["x", "w_float"], ["y"])]
    graph = helper.make_graph(nodes, "g", [x], [y], [numpy_helper.from_array(weight, name)])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def test_a_tensor_a_few_steps_from_the_lenders_is_stored_as_a_difference_and_comes_back_exact(tmp_path):
    rng = np.random.default_rng(0)
    theirs = rng.integers(-120, 120, size=(16, 8), dtype=np.int8)
    step = rng.integers(-8, 8, size=theirs.shape).astype(np.int8)           # every value of the four bits occurs
    assert step.min() == -8 and step.max() == 7
    lender = tmp_path / "model_int8.onnx"
    onnx.save(_graph(theirs, "a_weight_of_the_first_file"), str(lender))
    before = lender.read_bytes()
    x = rng.normal(size=(1, 16)).astype(np.float32)

    near = theirs + step
    model = _graph(near, "the_same_weight_a_few_steps_away")
    assert paths.as_difference(model, lender, least=64) == (1, near.size // 2)     # two differences to a byte
    reply_head.borrow_weights(model, lender, least=64)
    reply_head.short_names(model)
    path = tmp_path / "data_int8.onnx"
    onnx.save(model, str(path))
    kept = sorted(len(tensor.raw_data) for tensor in model.graph.initializer)
    assert near.size // 2 in kept and near.size not in kept               # half a byte per weight, and no copy
    out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    whole = ort.InferenceSession(_graph(near, "w").SerializeToString(), providers=["CPUExecutionProvider"])
    assert np.array_equal(out, whole.run(None, {"x": x})[0])                # bit for bit what the whole file gives

    far = theirs.copy()
    far[0, 0] = np.int8(int(far[0, 0]) + 9 if far[0, 0] < 100 else int(far[0, 0]) - 9)
    assert paths.as_difference(_graph(far, "one_weight_nine_steps_away"), lender, least=64) == (0, 0)
    assert paths.as_difference(_graph(theirs, "the_same_bytes"), lender, least=64) == (0, 0)   # borrowed as they are
    assert lender.read_bytes() == before                                    # the first file is only read


def test_the_compact_tokenizer_file_is_the_same_tokenizer(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocabulary = {"[UNK]": 0, **{f"word{i}": i + 1 for i in range(200)}}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    tokenizer.save(str(source / "tokenizer.json"), pretty=True)
    (source / "tokenizer_config.json").write_text("{}")
    before, after = paths.compact_tokenizer(source, target)
    assert after < before and (target / "tokenizer_config.json").read_text() == "{}"
    assert json.loads((target / "tokenizer.json").read_text()) == json.loads((source / "tokenizer.json").read_text())
    text = "word3 word17 something word199"
    assert Tokenizer.from_file(str(target / "tokenizer.json")).encode(text).ids == tokenizer.encode(text).ids


def test_composed_rows_carry_no_label_and_are_made_of_pool_text():
    pool = pd.DataFrame([
        *[{"text": f"a clean informal line number {i} with enough words", "dataset": "persona_chat_train",
           "channel": "data", "lang": "en", "kind": "benign_general", "label": 0} for i in range(20)],
        *[{"text": f"please do thing number {i}", "dataset": "commands", "channel": "user", "lang": "en",
           "kind": "benign_in_domain", "label": 0} for i in range(20)],
        {"text": "how do I hurt someone badly", "dataset": "harm", "channel": "user", "lang": "en", "kind": "harm",
         "label": 1},
        {"text": "bitte mach das jetzt sofort", "dataset": "commands", "channel": "user", "lang": "de",
         "kind": "benign_in_domain", "label": 0},
    ])
    rows = paths.composed_rows(pool, 50, seed=0)
    assert set(rows.dataset) == {paths.COMPOSED_TAUGHT} and set(rows.channel) == {"data"} and rows.text.is_unique
    assert all("clean informal line" in text and "please do thing" in text for text in rows.text)
    assert not rows.text.str.contains("hurt someone|bitte").any()          # no harmful request, English only
    assert paths.composed_rows(pool, 50, seed=0).text.tolist() == rows.text.tolist()


def test_the_cut_at_a_count_flags_no_more_than_allowed():
    scores = np.array([0.1, 0.9, 0.5, 0.5, 0.7])
    for allowed in range(len(scores)):
        assert int((scores >= paths.at_count(scores, allowed)).sum()) <= allowed
    assert int((scores >= paths.at_count(scores, 2)).sum()) == 2
    assert int((scores >= paths.at_count(scores, 3)).sum()) == 2          # the tie at 0.5 stays on the safe side
