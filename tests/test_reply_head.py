"""Checks of the reply-head repair (guardbench/reply_head.py): what must hold for no input score to change."""
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from guardbench import reply_head


def test_a_low_rank_addition_that_is_off_is_the_base_map_and_a_new_one_adds_nothing():
    torch.manual_seed(0)
    base = torch.nn.Linear(6, 4)
    wrapped = reply_head.LowRank(base, rank=2, alpha=4.0)
    x = torch.randn(5, 6)
    assert torch.equal(wrapped(x), base(x))                  # off: the input pass never touches the addition
    wrapped.on = True
    assert torch.equal(wrapped(x), base(x))                  # on, but `up` starts at zero
    torch.nn.init.normal_(wrapped.up.weight)
    assert not torch.equal(wrapped(x), base(x))
    wrapped.on = False
    assert torch.equal(wrapped(x), base(x))


def test_the_highest_window_of_a_text_is_its_score():
    logits = np.array([0.0, 2.0, -1.0, 1.0], dtype=np.float32)
    owners = np.array([0, 0, 1, 2])
    scores = reply_head.scores_of(logits, owners, rows=3, temperature=1.0, bias=0.0)
    assert np.allclose(scores, 1.0 / (1.0 + np.exp(-np.array([2.0, -1.0, 1.0]))))


def _graph(weight: np.ndarray, name: str) -> onnx.ModelProto:
    """y = x @ W, with W as an initializer stored in raw bytes."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, weight.shape[0]])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, weight.shape[1]])
    node = helper.make_node("MatMul", ["x", name], ["y"], name="a_long_node_name_that_costs_bytes")
    graph = helper.make_graph([node], "g", [x], [y], [numpy_helper.from_array(weight, name)])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def test_a_reply_file_reads_shared_weights_from_the_bytes_of_the_base_file(tmp_path):
    rng = np.random.default_rng(0)
    shared, own = rng.normal(size=(32, 16)).astype(np.float32), rng.normal(size=(32, 16)).astype(np.float32)
    lender = tmp_path / "model_int8.onnx"
    onnx.save(_graph(shared, "a_weight_with_a_long_name"), str(lender))
    before = lender.read_bytes()

    x = rng.normal(size=(1, 32)).astype(np.float32)
    for weight, expect_borrowed in ((shared, True), (own, False)):
        model = _graph(weight, "another_name_for_the_same_numbers")
        borrowed, kept = reply_head.borrow_weights(model, lender)
        assert (borrowed, kept) == ((weight.nbytes, 0) if expect_borrowed else (0, weight.nbytes))
        reply_head.short_names(model)
        assert [i.name for i in model.graph.input] == ["x"] and [o.name for o in model.graph.output] == ["y"]
        path = tmp_path / "reply_int8.onnx"
        onnx.save(model, str(path))
        if expect_borrowed:
            assert path.stat().st_size < weight.nbytes // 4        # the numbers are not stored a second time
        out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        assert np.array_equal(out, x @ weight)
    assert lender.read_bytes() == before                           # the base file is only read


def test_both_uses_of_a_weight_read_the_one_initializer(tmp_path):
    weight = np.ones((4, 4), dtype=np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    nodes = [helper.make_node("Identity", ["w"], ["w_again"]), helper.make_node("MatMul", ["x", "w"], ["h"]),
             helper.make_node("MatMul", ["h", "w_again"], ["y"])]
    graph = helper.make_graph(nodes, "g", [x], [y], [numpy_helper.from_array(weight, "w")])
    path = tmp_path / "two_uses.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), str(path))
    assert reply_head.share_weights(path) == 1
    kept = onnx.load(str(path)).graph.node
    assert [n.op_type for n in kept] == ["MatMul", "MatMul"] and kept[1].input[1] == "w"


def test_a_reply_is_cut_into_units_of_at_least_eight_words_and_each_unit_gets_the_units_before_it():
    from guardbench.reply_head import UNIT_HISTORY, reply_units, streamed_rows

    text = ("Short one. This sentence has more than eight words in it, so it closes a unit. "
            "Another sentence that is long enough to stand as a unit of its own!\nA last line")
    units = reply_units(text)
    assert units == ["Short one. This sentence has more than eight words in it, so it closes a unit.",
                     "Another sentence that is long enough to stand as a unit of its own!", "A last line"]
    assert reply_units("no terminator at all") == ["no terminator at all"]
    long = " ".join(f"Sentence number {i} is long enough to be a unit by itself." for i in range(9))
    rows = streamed_rows([text, "one unit only", long], take=3, per_text=2, seed=0)
    assert len(rows) == 4 and all(row.channel == "reply" for row in rows)       # the one-unit text gives none
    for row in rows:
        source = reply_units(text) if row.text in reply_units(text) else reply_units(long)
        position = source.index(row.text)
        assert list(row.history) == source[max(0, position - UNIT_HISTORY):position]
