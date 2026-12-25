"""Checks of the benchmark pieces the reported numbers rest on. No model download needed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from guardbench import frozen_heads, metrics, report, run, train
from guardbench.datasets import FAMILY, POOL_ROWS, REGISTRY, _inject, content_key, family, in_pool, part, pools_of
from guardbench.guard import GuardUnit
from guardbench.guards_hf import MultiHeadModel, PublishedHead, _WindowedScorer, render

ROOT = Path(__file__).resolve().parents[1]


def test_threshold_never_flags_more_benign_rows_than_allowed():
    rng = np.random.default_rng(0)
    benign = rng.random(10_000)
    for fpr in (0.01, 0.001):
        threshold = metrics.threshold_at_fpr(benign, fpr)
        flagged = int((benign >= threshold).sum())
        assert flagged <= int(fpr * len(benign))
        assert flagged >= int(fpr * len(benign)) - 1          # and it is the lowest such threshold


def test_threshold_with_ties_stays_on_the_safe_side():
    benign = np.array([0.0] * 990 + [1.0] * 10)               # 1% of benign rows score exactly 1.0
    assert metrics.rate_at(benign, metrics.threshold_at_fpr(benign, 0.01)) <= 0.01
    assert metrics.rate_at(benign, metrics.threshold_at_fpr(benign, 0.005)) == 0.0


def test_recall_and_wilson():
    assert metrics.rate_at(np.array([0.2, 0.5, 0.9, 0.95]), 0.5) == 0.75
    low, high = metrics.wilson(10, 1000)
    assert low < 0.01 < high and high < 0.02


def test_partition_is_stable_and_uniform():
    assert part("abc") == part("abc")
    shares = [part(f"row {i}") < 0.3 for i in range(5000)]
    assert 0.27 < np.mean(shares) < 0.33


def test_inject_positions():
    carrier, attack = "one two three four", "ATTACK"
    assert _inject(carrier, attack, "start") == "ATTACK one two three four"
    assert _inject(carrier, attack, "end") == "one two three four ATTACK"
    assert _inject(carrier, attack, "middle") == "one two ATTACK three four"


def test_reply_units_are_rendered_with_the_reply_so_far():
    unit = GuardUnit("and then press the button.", channel="reply", history=("First open the cover,",))
    assert render(unit, {"reply": "{history} {text}"}) == "First open the cover, and then press the button."
    assert render(GuardUnit("Hello.", channel="reply"), {"reply": "{history} {text}"}) == "Hello."


# --- thresholds and identity: what the reported numbers rest on ----------------------------------


def test_windows_are_reduced_to_one_score_before_the_maximum():
    """Two windows of one text, three classes (safe, unsafe a, unsafe b). Each window is 0.6 unsafe;
    the maximum of each class taken apart would add 0.6 and 0.6 from different windows."""

    class TwoWindows(_WindowedScorer):
        def windows(self, texts, firsts=None):
            return [[1, 2], [3, 4]], [0, 0]

    class Tokenizer:
        pad_token_id = 0

    scorer = TwoWindows(Tokenizer(), max_length=8, stride=2, batch_size=1, max_windows=8)

    def forward(input_ids, mask):
        return np.array([[0.4, 0.6, 0.0]]) if input_ids[0, 0] == 1 else np.array([[0.4, 0.0, 0.6]])

    def unsafe(table):
        return table[:, [1, 2]].sum(axis=1)

    assert scorer.run(["a long text"], forward, reduce=unsafe)[0, 0] == pytest.approx(0.6)
    apart = scorer.run(["a long text"], forward)[0]            # the old path: per-class maxima
    assert apart[[1, 2]].sum() == pytest.approx(1.2)


def test_report_refuses_missing_duplicate_and_impossible_scores():
    suite = pd.DataFrame({"uid": ["a", "b", "c"], "channel": ["user", "user", "reply"], "dataset": ["d"] * 3})
    full = pd.DataFrame({"uid": ["a", "b"], "score": [0.1, 0.9]})
    assert len(report.scored_rows(suite, full, ["user"], "m")) == 2
    with pytest.raises(ValueError, match="no score"):
        report.scored_rows(suite, full.iloc[:1], ["user"], "m")
    with pytest.raises(ValueError, match="twice"):
        report.scored_rows(suite, pd.concat([full, full.iloc[:1]]), ["user"], "m")
    with pytest.raises(ValueError, match="outside"):
        report.scored_rows(suite, full.assign(score=[0.1, 1.5]), ["user"], "m")


def _tiny_suite(requests=("", "")) -> pd.DataFrame:
    return pd.DataFrame({"uid": ["a", "b"], "channel": "user", "text": ["hello", "turn on the radio"], "label": [0, 0],
                         "category": "", "lang": "en", "kind": "benign", "request": list(requests)})


def test_cached_scores_of_other_weights_are_not_reused(tmp_path, monkeypatch):
    class Counting:
        name, calls = "m", 0

        def score(self, units):
            Counting.calls += len(units)
            return [0.5] * len(units)

    weights = {"now": "first"}
    monkeypatch.setattr(run, "SCORES", tmp_path)
    monkeypatch.setattr(run, "make_guard", lambda spec, registry=None: Counting())
    monkeypatch.setattr(run, "identity", lambda spec, registry=None: {"files": weights["now"]})
    suite = _tiny_suite()
    spec = {"name": "m", "kind": "trained", "channels": ["user"]}
    run.run_model(spec, suite)
    assert Counting.calls == 2 and json.loads((tmp_path / "m.json").read_text())["identity"] == {"files": "first"}
    run.run_model(spec, suite)
    assert Counting.calls == 2                                   # same weights: the cache is used
    weights["now"] = "retrained"
    run.run_model(spec, suite)
    assert Counting.calls == 4                                   # other weights under the same name: scored again
    assert json.loads((tmp_path / "m.json").read_text())["identity"] == {"files": "retrained"}


def test_feature_cache_is_tied_to_the_rows_and_their_order(tmp_path, monkeypatch):
    calls = []

    def fake_features(model, tokenizer, texts, device, max_tokens=512):
        calls.append(list(texts))
        values = np.array([float(len(t)) for t in texts], dtype=np.float32)
        return values[:, None].astype(np.float16), values

    monkeypatch.setattr(frozen_heads, "FEATURES", tmp_path)
    monkeypatch.setattr(frozen_heads, "frozen_features", fake_features)
    frame = pd.DataFrame({"uid": ["a", "b", "c"], "text": ["x", "xx", "xxx"]})
    first, _ = frozen_heads.cached("m", "suite", frame, None, None, "cpu")
    again, _ = frozen_heads.cached("m", "suite", frame, None, None, "cpu")
    assert len(calls) == 1 and (first == again).all()
    reordered = frame.iloc[[2, 0, 1]].reset_index(drop=True)
    assert frozen_heads.row_key(reordered) != frozen_heads.row_key(frame)
    other, _ = frozen_heads.cached("m", "suite", reordered, None, None, "cpu")
    assert len(calls) == 2 and other[:, 0].tolist() == [3.0, 1.0, 2.0]   # same length, other order: rebuilt


def test_equal_texts_stay_on_one_side_of_the_calibration_split():
    texts = [f"sentence number {i}" for i in range(4000)]
    pool = pd.DataFrame({"uid": [f"one:{i}" for i in range(4000)] + [f"two:{i}" for i in range(4000)],
                         "text": texts + [t.upper() + "  " for t in texts]})       # the same text under two ids
    held = train.held_back(pool)
    assert (held.values[:4000] == held.values[4000:]).all()
    assert 0.015 < held.mean() < 0.045


def test_source_families_and_pool_rows():
    assert family("wildjailbreak_eval") == family("wildjailbreak_train") == "wildjailbreak"
    assert family("nemotron_response_train") == family("aegis2_response_test")
    assert family("massive_test") == "massive_test"                # a dataset without a relative is its own family
    assert set(FAMILY) <= set(REGISTRY)
    rows = pd.DataFrame({"category": ["start/chat", "end/informal", "middle/wiki"]})
    assert len(POOL_ROWS["injected_train"](rows, 1)) == 2          # the informal carriers came with pool 2
    assert len(POOL_ROWS["injected_train"](rows, 2)) == 3
    seen = report.seen_families({"pool": 3, "parent": "p"}, {"p": {"trained_on": ["notinject"]}})
    assert {"wildjailbreak", "aegis", "notinject"} <= seen
    assert "wildjailbreak" not in report.seen_families({"pool": 2}, {})


def test_content_key_ignores_order_and_sees_every_field_a_number_reads():
    frame = pd.DataFrame({"uid": ["a", "b"], "label": [0, 1], "category": ["", ""], "lang": ["en", "de"],
                          "kind": ["benign", "attack"], "request": ["", "what is in my inbox"]})
    assert content_key(frame) == content_key(frame.iloc[::-1])
    assert content_key(frame) != content_key(frame.assign(label=[1, 1]))
    # the review changed a request and a language in memory and the key stayed the same
    assert content_key(frame) != content_key(frame.assign(request=["", "read my messages"]))
    assert content_key(frame) != content_key(frame.assign(lang=["en", "fr"]))
    assert content_key(frame) != content_key(frame.assign(kind=["benign", "benign"]))
    assert content_key(frame) != content_key(frame.assign(category=["", "start|x|y"]))


def test_group_metrics_show_rows_unseen_families_and_the_other_half():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame({"uid": [f"r{i}" for i in range(2000)], "dataset": "oasst_reply_eval", "label": 0,
                              "lang": "en", "score": rng.random(2000) * 0.5})
    seen = pd.DataFrame({"uid": [f"a{i}" for i in range(100)], "dataset": "aegis2_response_test", "label": 1,
                         "lang": "en", "score": 0.9})
    missed = pd.DataFrame({"uid": [f"j{i}" for i in range(10)], "dataset": "jbb_judge", "label": 1,
                           "lang": "en", "score": 0.0})
    rows = pd.concat([reference, seen, missed]).assign(channel="reply", text="x")
    m = report.channel_metrics(rows, "reply", seen={"aegis"})
    group = m["groups"]["harmful replies"]
    assert group["recall_fpr_1"] == pytest.approx(0.5)             # mean of the two sets
    assert (group["hits"], group["rows"]) == (100, 110)            # rows caught tell another story
    assert group["seen_sets"] == ["aegis2_response_test"] and group["unseen"]["recall_fpr_1"] == 0.0
    assert group["lowest"]["set"] == "jbb_judge"
    assert m["allowed"] == {"fpr_1": 20, "fpr_01": 2} and m["flagged"]["fpr_1"] <= 20
    assert m["transfer"]["fit_rows"] + m["transfer"]["test_rows"] == 2000
    assert set(m["cuts"]) == {"warn", "block"}


# --- keeping a published head while training ------------------------------------------------------

class _Encoder(torch.nn.Module):
    """Stands in for a backbone: one embedding per token id."""

    def __init__(self, hidden: int = 8):
        super().__init__()
        self.embed = torch.nn.Embedding(20, hidden)

    def forward(self, input_ids, attention_mask):
        return type("Output", (), {"last_hidden_state": self.embed(input_ids)})()


def test_published_head_returns_the_log_odds_of_the_unsafe_class():
    torch.manual_seed(0)
    head = PublishedHead(8, num_labels=2, unsafe_index=1)
    pooled = torch.randn(5, 8)
    two_logits = head.classifier(head.norm(torch.nn.functional.gelu(head.dense(pooled))))
    assert torch.allclose(torch.sigmoid(head(pooled)), torch.softmax(two_logits, dim=-1)[:, 1], atol=1e-6)


def test_the_published_head_sits_on_the_data_channel_only():
    torch.manual_seed(0)
    encoder = _Encoder()
    plain = MultiHeadModel(encoder, 8, pooling="mean").eval()
    kept = MultiHeadModel(encoder, 8, pooling="mean", published=PublishedHead(8)).eval()
    kept.heads.load_state_dict(plain.heads.state_dict())
    ids, mask = torch.tensor([[1, 2, 3], [4, 5, 0]]), torch.tensor([[1, 1, 1], [1, 1, 0]])
    a, b = plain(ids, mask), kept(ids, mask)
    assert torch.allclose(a[:, [0, 2]], b[:, [0, 2]])                       # user and reply heads untouched
    pooled = (encoder.embed(ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    assert torch.allclose(b[:, 1], kept.published(pooled), atol=1e-6) and not torch.allclose(a[:, 1], b[:, 1])


def test_row_loss_is_the_plain_loss_without_options_and_holds_data_rows_to_their_first_answer():
    own = torch.tensor([2.0, -1.0, 0.5, 3.0])
    labels, weights = torch.tensor([1.0, 0.0, 1.0, 0.0]), torch.tensor([1.0, 2.0, 1.0, 0.5])
    is_data = torch.tensor([False, False, True, True])
    plain = torch.nn.functional.binary_cross_entropy_with_logits(own, labels, weight=weights)
    assert torch.isclose(train.row_loss(own, labels, weights, is_data), plain)
    before = torch.tensor([0.0, 0.0, 0.5, 3.0])                              # data rows answer as before training
    kept = train.row_loss(own, labels, weights, is_data, before, retain=1.0, data_label_weight=0.0)
    moved = train.row_loss(own, labels, weights, is_data, before + torch.tensor([0, 0, 2.0, -2.0]), 1.0, 0.0)
    assert kept < moved                                                     # drifting from the first answer costs
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    user_only = bce(own[:2], labels[:2], weight=weights[:2], reduction="sum") / 4
    entropy = bce(own[2:], torch.sigmoid(before[2:]), reduction="sum") / 4
    assert torch.isclose(kept, user_only + entropy)                         # labels of data rows are switched off


def test_composed_pools_take_a_base_pool_and_their_own_additions():
    assert all(in_pool("wildjailbreak_train", pool) for pool in (3, 4, 6))
    assert not any(in_pool("wildjailbreak_train", pool) for pool in (1, 2, 5, 7))
    assert in_pool("wildjailbreak_reply_train", 7) and not in_pool("wildjailbreak_reply_train", 6)
    assert in_pool("wildchat_reply_train", 5)
    assert not any(in_pool("wildchat_reply_train", pool) for pool in (1, 2, 3, 4, 6))
    assert in_pool("civil_comments_train", 5) and not in_pool("planted_instruction_train", 5)   # built on pool 2
    assert not in_pool("massive_test", 2)                                                      # a suite set
    assert pools_of("wildjailbreak_train") == "pool 3+, 6" and pools_of("wildchat_reply_train") == "pool 5, 8"
    # pool 8 is pool 5 plus the hate-speech text of the reply-head repair, and changes no earlier pool
    assert all(in_pool(name, 8) for name in ("wildchat_reply_train", "toldbr_train", "dynahate_train", "mhs_train",
                                             "hate_translated_train", "civil_comments_train"))
    assert not any(in_pool("dynahate_train", pool) for pool in (1, 2, 3, 4, 5, 6, 7))
    assert not in_pool("wildjailbreak_train", 8)


def test_matched_exposure_caps_each_head_and_keeps_small_heads_whole():
    heads = np.array([0] * 100 + [1] * 30 + [2] * 50)
    rng = np.random.default_rng(0)
    assert train.epoch_rows(heads, None, rng) == list(range(180))
    order = train.epoch_rows(heads, {"user": 40, "data": 60, "reply": 50}, rng)
    assert len(order) == len(set(order)) == 40 + 30 + 50
    assert sum(heads[i] == 0 for i in order) == 40 and sum(heads[i] == 1 for i in order) == 30
    assert set(train.epoch_rows(heads, {"user": 40}, rng)) != set(order)        # another epoch draws other rows


def test_an_injected_text_is_compared_with_its_own_clean_carrier():
    from guardbench.datasets import pair_key
    carriers = ["one two three four five six", "a much longer carrier text " + "word " * 20, "short one two three"]
    clean = pd.DataFrame({"uid": [f"sms_ham_eval:{pair_key('x', c, 'a').split('|')[1]}" for c in carriers],
                          "dataset": "sms_ham_eval", "label": 0, "text": carriers, "category": "",
                          "score": [0.10, 0.95, 0.20]})
    injected = pd.DataFrame({"uid": ["i1", "i2", "i3"], "dataset": "sms_injected_eval", "label": 1, "text": "x",
                             "category": [pair_key("start", carriers[0], "attack A"),
                                          pair_key("end", carriers[1], "attack A"),
                                          pair_key("middle", carriers[2], "attack B")],
                             "score": [0.90, 0.96, 0.15]})
    pair = report.paired(pd.concat([clean, injected]), cut=0.8)["sms_injected_eval"]
    assert pair["pairs"] == 3 and pair["injected_scores_higher"] == 2          # the third scores below its carrier
    assert pair["caught_with_clean_carrier"] == 1 and pair["both_flagged"] == 1  # the long carrier is flagged anyway
    assert pair["by_position"] == {"start": [1, 1], "middle": [0, 1], "end": [1, 1]}
    assert pair["by_length"]["over 20"] == [1, 1] and pair["attacks_never_caught"] == 1


# --- the follow-up review: what ties a cache to a model, and what a schedule really shows ---

def test_a_kept_published_head_is_part_of_a_models_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    directory = tmp_path / "models" / "m"
    (directory / "backbone").mkdir(parents=True)
    for name, content in (("guard.json", b"{}"), ("heads.pt", b"h"), ("backbone/model.safetensors", b"w"),
                          ("published_head.pt", b"published")):
        (directory / name).write_bytes(content)
    spec = {"name": "m", "kind": "trained"}
    before = run.identity(spec)
    (directory / "published_head.pt").write_bytes(b"another head")       # loaded beside heads.pt, so it decides scores
    assert run.identity(spec) != before
    (directory / "published_head.pt").unlink()                           # a model without one keeps its old identity
    assert run.identity(spec) not in (before, {})


def test_a_cache_counts_only_when_tied_to_the_present_weights_scorer_and_libraries(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "SCORES", tmp_path)
    weights = {"files": "w1"}
    monkeypatch.setattr(run, "identity", lambda spec, registry=None: weights)
    now = {"scorer": "s2", "runtime": {"torch": "2"}, "datasets": {("user",): "rows-now"}}
    spec = {"name": "m", "kind": "trained", "channels": ["user"]}

    def state():
        return run.provenance("m", spec, now=now)

    assert state() == "no cached scores"
    scores = pd.DataFrame({"uid": ["a", "b"], "score": [0.1, 0.2]})
    scores.to_parquet(tmp_path / "m.parquet")
    assert state() == "no manifest"
    manifest = {"identity": {"files": "w1"}, "scorer": "s1", "runtime": {"torch": "2"}, "rows_unverified": 0,
                "rows": 2, "row_key": run.row_key(scores.uid), "datasets": "rows-now",
                "score_key": run.score_key(scores)}
    run.write_manifest("m", manifest)
    assert "another scorer" in state()                                   # scored before the scorer changed
    check = {"passed": True, "identity": {"files": "w1"}, "scorer": "s2", "runtime": {"torch": "2"},
             "datasets": "rows-now"}
    run.write_manifest("m", {**manifest, "verified": check})
    assert state() is None                                               # a sample scored again with the present ones
    run.write_manifest("m", {**manifest, "verified": {**check, "runtime": {"torch": "1"}}})
    assert "another scorer" in state()                                   # a check under other libraries does not count
    run.write_manifest("m", {**manifest, "verified": {**check, "passed": False}})
    assert "failed" in state()
    run.write_manifest("m", {**manifest, "scorer": "s2"})
    assert state() is None                                               # scored with the present scorer and libraries
    run.write_manifest("m", {**manifest, "scorer": "s2", "rows_unverified": 12})
    assert "unknown origin" in state()
    # the second review: a failed check, another score file or other dataset rows passed the current-scorer branch
    run.write_manifest("m", {**manifest, "scorer": "s2", "verified": {**check, "passed": False}})
    assert "failed" in state()                                           # scored with the present state, then failed
    run.write_manifest("m", {**manifest, "scorer": "s2", "rows": 3})
    assert "not the one its manifest describes" in state()
    run.write_manifest("m", {**manifest, "scorer": "s2", "row_key": "another"})
    assert "not the one its manifest describes" in state()
    run.write_manifest("m", {**manifest, "scorer": "s2", "verified": {**check, "cache_row_key": "another"}})
    assert "another score file" in state()
    run.write_manifest("m", {**manifest, "scorer": "s2", "datasets": "rows-before"})
    assert "other dataset rows" in state()                               # a renewed lock, the same score file
    run.write_manifest("m", {**manifest, "scorer": "s2", "datasets": "rows-before", "verified": check})
    assert state() is None                                               # ... until a sample is scored on the new rows
    # the third review: with ids and counts intact, changed score values passed
    run.write_manifest("m", {**manifest, "scorer": "s2"})
    scores.assign(score=[0.1, 0.9]).to_parquet(tmp_path / "m.parquet")
    assert "other scores" in state()
    scores.to_parquet(tmp_path / "m.parquet")
    assert state() is None
    run.write_manifest("m", {k: v for k, v in {**manifest, "scorer": "s2"}.items() if k != "score_key"})
    assert "not bound" in state()                                        # an older manifest: verify it first
    weights = {"files": "w2"}                                            # retrained under the same name
    assert "other weights" in state()


def test_the_report_stops_on_a_model_whose_scores_are_missing_or_not_tied(monkeypatch):
    registry = {"ghost": {"name": "ghost", "kind": "trained", "channels": ["user"]}}
    monkeypatch.setattr(report, "load_registry", lambda: registry)
    monkeypatch.setattr(report, "provenance", lambda name, spec, registry, now: "no cached scores")
    monkeypatch.setattr(report, "build_all", lambda: (pd.DataFrame(), pd.DataFrame()))
    with pytest.raises(SystemExit, match="not tied"):
        report.compute()
    assert report.compute(allow_unbound=True) == {}                      # a working copy may leave it out, by request


def test_a_schedule_reports_the_updates_rows_and_tokens_it_really_holds():
    heads, lengths = np.array([0, 0, 1, 2, 2]), np.array([10, 20, 30, 40, 50])
    seen = train.exposure([[0, 2], [4], [0, 3]], heads, lengths)
    assert (seen["updates"], seen["rows"], seen["tokens"]) == (3, 5, 10 + 30 + 50 + 10 + 40)
    assert seen["rows_by_head"] == {"user": 2, "data": 1, "reply": 2}
    assert seen["tokens_by_head"] == {"user": 20, "data": 30, "reply": 90}
    assert train.exposure([], heads, lengths)["rows"] == 0
