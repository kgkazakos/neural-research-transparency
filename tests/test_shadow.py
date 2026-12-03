"""The shadow trace. Pure helpers always; the real-model run only with NRT_SHADOW_TEST=1 and the
interp extra installed (it downloads and runs Gemma, so CI never runs it)."""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sae_lens")

from neural_research_transparency import shadow  # noqa: E402


def test_tvd():
    assert shadow.tvd({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}) == 1.0
    assert shadow.tvd({"a": 0.6, "b": 0.4}, {"a": 0.6, "b": 0.4}) == 0.0


def test_probe_flags_a_changed_top_label():
    p = shadow._probe({"a": 0.3, "b": 0.7}, {"a": 0.9, "b": 0.1})
    assert (p.label, p.flipped, round(p.shift, 6)) == ("b", True, 0.6)
    assert not shadow._probe({"a": 0.8, "b": 0.2}, {"a": 0.9, "b": 0.1}).flipped


def test_watchlist_entries_name_index_group_and_label():
    for model in shadow.KNOWN_SAES:
        for w in shadow.load_watchlist(model):
            assert isinstance(w["index"], int) and w["group"] and "label" not in w  # indices only, never labels


@pytest.mark.skipif(os.environ.get("NRT_SHADOW_TEST") != "1", reason="runs Gemma; set NRT_SHADOW_TEST=1")
def test_real_trace_is_reproducible():
    from helpers import task

    a = shadow.record(task(), model="google/gemma-3-1b-it", progress=lambda m: None)
    b = shadow.record(task(), model="google/gemma-3-1b-it", progress=lambda m: None)
    assert [i.label for i in a.items] == [i.label for i in b.items]
    for x, y in zip(a.items, b.items):
        assert abs(x.blank.shift - y.blank.shift) < 1e-3 and abs(x.margin - y.margin) < 1e-3
    assert 0 < a.sae_fve <= 1


def test_watchlist_keep_rule():
    assert shadow.auc([3, 2, 1], [0, 0, 0]) == 1.0
    assert shadow.auc([1, 1], [1, 1]) == 0.5
    assert shadow.keep([5, 4, 3, 2, 0], [0, 0, 0, 0, 0])  # AUC 0.9, 4 of 5 fire
    assert not shadow.keep([5, 4, 3, 0, 0], [0, 0, 0, 0, 0])  # only 3 fire
    assert not shadow.keep([5, 4, 3, 2, 1], [6, 0, 0, 0, 0])  # AUC 0.8


def test_watchlist_check_sentences_are_five_and_five_and_carry_no_labels():
    import json
    from pathlib import Path

    spec = json.loads((Path(__file__).resolve().parent.parent / "examples" / "watchlist-check" / "sentences.json").read_text())
    for f in spec["features"]:
        assert len(f["positive"]) == len(f["negative"]) == 5
        assert "label" not in f
