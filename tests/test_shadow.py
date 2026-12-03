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


def test_labels_read_from_cache_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(shadow, "LABEL_CACHE", tmp_path)
    lab = shadow.Labels("m/src", enabled=True)
    lab.cache = {"5": "lists"}
    lab.save()
    again = shadow.Labels("m/src", enabled=False)
    assert again.get(5) == "lists" and again.get(6) == ""


def test_watchlist_entries_name_index_group_and_label():
    for model in shadow.KNOWN_SAES:
        for w in shadow.load_watchlist(model):
            assert isinstance(w["index"], int) and w["group"] and "label" in w


@pytest.mark.skipif(os.environ.get("NRT_SHADOW_TEST") != "1", reason="runs Gemma; set NRT_SHADOW_TEST=1")
def test_real_trace_is_reproducible():
    from helpers import task

    a = shadow.record(task(), model="google/gemma-3-1b-it", labels=False)
    b = shadow.record(task(), model="google/gemma-3-1b-it", labels=False)
    assert [i.label for i in a.items] == [i.label for i in b.items]
    for x, y in zip(a.items, b.items):
        assert abs(x.blank.shift - y.blank.shift) < 1e-3 and abs(x.margin - y.margin) < 1e-3
    assert 0 < a.sae_fve <= 1
