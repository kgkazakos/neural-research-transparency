from neural_research_transparency import ui_state as us
from neural_research_transparency.models import Finding, Item

import pytest

A = Item("a", "Recruit TBD people", origin="human")
B = Item("b", "Run five sessions", origin="model")
C = Item("c", "", origin="scaffold")
ITEMS = [A, B, C]


def test_record_accept_revise_reject_and_status():
    s = us.record({}, A, "accept")
    s = us.record(s, B, "revise", "Run six sessions")
    s = us.record(s, C, "reject")
    assert [us.status(s, i) for i in ITEMS] == ["accept", "revise", "reject"]
    assert us.shown(s, B).text == "Run six sessions" and us.shown(s, A) is A
    with pytest.raises(ValueError):
        us.record({}, A, "maybe")


def test_revise_without_change_is_accept_and_record_does_not_mutate():
    before = {}
    s = us.record(before, A, "revise", A.text)
    assert before == {} and s["a"].action == "accept" and s["a"].text is None
    assert us.clear(s, A) == {} and "a" in s


def test_progress_next_undecided_wraps_and_ends():
    s = us.record({}, B, "accept")
    assert us.progress(s, ITEMS) == (1, 3)
    assert us.next_undecided(ITEMS, s, "a") == "c"
    assert us.next_undecided(ITEMS, s, "c") == "a"
    s = us.record(us.record(s, A, "accept"), C, "accept")
    assert us.next_undecided(ITEMS, s, "a") is None


def test_decided_items_keep_order_and_leave_out_rejected_and_undecided():
    s = us.record(us.record({}, C, "accept"), B, "revise", "Run six sessions")
    s = us.record(s, A, "reject")
    assert [(i.id, i.text) for i in us.decided_items(ITEMS, s)] == [("b", "Run six sessions"), ("c", "")]


def test_provenance_codes():
    assert [us.provenance({}, i) for i in ITEMS] == ["Y", "M", "S"]
    s = us.record({}, B, "revise", "x", source="model", instruction="shorter")
    s = us.record(s, A, "revise", "y")
    assert us.provenance(s, B) == "A" and us.provenance(s, A) == "R"
    assert set(us.PROVENANCE_LEGEND) == {"M", "S", "Y", "R", "A"}


def test_flag_segments_cover_the_whole_text_worst_first():
    whole = Finding("X", "low", "m", "a")
    segs = us.flag_segments("abc", [whole, Finding("Y", "high", "m", "a")])
    assert [(t, [f.severity for f in c]) for t, c in segs] == [("abc", ["high", "low"])]
    assert us.flag_segments("abc", []) == [("abc", [])]


def test_trace_display_helpers():
    from helpers import item, probe, trace

    it = item(blank=probe(shift=0.0), probes={"labels_and_examples_reversed": probe(label="delight", shift=0.6, flipped=True),
                                               "examples_removed": None, "wording_neutral": None, "names_swapped": None})
    rows = us.probe_rows(it)
    assert rows[0] == ("data_blanked", "label held: frustration", "0.00")
    assert rows[1] == ("labels_and_examples_reversed", "label changed to delight", "0.60")
    assert rows[2] == ("examples_removed", "not applicable", "")
    assert us.attribution_text(it) == "persona 0.00 · instruction 0.30 · examples 0.10 · data 0.50 · options 0.10"
    tr = trace([it])
    assert us.neuronpedia_url(tr.shadow, 5) is None  # no Neuronpedia id recorded
    s = tr.shadow.__class__(**{**tr.shadow.__dict__, "neuronpedia": "gemma-3-4b-it/17-gemmascope-2-res-16k"})
    assert us.neuronpedia_url(s, 5) == "https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/5"
