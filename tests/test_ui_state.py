from neural_research_transparency import ui_state as us
from neural_research_transparency.engine import analyze, rule_span
from neural_research_transparency.models import Finding, Item

import pytest

A = Item("a", "Recruit TBD people")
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


def test_flag_segments_underline_the_phrase_or_the_whole_text():
    r = analyze({"a": A.text})
    segs = us.flag_segments(A.text, r.findings, rule_span)
    assert [(t, [f.rule_id for f in c]) for t, c in segs] == [
        ("Recruit ", []), ("TBD", ["PLACEHOLDER_TEXT"]), (" people", [])]
    whole = Finding("X", "low", "m", "a")
    segs = us.flag_segments("abc", [whole, Finding("Y", "high", "m", "a")])
    assert [(t, [f.severity for f in c]) for t, c in segs] == [("abc", ["high", "low"])]
    assert us.flag_segments("", [whole]) == [("", [whole])]
    assert us.flag_segments("abc", []) == [("abc", [])]


def test_word_diff_and_findings_delta():
    assert us.word_diff("run five sessions", "run six sessions") == [
        ("same", "run "), ("del", "five"), ("ins", "six"), ("same", " sessions")]
    f1, f2, f3 = Finding("R1", "low", "m", "a"), Finding("R2", "low", "m", "a"), Finding("R3", "low", "m", "a")
    assert [(k, f.rule_id) for k, f in us.findings_delta([f1, f2], [f2, f3])] == [
        ("gone", "R1"), ("new", "R3"), ("kept", "R2")]


def test_theme_tokens_follow_the_one_accent():
    light, dark = us.theme_tokens("#4f3d8f")
    assert light["accent"] == "#4f3d8f" and dark["accent"] == us.dark_accent("#4f3d8f") == "#7c66cc"
    assert set(light) == set(dark)
    css = us.theme_css()
    assert "prefers-color-scheme: dark" in css and f"--accent: {us.ACCENT};" in css
