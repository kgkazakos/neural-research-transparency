from neural_research_transparency.engine import analyze
from neural_research_transparency.models import Finding

import pytest


def test_empty_fields_flagged_in_stable_order():
    r = analyze({"b": "", "a": None, "c": "ok"})
    assert [f.location for f in r.findings] == ["a", "b"]
    assert all(f.rule_id == "EMPTY_FIELD" for f in r.findings)


def test_no_findings_on_complete_input():
    assert analyze({"a": "x"}).findings == []


def test_deterministic():
    doc = {"x": "", "y": [], "z": "ok"}
    assert analyze(doc).to_dict() == analyze(doc).to_dict()


def test_invalid_severity_rejected():
    with pytest.raises(ValueError):
        Finding(rule_id="X", severity="critical", message="m")


def test_phrase_rule_has_a_span_and_whole_item_rules_do_not():
    from neural_research_transparency.engine import rule_span

    r = analyze({"a": "Recruit TBD people", "b": ""})
    assert [(f.rule_id, f.location) for f in r.findings] == [("PLACEHOLDER_TEXT", "a"), ("EMPTY_FIELD", "b")]
    assert rule_span("PLACEHOLDER_TEXT", "Recruit TBD people") == (8, 11)
    assert rule_span("EMPTY_FIELD", "") is None


def test_items_follow_input_keys():
    r = analyze({"b": "x", "a": ["p", "q"]})
    assert [(i.id, i.text, i.origin) for i in r.items] == [("a", '["p", "q"]', "human"), ("b", "x", "human")]
    assert r.findings_for("a") == []
