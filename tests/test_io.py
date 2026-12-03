import dataclasses
import json

import pytest

from neural_research_transparency import ui_state as us
from neural_research_transparency.engine import analyze
from neural_research_transparency.io import to_export
from neural_research_transparency.models import Decision, Item

# The FrictionEvent fields epistemic-friction-logger reads, as discussion-guide-architect writes them.
EVENT_FIELDS = {"study_id", "researcher_id", "artifact_type", "ai_tool", "friction_type", "ai_output",
                "human_output", "ai_model", "rationale", "tags", "timestamp", "event_id"}


def model_report():
    r = analyze({"study_id": "onb-01", "researcher_id": "kk", "a": "x", "b": "y", "c": "z", "d": "w"})
    items = [dataclasses.replace(i, origin="model") for i in r.items[:3]] + [r.items[3]]
    return dataclasses.replace(r, items=items, model="any/model")


def decided(r):
    a, b, c, d = r.items
    s = us.record({}, a, "accept", decided_at="t1")
    s = us.record(s, b, "revise", "y2", source="model", instruction="shorter", decided_at="t2", model="any/model")
    s = us.record(s, c, "reject", decided_at="t3")
    s = us.record(s, d, "revise", "w2", decided_at="t4")
    return dataclasses.replace(r, decisions=us.decisions(r.items, s))


def test_meta_keys_are_ids_not_items():
    r = model_report()
    assert [i.id for i in r.items] == ["a", "b", "c", "d"] and (r.study_id, r.researcher_id) == ("onb-01", "kk")


def test_export_always_records_every_decision_with_its_instruction():
    exp = json.loads(json.dumps(to_export(decided(model_report()))))
    ds = exp["report"]["decisions"]
    assert [(d["item_id"], d["action"], d["text"], d["source"], d["instruction"]) for d in ds] == [
        ("a", "accept", None, "researcher", ""), ("b", "revise", "y2", "model", "shorter"),
        ("c", "reject", None, "researcher", ""), ("d", "revise", "w2", "researcher", "")]
    assert ds[1]["model"] == "any/model" and ds[2]["decided_at"] == "t3"
    assert [(i["id"], i["text"]) for i in exp["final"]["items"]] == [("a", "x"), ("b", "y2"), ("d", "w2")]


def test_events_use_the_friction_logger_fields_for_model_output_only():
    events = to_export(decided(model_report()))["events"]
    assert all(set(e) == EVENT_FIELDS for e in events)
    assert [(e["friction_type"], e["ai_output"], e["human_output"], e["rationale"]) for e in events] == [
        ("acceptance", "x", "", ""), ("edit", "y", "y2", "shorter"), ("rejection", "z", "", "")]
    assert events[1]["tags"] == ["item", "b", "edited-via-model-proposal"]
    assert {(e["study_id"], e["researcher_id"], e["ai_model"], e["ai_tool"]) for e in events} == {
        ("onb-01", "kk", "any/model", "neural-research-transparency")}
    assert events[0]["event_id"] == "neural-research-transparency:decision:a" and events[2]["timestamp"] == "t3"


def test_no_decisions_means_empty_record_not_a_missing_one():
    exp = to_export(analyze({"a": "x"}))
    assert exp["report"]["decisions"] == [] and exp["events"] == [] and exp["final"]["items"] == []


def test_decision_rules():
    with pytest.raises(ValueError):
        Decision("a", "maybe")
    with pytest.raises(ValueError):
        Decision("a", "accept", text="x")
    with pytest.raises(ValueError):
        Decision("a", "revise", text="x", source="model")  # a model revision records its instruction
    assert us.record({}, Item("a", "x"), "revise", "x")["a"] == Decision("a", "accept")
