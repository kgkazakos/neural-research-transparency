import json

import pytest

from neural_research_transparency.engine import analyze
from neural_research_transparency.io import (SHADOW_CAVEAT, default_trace_path, load_thresholds, load_trace,
                                             render_text, to_export, trace_from_dict, trace_to_dict, write_json)
from neural_research_transparency.models import EXPORT_SCHEMA, Decision, Feature, Thresholds

from helpers import item, probe, task, trace, watch


def _trace():
    it = item(margin=0.1, blank=probe(shift=0.0), watch=[watch(ablation_shift=0.5)])
    it = it.__class__(**{**it.__dict__, "features": {"data": [Feature(12, 3.5, "complaints about software")]}})
    return trace([it, item("q2")])


def test_trace_round_trips_through_json(tmp_path):
    t = _trace()
    write_json(tmp_path / "t.json", trace_to_dict(t))
    assert load_trace(tmp_path / "t.json") == t


def test_a_non_trace_file_is_refused():
    with pytest.raises(ValueError, match="Not a trace file"):
        trace_from_dict({"schema": "cpr.other/1"})


def test_default_trace_path_is_beside_the_task():
    assert str(default_trace_path("examples/coding.json")) == "examples/traces/coding.trace.json"


def test_thresholds_from_json_and_yaml(tmp_path):
    (tmp_path / "t.json").write_text('{"probe_shift": 0.3}')
    (tmp_path / "t.yaml").write_text("low_margin: 0.1\n")
    assert load_thresholds(tmp_path / "t.json").probe_shift == 0.3
    assert load_thresholds(tmp_path / "t.yaml").low_margin == 0.1
    assert load_thresholds(None) == Thresholds()


def test_export_is_versioned_records_decisions_and_carries_no_synthetic_block():
    r = analyze(task(), _trace())
    r.decisions = [Decision(r.items[0].id, "accept", "scaffold"),
                   Decision(r.items[1].id, "revise", "scaffold", text="Mask names and order.")]
    out = to_export(r)
    assert out["schema"] == EXPORT_SCHEMA and out["thresholds_status"] == "provisional"
    assert "_cpr_synthetic" not in out
    assert [g["id"] for g in out["final"]["guardrails"]] == [r.items[0].id, r.items[1].id]
    assert out["final"]["guardrails"][1]["text"] == "Mask names and order."
    assert out["events"] == []  # guardrails are tool-written: decisions on them are not friction with a model
    assert out["report"]["shadow"]["model"] == "google/gemma-3-4b-it"
    json.dumps(out)


def test_text_report_states_the_caveat_and_the_guardrails():
    txt = render_text(analyze(task(), _trace()))
    assert SHADOW_CAVEAT in txt and "provisional" in txt
    assert "Guardrails to review" in txt and "INSTRUCTION_LED" in txt


def test_watch_reference_table_is_rendered_and_exported_apart_from_findings():
    from neural_research_transparency.engine import analyze
    from neural_research_transparency.io import render_text, to_export

    r = analyze(task(), trace([item(watch=[watch(activation=300.0, fires_above=200.0, index=42)])]))
    text = render_text(r)
    assert "fired without moving the label" in text and "42" in text
    assert not r.findings_of("WATCHLIST_CAUSAL")
    assert to_export(r)["report"]["watch_reference"][0]["feature"] == 42
    assert trace_from_dict(trace_to_dict(trace([item(watch=[watch(fires_above=12.5)])]))).items[0].watch[0].fires_above == 12.5
