import json
import sys

import pytest
from click.testing import CliRunner

from neural_research_transparency.cli import main
from neural_research_transparency.io import trace_to_dict, write_json
from neural_research_transparency.models import AI_PARADIGM, EXPORT_SCHEMA

from helpers import TASK_DOC, item, probe, trace, watch


@pytest.fixture
def task_path(tmp_path):
    p = tmp_path / "coding.json"
    write_json(p, TASK_DOC)
    t = trace([item("q1", margin=0.1, blank=probe(shift=0.0), watch=[watch(ablation_shift=0.4)]), item("q2")])
    write_json(tmp_path / "traces" / "coding.trace.json", trace_to_dict(t))
    return str(p)


def invoke(*args):
    return CliRunner().invoke(main, list(args))


def test_paradigm_command():
    r = invoke("paradigm")
    assert r.exit_code == 0 and AI_PARADIGM in r.output


def test_run_no_llm_finds_the_trace_beside_the_task(task_path):
    r = invoke("run", task_path, "--no-llm")
    assert r.exit_code == 0, r.output
    assert "INSTRUCTION_LED @ q1" in r.output and "Guardrails to review" in r.output


def test_run_no_llm_json_is_valid_and_versioned(task_path):
    r = invoke("run", task_path, "--no-llm", "--format", "json")
    payload = json.loads(r.output)
    assert payload["schema"] == EXPORT_SCHEMA
    assert payload["report"]["enrichment"] is None and payload["report"]["model"] is None
    assert "_cpr_synthetic" not in payload


def test_no_llm_never_imports_litellm(task_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)  # any import of it would raise
    assert invoke("run", task_path, "--no-llm").exit_code == 0


def test_thresholds_file_changes_findings(task_path, tmp_path):
    (tmp_path / "th.json").write_text('{"low_margin": 0.05}')
    r = invoke("run", task_path, "--no-llm", "--thresholds", str(tmp_path / "th.json"))
    assert "LOW_MARGIN" not in r.output


def test_export_to_file(task_path, tmp_path):
    out = tmp_path / "out.json"
    r = invoke("export", task_path, "--no-llm", "-o", str(out))
    assert r.exit_code == 0
    assert json.loads(out.read_text())["schema"] == EXPORT_SCHEMA


def test_a_missing_explicit_trace_is_an_error(task_path, tmp_path):
    r = invoke("run", task_path, "--no-llm", "--trace", str(tmp_path / "nope.json"))
    assert r.exit_code != 0 and "No trace at" in r.output


def test_a_changed_task_needs_a_new_trace(task_path):
    doc = json.loads(open(task_path).read())
    doc["instruction"] += " Be brief."
    doc["leading"] = {}
    write_json(task_path, doc)
    r = invoke("run", task_path, "--no-llm")
    assert r.exit_code != 0 and "different version of this task" in r.output
    assert invoke("run", task_path, "--no-llm", "--allow-mismatch").exit_code == 0


def test_compare_model_with_no_llm_is_refused(task_path):
    r = invoke("run", task_path, "--no-llm", "--compare-model", "any/model")
    assert r.exit_code != 0 and "drop --no-llm" in r.output


def test_measures_and_features(task_path, tmp_path):
    tp = str(tmp_path / "traces" / "coding.trace.json")
    r = invoke("measures", tp)
    assert r.exit_code == 0 and "blank_shift" in r.output and "Label changes" in r.output
    r = invoke("features", tp, "--no-labels")
    assert "machine-written" in r.output and "#7 agreement, no proposed label fetched" in r.output
    assert invoke("features", tp, "--item", "nope").exit_code != 0
