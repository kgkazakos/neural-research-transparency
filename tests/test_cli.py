import json
from pathlib import Path

from click.testing import CliRunner

from neural_research_transparency.cli import main
from neural_research_transparency.models import AI_PARADIGM, EXPORT_SCHEMA

EXAMPLE = str(Path(__file__).resolve().parent.parent / "examples" / "sample.json")


def test_paradigm_command():
    r = CliRunner().invoke(main, ["paradigm"])
    assert r.exit_code == 0
    assert AI_PARADIGM in r.output


def test_run_no_llm_json_is_valid_and_versioned():
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--no-llm", "--format", "json"])
    assert r.exit_code == 0
    payload = json.loads(r.output)
    assert payload["schema"] == EXPORT_SCHEMA
    assert payload["report"]["enrichment"] is None
    assert "_cpr_synthetic" not in payload  # skeleton produces no synthetic data


def test_export_to_file(tmp_path):
    out = tmp_path / "out.json"
    r = CliRunner().invoke(main, ["export", EXAMPLE, "--no-llm", "-o", str(out)])
    assert r.exit_code == 0
    assert json.loads(out.read_text())["schema"] == EXPORT_SCHEMA


def test_run_no_llm_records_no_effort_or_usage():
    payload = json.loads(CliRunner().invoke(main, ["run", EXAMPLE, "--no-llm", "--format", "json"]).output)
    assert payload["report"]["effort"] is None and payload["report"]["usage"] is None
    assert payload["report"]["model_note"] is None


def test_effort_flag_reaches_the_model_layer(monkeypatch):
    from neural_research_transparency import llm

    seen = {}
    monkeypatch.setattr(llm, "_call_model", lambda p, m, e, t=None: (seen.update(effort=e), ("note", {}, e))[1])
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--model", "any/model", "--effort", "low", "--format", "json"])
    assert r.exit_code == 0 and seen["effort"] == "low"
    assert json.loads(r.output)["report"]["effort"] == "low"


def test_effort_flag_rejects_unknown_values():
    r = CliRunner().invoke(main, ["run", EXAMPLE, "--effort", "extreme"])
    assert r.exit_code != 0


def test_model_failure_note_is_printed_to_stderr_and_kept_in_the_output(monkeypatch):
    from neural_research_transparency import llm

    def boom(p, m, e, t=None):
        raise ConnectionError("provider down")

    monkeypatch.setattr(llm, "_call_model", boom)
    try:
        runner = CliRunner(mix_stderr=False)  # click 8.1
    except TypeError:
        runner = CliRunner()  # click 8.2 keeps stderr separate
    r = runner.invoke(main, ["run", EXAMPLE, "--model", "any/model", "--format", "json"])
    note = "model call failed (any/model): ConnectionError: provider down"
    assert r.exit_code == 0
    assert f"Note: {note}" in r.stderr
    assert json.loads(r.stdout)["report"]["model_note"] == note
