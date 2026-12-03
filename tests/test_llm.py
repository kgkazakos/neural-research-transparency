"""Model layer, model mocked. Errors are never swallowed; effort is explicit; no sampling params."""

import sys
import types

import pytest

from neural_research_transparency import llm
from neural_research_transparency.engine import analyze as _analyze

from helpers import item, probe, task, trace, watch


def analyze(_ignored=None):
    """A report with findings of several kinds, from a fixture trace."""
    return _analyze(task(), trace([item("q1", margin=0.1, blank=probe(shift=0.0), watch=[watch(ablation_shift=0.4)]),
                                   item("q2")]))


def fake_litellm(monkeypatch, reply=None, reasoning=True, seen=None, raises=None):
    def completion(**kw):
        if seen is not None:
            seen.update(kw)
        if raises is not None:
            raise raises
        return reply

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: reasoning))


def ok_reply(text="plain-language note", reasoning_tokens=30):
    return {"choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 80,
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}


def test_default_model_and_effort_used_when_none_given(monkeypatch):
    seen = {}
    monkeypatch.delenv("CPR_LLM_MODEL", raising=False)
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    monkeypatch.setattr(llm, "_call_model", lambda p, m, e, t=None: (seen.update(model=m, effort=e), ("note", {}, e))[1])
    llm.enrich(analyze())
    assert seen == {"model": llm.DEFAULT_MODEL, "effort": "medium"}


def test_model_precedence(monkeypatch):
    monkeypatch.setenv("CPR_LLM_MODEL", "env/model")
    assert llm.resolve_model("flag/model") == "flag/model"
    assert llm.resolve_model(None) == "env/model"
    monkeypatch.delenv("CPR_LLM_MODEL")
    assert llm.resolve_model(None) == llm.DEFAULT_MODEL


def test_effort_precedence_and_validation(monkeypatch):
    monkeypatch.setenv("CPR_LLM_EFFORT", "low")
    assert llm.resolve_effort("max") == "max"
    assert llm.resolve_effort(None) == "low"
    monkeypatch.delenv("CPR_LLM_EFFORT")
    assert llm.resolve_effort(None) == llm.DEFAULT_EFFORT == "medium"
    monkeypatch.setenv("CPR_LLM_EFFORT", "extreme")
    with pytest.raises(ValueError, match="CPR_LLM_EFFORT"):
        llm.resolve_effort(None)


def test_effort_sent_to_reasoning_models_with_room_and_no_sampling_params(monkeypatch):
    seen = {}
    fake_litellm(monkeypatch, ok_reply(), seen=seen)
    out = llm.enrich(analyze(), model="anthropic/claude-opus-5-5", effort="medium")
    assert seen["reasoning_effort"] == "medium"
    assert seen["max_tokens"] >= 32000  # thinking counts against max_tokens on Anthropic
    assert not {"temperature", "top_p", "top_k"} & set(seen)
    assert out.effort == "medium"


def test_no_effort_sent_to_models_that_cannot_reason(monkeypatch):
    seen = {}
    fake_litellm(monkeypatch, ok_reply(), reasoning=False, seen=seen)
    out = llm.enrich(analyze(), model="ollama/llama3.1", effort="high")
    assert "reasoning_effort" not in seen and out.effort is None


def test_usage_and_effort_reach_the_export(monkeypatch):
    from neural_research_transparency.io import to_export

    fake_litellm(monkeypatch, ok_reply(reasoning_tokens=30))
    out = llm.enrich(analyze(), model="any/model", effort="high")
    report = to_export(out)["report"]
    assert report["effort"] == "high" and report["model"] == "any/model"
    assert report["usage"] == {"calls": 1, "input_tokens": 12, "output_tokens": 80, "reasoning_tokens": 30}
    assert report["model_note"] is None


def test_enrichment_is_separate_from_findings_and_input_is_not_mutated(monkeypatch):
    fake_litellm(monkeypatch, ok_reply())
    report = analyze()
    before = report.to_dict()
    out = llm.enrich(report, model="any/model")
    assert out.enrichment == "plain-language note" and out.findings == report.findings
    assert report.to_dict() == before


def test_model_failure_is_not_swallowed_and_report_otherwise_equals_no_llm(monkeypatch):
    fake_litellm(monkeypatch, raises=RuntimeError("backend down: bad key sk-abcdefghijklmnop"))
    report = analyze()
    out = llm.enrich(report, model="any/model")
    assert out.model_note == "model call failed (any/model): RuntimeError: backend down: bad key [redacted]"
    no_llm = report.to_dict()
    got = out.to_dict()
    got["model_note"] = None
    assert got == no_llm


def test_note_is_one_line_and_at_most_1000_characters(monkeypatch):
    fake_litellm(monkeypatch, raises=ValueError("line one\nline two " + "x" * 1600 + " AIza" + "B" * 30))
    note = llm.enrich(analyze(), model="m").model_note
    assert "\n" not in note and "line one line two" in note
    assert len(note) <= len("model call failed (m): ValueError: ") + 1000


def test_refusal_raises_with_reason_and_enrich_shows_it(monkeypatch):
    reply = {"choices": [{"message": {"content": None, "refusal": "reasoning_extraction"}}]}
    fake_litellm(monkeypatch, reply)
    with pytest.raises(llm.ModelRefused, match="reasoning_extraction"):
        llm._call_model("p", "any/model", "high")
    out = llm.enrich(analyze(), model="any/model")
    assert out.enrichment is None
    assert out.model_note == "model returned no content (any/model): reasoning_extraction"


def test_unknown_model_id_leaves_stdout_clean(capsys):
    # Real litellm, no network: supports_reasoning only reads litellm's local model map.
    pytest.importorskip("litellm")
    assert llm._reasoning_kwargs("nosuchprovider/nosuchmodel", "high") == {}
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_supports_reasoning_banner_is_silenced(monkeypatch, capsys):
    def noisy(model):
        print("Provider List: https://docs.litellm.ai/docs/providers")
        raise ValueError("unknown model")

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(supports_reasoning=noisy))
    assert llm._reasoning_kwargs("x/y", "high") == {}
    assert capsys.readouterr().out == ""


# Hard wall-clock limit per model call -------------------------------------------------------
def slow_litellm(monkeypatch, seconds=5.0, seen=None):
    import time

    def completion(**kw):
        if seen is not None:
            seen.update(kw)
        time.sleep(seconds)
        return ok_reply()

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: True))


def test_timeout_precedence_and_validation(monkeypatch):
    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    assert llm.resolve_timeout(None) == llm.DEFAULT_TIMEOUT == 300
    monkeypatch.setenv("CPR_LLM_TIMEOUT", "45")
    assert llm.resolve_timeout(None) == 45 and llm.resolve_timeout(10) == 10
    for bad in ("soon", "0", "-3"):
        monkeypatch.setenv("CPR_LLM_TIMEOUT", bad)
        with pytest.raises(ValueError):
            llm.resolve_timeout(None)


def test_stalled_call_is_cut_at_the_wall_clock_and_the_rule_result_stands(monkeypatch):
    import time

    seen = {}
    slow_litellm(monkeypatch, seconds=5.0, seen=seen)
    report = analyze()
    t0 = time.monotonic()
    out = llm.enrich(report, model="m", timeout=0.3)
    assert time.monotonic() - t0 < 2
    assert out.model_note.startswith("model call failed (m): CallTimeout: no reply within 0.3 s")
    assert seen["timeout"] == 0.3  # litellm's own read timeout is set too
    got = out.to_dict()
    got["model_note"] = None
    assert got == report.to_dict()


def test_time_limit_works_off_the_main_thread(monkeypatch):
    # Streamlit runs the script in a worker thread, where signal-based limits cannot work.
    import threading

    slow_litellm(monkeypatch, seconds=5.0)
    box = {}
    t = threading.Thread(target=lambda: box.update(out=llm.enrich(analyze(), model="m", timeout=0.3)))
    t.start()
    t.join(3)
    assert not t.is_alive() and "CallTimeout" in box["out"].model_note


def test_cli_timeout_flag(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from neural_research_transparency.cli import main

    slow_litellm(monkeypatch, seconds=5.0)
    from neural_research_transparency.io import trace_to_dict, write_json

    from helpers import TASK_DOC

    write_json(tmp_path / "t.json", TASK_DOC)
    write_json(tmp_path / "traces" / "t.trace.json", trace_to_dict(trace([item("q1"), item("q2")])))
    res = CliRunner().invoke(main, ["run", str(tmp_path / "t.json"), "--model", "m", "--timeout", "0.3",
                                    "--format", "json"])
    assert res.exit_code == 0
    assert "CallTimeout: no reply within 0.3 s" in res.stdout


def test_note_prompt_carries_findings_guardrails_and_the_boundaries():
    p = llm.build_prompt(analyze())
    assert "INSTRUCTION_LED on q1" in p and "Guardrails:" in p
    assert "not the researcher's model" in p and "proposed labels" in p
    assert "invent no numbers" in p and "correct" in p
    assert "deliberation" not in p and "reasoning" not in p
