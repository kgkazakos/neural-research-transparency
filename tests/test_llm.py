from neural_research_transparency import llm
from neural_research_transparency.engine import analyze


def test_default_model_used_when_none_given(monkeypatch):
    seen = {}

    def fake(prompt, model):
        seen["model"] = model
        return "note"

    monkeypatch.delenv("CPR_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm, "_call_model", fake)
    llm.enrich(analyze({"a": ""}))
    assert seen["model"] == llm.DEFAULT_MODEL


def test_model_failure_degrades_and_leaves_findings_untouched(monkeypatch):
    def boom(prompt, model):
        raise RuntimeError("backend down")

    monkeypatch.setattr(llm, "_call_model", boom)
    report = analyze({"a": "", "b": "x"})
    before = report.to_dict()
    assert llm.enrich(report, model="any/model") is None
    assert report.to_dict() == before


def test_enrichment_is_separate_from_findings(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", lambda p, m: "plain-language note")
    report = analyze({"a": ""})
    findings_before = list(report.findings)
    report.enrichment = llm.enrich(report, model="any/model")
    assert report.enrichment == "plain-language note"
    assert report.findings == findings_before


def test_model_precedence(monkeypatch):
    monkeypatch.setenv("CPR_LLM_MODEL", "env/model")
    assert llm.resolve_model("flag/model") == "flag/model"
    assert llm.resolve_model(None) == "env/model"
    monkeypatch.delenv("CPR_LLM_MODEL")
    assert llm.resolve_model(None) == llm.DEFAULT_MODEL


def test_refusal_raises_with_reason_and_enrich_degrades(monkeypatch):
    import sys
    import types

    reply = {"choices": [{"message": {"content": None, "refusal": "reasoning_extraction"}}]}
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=lambda **k: reply))
    try:
        llm._call_model("p", "any/model")
    except llm.ModelRefused as exc:
        assert "reasoning_extraction" in str(exc)
    else:
        raise AssertionError("expected ModelRefused")
    assert llm.enrich(analyze({"a": ""}), model="any/model") is None
