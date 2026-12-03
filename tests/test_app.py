"""Streamlit AppTest checks for the Review and Export modes. Skipped without the ui extra."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "neural_research_transparency" / "app.py")


def start(monkeypatch, **params):
    monkeypatch.setenv("CPR_LLM_MODEL", "none/none")  # any model call fails fast
    monkeypatch.setenv("NRT_NO_LABELS", "1")  # no network: indices and links only
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["no_llm"] = "1"
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def html_text(at) -> str:
    return "\n".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def click(at, key):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def guardrail_ids(at):
    return [k[len("acc-"):] for k in (b.key for b in at.button) if k and k.startswith("acc-")]


def test_opens_on_the_coding_example_with_caveat_guardrails_and_items(monkeypatch):
    at = start(monkeypatch)
    text = html_text(at)
    assert "not on the model you use for the research step" in text and "provisional" in text
    assert "<h4 class='sec'>Guardrails</h4>" in text and "<h4 class='sec'>Items</h4>" in text
    assert "<span class='iid'>q1</span>" in text and "shadow label" in text and "attribution (approx.)" in text
    assert "class='pv pv-S'" in text  # guardrails are tool-written
    assert f"0 of {len(guardrail_ids(at))} decided" in text
    assert not at.sidebar.children
    assert at.get("popover") and at.selectbox(key="preset")


def test_findings_are_inline_with_severity_as_text(monkeypatch):
    at = start(monkeypatch)
    text = html_text(at)
    if "class='flag sev-" not in text:
        pytest.skip("no finding fired on the default example at these thresholds")
    assert "<span class='rid'>" in text and any(f" · {s}</span>" in text for s in ("high", "medium", "low"))


def test_accept_reject_and_mark_undecided(monkeypatch):
    at = start(monkeypatch)
    ids = guardrail_ids(at)
    if len(ids) < 2:
        pytest.skip("needs two guardrails on the default example")
    click(at, f"acc-{ids[0]}")
    click(at, f"rej-{ids[1]}")
    assert at.session_state["store"][ids[0]].action == "accept"
    click(at, f"clr-{ids[1]}")
    assert ids[1] not in at.session_state["store"]


def test_revise_by_hand_marks_provenance(monkeypatch):
    at = start(monkeypatch)
    ids = guardrail_ids(at)
    if not ids:
        pytest.skip("no guardrail on the default example")
    click(at, f"rev-{ids[0]}")
    at.text_area(key=f"edit-{ids[0]}").set_value("Mask names, then compare blanked items.")
    click(at, f"save-{ids[0]}")
    d = at.session_state["store"][ids[0]]
    assert (d.action, d.source, d.text) == ("revise", "researcher", "Mask names, then compare blanked items.")
    assert "class='pv pv-R'" in html_text(at)


def test_thresholds_are_live(monkeypatch):
    at = start(monkeypatch)
    before = len(guardrail_ids(at))
    for k in ("probe_shift", "blank_confirm_shift", "ablation_shift"):
        at.number_input(key=f"th-{k}").set_value(1.0)
    at.number_input(key="th-low_margin").set_value(0.0)
    at.number_input(key="th-sae_fve").set_value(0.0)
    at.run()
    assert len(guardrail_ids(at)) <= before


def test_export_shows_only_decided_guardrails(monkeypatch):
    at = start(monkeypatch, mode="export")
    assert "Nothing decided yet" in html_text(at)
    at = start(monkeypatch)
    ids = guardrail_ids(at)
    if not ids:
        pytest.skip("no guardrail on the default example")
    click(at, f"acc-{ids[0]}")
    at.session_state["mode"] = "Export"
    at.run()
    assert "The export records 1 decision (1 accepted, 0 revised, 0 rejected)" in html_text(at)
    assert at.get("download_button")


def test_model_note_is_additive(monkeypatch):
    at = start(monkeypatch)
    at.toggle(key="use_ai").set_value(True).run()
    if "enrich" not in {b.key for b in at.button}:
        pytest.skip("this tool's model drafts the items; the note is for non-LLM tools")
    from neural_research_transparency import llm

    monkeypatch.setattr(llm, "_call_model", lambda p, m, e, t=None: ("A plain-language note.", {}, e))
    click(at, "enrich")
    assert "Model note · additive, not a computed value" in html_text(at)
    assert at.session_state["store"] == {}


def test_effort_picker_defaults_to_medium(monkeypatch):
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    at = start(monkeypatch)
    picker = at.selectbox(key="effort")
    assert picker.value == "medium" and list(picker.options) == ["low", "medium", "high", "xhigh", "max"]


def test_model_note_names_the_error_when_the_call_fails(monkeypatch):
    at = start(monkeypatch)
    at.toggle(key="use_ai").set_value(True).run()
    if "enrich" not in {b.key for b in at.button}:
        pytest.skip("this tool's model drafts the items; the note is for non-LLM tools")
    from neural_research_transparency import llm

    def boom(p, m, e, t=None):
        raise ConnectionError("provider down")

    monkeypatch.setattr(llm, "_call_model", boom)
    click(at, "enrich")
    assert "model call failed (none/none): ConnectionError: provider down" in html_text(at)
