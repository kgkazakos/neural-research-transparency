"""Streamlit AppTest checks for the Review and Export modes. Skipped without the ui extra."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "neural_research_transparency" / "app.py")


def start(monkeypatch, **params):
    monkeypatch.setenv("CPR_LLM_MODEL", "none/none")  # any model call fails fast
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


def test_opens_on_the_sample_with_findings_inline_and_no_sidebar(monkeypatch):
    at = start(monkeypatch)
    text = html_text(at)
    assert "0 of 4 decided" in text
    assert "class='flag sev-medium' tabindex='0'>TBD" in text  # the phrase, not the whole item
    assert "<span class='rid'>PLACEHOLDER_TEXT · medium</span>" in text  # severity as text
    assert "class='pv pv-Y'" in text and "revised by the model at your instruction" in text
    assert not at.sidebar.children
    assert at.get("popover") and at.selectbox(key="preset")  # input and model live in the Settings popover


def test_accept_reject_and_mark_undecided(monkeypatch):
    at = start(monkeypatch)
    click(at, "acc-goal")
    click(at, "rej-title")
    assert at.session_state["store"]["goal"].action == "accept"
    assert "2 of 4 decided" in html_text(at)
    click(at, "clr-title")
    assert "title" not in at.session_state["store"]
    assert "rej-title" in {b.key for b in at.button}


def test_revise_by_hand_rechecks_and_marks_provenance(monkeypatch):
    at = start(monkeypatch)
    click(at, "rev-method")
    at.text_area(key="edit-method").set_value("Semi-structured interviews, six sessions")
    click(at, "save-method")
    d = at.session_state["store"]["method"]
    assert (d.action, d.source, d.text) == ("revise", "researcher", "Semi-structured interviews, six sessions")
    text = html_text(at)
    assert "class='pv pv-R'" in text and "PLACEHOLDER_TEXT" not in text  # the revision is checked again


def test_export_shows_only_decided_items(monkeypatch):
    at = start(monkeypatch, mode="export")
    assert "Nothing decided yet" in html_text(at)
    at = start(monkeypatch)
    click(at, "acc-goal")
    click(at, "rej-title")
    at.session_state["mode"] = "Export"
    at.run()
    text = html_text(at)
    assert "Understand why first-time admins" in text and "<span class='iid'>title</span>" not in text
    assert "The export records 2 decisions (1 accepted, 0 revised, 1 rejected)" in text  # rejections too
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
