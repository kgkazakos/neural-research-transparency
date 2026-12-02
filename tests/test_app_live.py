"""AppTest checks for streaming and revise-by-asking, model mocked.

TEMPLATE: LLM-paradigm tools only (see llm_live.py).
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from cpr_tool import llm_live  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "cpr_tool" / "app.py")
LINES = [json.dumps({"id": k, "text": t, "rationale": "r"}) + "\n" for k, t in [
    ("goal", "Learn why first-time admins abandon setup."), ("method", "Run TBD interviews."),
    ("participants", "Recruit first-time admins."), ("title", "Admin setup study.")]]
REAL_STREAM = llm_live.stream_items


def html_text(at) -> str:
    return "\n".join(m.value for m in at.markdown if not m.value.lstrip().startswith("<style>"))


def streamed(monkeypatch, lines=LINES):
    monkeypatch.setattr(llm_live, "stream_items", lambda r, m=None: REAL_STREAM(r, m, _chunks=iter(lines)))


def start(monkeypatch):
    monkeypatch.setenv("CPR_LLM_MODEL", "none/none")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, key):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def test_streamed_items_lead_and_are_checked(monkeypatch):
    streamed(monkeypatch)
    at = start(monkeypatch)
    draft = next(iter(at.session_state["drafts"].values()))
    assert draft["status"] == "done" and [i.id for i in draft["items"]] == ["goal", "method", "participants", "title"]
    text = html_text(at)
    assert "Drafted by none/none" in text and "class='pv pv-M'" in text
    assert "class='flag sev-medium' tabindex='0'>TBD" in text  # the model's item is checked by the rules


def test_stop_keeps_arrived_items_as_incomplete(monkeypatch):
    def stopped_after_two(r, m=None):
        import streamlit as st
        for ev in REAL_STREAM(r, m, _chunks=iter(LINES[:2])):
            if ev.kind == "item":
                yield ev
        st.session_state.drafts[st.session_state.stream_key]["status"] = "stopped"  # what Stop's callback does
        st.rerun()

    monkeypatch.setattr(llm_live, "stream_items", stopped_after_two)
    at = start(monkeypatch)
    assert {"acc-goal", "acc-method"} <= {b.key for b in at.button} and "acc-title" not in {b.key for b in at.button}
    assert "Incomplete draft: stopped after 2 items" in html_text(at)


def test_interrupted_draft_is_kept_not_restarted(monkeypatch):
    streamed(monkeypatch)
    at = start(monkeypatch)
    d = next(iter(at.session_state["drafts"].values()))
    d["status"], d["items"] = "drafting", d["items"][:1]  # as if a click ended the run mid-stream
    monkeypatch.setattr(llm_live, "stream_items", lambda *a, **k: pytest.fail("restarted the model call"))
    at.run()
    assert "stopped after 1 item (interrupted)" in html_text(at)


def test_failed_stream_falls_back_to_the_rules_with_a_note(monkeypatch):
    streamed(monkeypatch, ["no json"])
    at = start(monkeypatch)
    assert any("Model unavailable" in i.value for i in at.info)
    assert "class='pv pv-Y'" in html_text(at)


def fake_propose(monkeypatch, text="Run six interviews."):
    monkeypatch.setattr(llm_live, "propose", lambda report, item, instruction, findings, model=None: (text, "Set a number."))


def submit_ask(at, item_id, text):
    at.text_input(key=f"askq-{item_id}").set_value(text)
    forms = [b for b in at.button if b.label == "Ask"]
    idx = [i.id for i in at.session_state["drafts"][next(iter(at.session_state["drafts"]))]["items"]].index(item_id)
    forms[idx].click().run()
    assert not at.exception, at.exception


def test_ask_shows_diff_and_before_after_then_accept(monkeypatch):
    streamed(monkeypatch)
    at = start(monkeypatch)
    fake_propose(monkeypatch)
    submit_ask(at, "method", "fix the count")
    text = html_text(at)
    assert "You asked: “fix the count”" in text and "<ins>" in text and "<del>" in text
    assert "<span class='k'>gone</span><span class='mono'>PLACEHOLDER_TEXT</span>" in text
    assert "method" not in at.session_state["store"]  # nothing changes until the researcher accepts
    click(at, "pacc-P1")
    d = at.session_state["store"]["method"]
    assert (d.action, d.source, d.instruction) == ("revise", "model", "fix the count")
    assert "class='pv pv-A'" in html_text(at)


def test_reject_proposal_leaves_item_undecided(monkeypatch):
    streamed(monkeypatch)
    at = start(monkeypatch)
    fake_propose(monkeypatch)
    submit_ask(at, "method", "fix the count")
    click(at, "prej-P1")
    assert "method" not in at.session_state["store"]
    assert at.session_state["proposals"][0].status == "rejected" and "acc-method" in {b.key for b in at.button}


def test_model_failure_on_ask_leaves_item_unchanged(monkeypatch):
    streamed(monkeypatch)
    at = start(monkeypatch)

    def down(*a, **k):
        raise llm_live.ModelUnavailable("no content: refused")

    monkeypatch.setattr(llm_live, "propose", down)
    submit_ask(at, "method", "fix the count")
    assert "No proposal: the model was unavailable (no content: refused)" in html_text(at)
    assert at.session_state["proposals"] == [] and "method" not in at.session_state["store"]


def test_only_stop_is_live_while_streaming(monkeypatch):
    def frozen(r, m=None):
        import streamlit as st
        yield from (ev for ev in REAL_STREAM(r, m, _chunks=iter(LINES[:1])) if ev.kind == "item")
        st.stop()  # freeze the run mid-stream, as the page looks while the model writes

    monkeypatch.setattr(llm_live, "stream_items", frozen)
    at = start(monkeypatch)
    assert not at.button(key="stop-draft").disabled
    assert at.get("button_group")[0].proto.disabled  # the mode switch
    assert at.get("popover")[0].proto.popover.disabled  # Settings: input and model
    assert "none/none is drafting" in html_text(at) and "class='item arrive'" in html_text(at)


def test_no_model_means_no_ask_boxes(monkeypatch):
    streamed(monkeypatch)
    at = start(monkeypatch)
    at.toggle(key="use_ai").set_value(False).run()
    assert not [t for t in at.text_input if (t.key or "").startswith("askq-")]
    assert "rev-method" in {b.key for b in at.button}
