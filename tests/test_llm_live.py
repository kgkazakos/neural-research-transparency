"""Streaming and revise-by-asking, model mocked. TEMPLATE: LLM-paradigm tools only (see llm_live.py)."""

import json
import sys
import types

import pytest

from cpr_tool import llm, llm_live
from cpr_tool import ui_state as us
from cpr_tool.engine import analyze

REPORT = analyze({"goal": "Learn why admins quit", "method": "Interviews, TBD sessions"})
LINES = [json.dumps({"id": "goal", "text": "Learn why first-time admins abandon setup.", "rationale": "Names who.",
                     "score": 9}) + "\n",
         json.dumps({"id": "method", "text": "Run TBD interviews.", "rationale": "Keeps the method."}) + "\n"]


def events(chunks):
    return list(llm_live.stream_items(REPORT, "any/model", _chunks=iter(chunks)))


def test_items_arrive_in_order_even_when_lines_split_across_chunks():
    text = "".join(LINES)
    evs = events([text[:30], text[30:70], text[70:]])
    items = [e.item for e in evs if e.kind == "item"]
    assert [i.id for i in items] == ["goal", "method"] and evs[-1].kind == "done"
    assert items[0].origin == "model" and items[0].rationale == "Names who."
    assert not hasattr(items[0], "score")  # a model score is ignored


def test_progress_names_the_item_being_written():
    evs = events(['{"id": "goal", "te', 'xt": "x"}\n'])
    assert any(e.kind == "progress" and e.item_id == "goal" for e in evs)


def test_fences_prose_and_duplicates_are_ignored():
    evs = events(["```json\n", "Here you go:\n", LINES[0], LINES[0], "```\n"])
    assert [e.item.id for e in evs if e.kind == "item"] == ["goal"]


def test_single_json_reply_is_accepted_as_a_fallback():
    reply = json.dumps({"items": [json.loads(LINES[0]), json.loads(LINES[1])]}, indent=2)
    evs = events([reply])
    assert [e.item.id for e in evs if e.kind == "item"] == ["goal", "method"]


def test_unusable_reply_fails_with_a_reason():
    assert events(["no json here"])[-1].reason == "unusable reply"


def test_broken_stream_keeps_items_that_arrived():
    def chunks():
        yield LINES[0]
        raise ConnectionError("dropped")

    evs = events(chunks())
    assert [e.kind for e in evs if e.kind != "progress"] == ["item", "failed"]
    assert evs[-1].reason == "ConnectionError"


def fake_litellm(monkeypatch, chunks):
    def completion(**kw):
        assert kw["stream"] is True
        print("litellm banner")  # must never reach the caller's output
        return iter(chunks)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))


def chunk(text=None, finish=None):
    return {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}


def test_real_stream_path_silences_each_fetch_not_the_consumer(monkeypatch, capsys):
    fake_litellm(monkeypatch, [chunk(LINES[0]), chunk(LINES[1]), chunk(finish="stop")])
    for ev in llm_live.stream_items(REPORT, "any/model"):
        if ev.kind == "item":
            print(f"got {ev.item.id}")
    out = capsys.readouterr().out
    assert "got goal" in out and "got method" in out and "banner" not in out


def test_refusal_and_empty_reply_fail_with_reason(monkeypatch):
    fake_litellm(monkeypatch, [chunk(finish="refusal")])
    assert list(llm_live.stream_items(REPORT, "any/model"))[-1].reason == "no content: refused (refusal)"
    fake_litellm(monkeypatch, [chunk(finish="stop")])
    assert list(llm_live.stream_items(REPORT, "any/model"))[-1].reason == "no content: empty reply"


def test_report_from_stream_is_verified_by_the_engine():
    items = [e.item for e in events(LINES) if e.kind == "item"]
    out = llm_live.report_from_stream(REPORT, items, "any/model")
    assert out.model == "any/model" and [f.rule_id for f in out.findings] == ["PLACEHOLDER_TEXT"]
    assert REPORT.model is None and REPORT.items[0].origin == "human"  # the input report is untouched


def test_prompts_ask_for_a_rationale_not_deliberation():
    for prompt in (llm_live.build_stream_prompt(REPORT),
                   llm_live.build_revise_prompt(REPORT, REPORT.items[0], "shorter", [])):
        assert "rationale" in prompt
        assert "deliberat" not in prompt.lower() and "reasoning" not in prompt.lower()


# ----------------------------------------------------------------------------- revise by asking
METHOD = REPORT.items[1]


def test_propose_returns_text_and_rationale(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", lambda p, m: 'Sure: {"text": "Run six interviews.", "rationale": "Set a number."}')
    assert llm_live.propose(REPORT, METHOD, "fix the count", REPORT.findings) == ("Run six interviews.", "Set a number.")


@pytest.mark.parametrize("reply, reason", [
    (RuntimeError("down"), "RuntimeError"),
    (llm.ModelRefused("reasoning_extraction"), "no content: reasoning_extraction"),
    ("no json", "unusable reply"),
    ('{"text": ""}', "unusable reply"),
])
def test_proposal_failures_raise_model_unavailable(monkeypatch, reply, reason):
    def call(p, m):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm, "_call_model", call)
    with pytest.raises(llm_live.ModelUnavailable, match=reason):
        llm_live.propose(REPORT, METHOD, "x", [])


def test_proposal_has_findings_before_and_after_and_never_changes_the_item():
    p = llm_live.make_proposal(REPORT.items, "method", "Run six interviews.", "Set a number.", "fix the count",
                               "any/model", [])
    assert p.id == "P1" and p.status == "pending"
    assert [f.rule_id for f in p.findings_before] == ["PLACEHOLDER_TEXT"] and p.findings_after == []
    assert [k for k, _ in us.findings_delta(p.findings_before, p.findings_after)] == ["gone"]
    assert METHOD.text == "Interviews, TBD sessions"


def test_accept_records_a_model_revision_and_reject_leaves_undecided():
    p = llm_live.make_proposal(REPORT.items, "method", "Run six interviews.", "", "fix the count", "any/model", [])
    store, props = llm_live.accept_proposal({}, [p], p, METHOD, now="t")
    d = store["method"]
    assert (d.action, d.source, d.instruction, d.text, d.model) == ("revise", "model", "fix the count", "Run six interviews.", "any/model")
    assert us.provenance(store, METHOD) == "A" and props[0].status == "accepted"
    assert llm_live.pending(props, "method") is None
    props = llm_live.reject_proposal([p], p, now="t")
    assert props[0].status == "rejected" and llm_live.pending(props, "method") is None


def test_proposal_events_follow_the_friction_logger_fields():
    from test_io import EVENT_FIELDS

    p1 = llm_live.make_proposal(REPORT.items, "method", "Run six interviews.", "", "fix the count", "any/model", [])
    p2 = llm_live.make_proposal(REPORT.items, "goal", "Learn why.", "", "shorter", "any/model", [p1])
    _, props = llm_live.accept_proposal({}, [p1, p2], p1, METHOD, now="t")
    props = llm_live.reject_proposal(props, p2, now="u")
    p3 = llm_live.make_proposal(REPORT.items, "goal", "x", "", "y", "any/model", props)
    events = llm_live.proposal_events(REPORT, props + [p3])  # the pending one is not an event yet
    assert all(set(e) == EVENT_FIELDS for e in events)
    assert [(e["friction_type"], e["rationale"], e["event_id"]) for e in events] == [
        ("acceptance", "fix the count", "cpr-tool:proposal:P1"), ("rejection", "shorter", "cpr-tool:proposal:P2")]
