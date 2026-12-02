"""Streamlit pieces for LLM-paradigm tools: the streamed draft with Stop, and revise by asking.

TEMPLATE: LLM-paradigm tools only (see llm_live.py). app.py calls these from blocks marked
"TEMPLATE: LLM-only"; with those blocks and this file deleted, app.py runs on the rules alone.

Streaming in Streamlit: any widget click interrupts the running script, which ends the
stream. So every control except Stop is disabled while streaming, each item is saved to
session_state as it lands, and a draft still marked "drafting" at the start of a rerun is
treated as interrupted, never restarted.
"""

from __future__ import annotations

import hashlib
import html
import json
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import streamlit as st

from cpr_tool import llm, llm_live  # TEMPLATE: rename package
from cpr_tool import ui_state as us
from cpr_tool.engine import check_items
from cpr_tool.models import Item, Report

ss = st.session_state


def _esc(text) -> str:
    return html.escape(str(text or ""))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _key(raw: str, model: Optional[str]) -> str:
    return hashlib.sha1(f"{raw}|{llm.resolve_model(model)}".encode()).hexdigest()


def reset() -> None:
    """Called when the input or model changes."""
    ss.proposals, ss.ask, ss.ask_error = [], None, None


# ----------------------------------------------------------------------------- streaming
def needs_stream(raw: str, use_ai: bool, model: Optional[str]) -> bool:
    """True when the model should draft this input now (no draft for it yet)."""
    if not use_ai:
        return False
    try:
        if not isinstance(json.loads(raw), dict):
            return False
    except json.JSONDecodeError:
        return False
    return _key(raw, model) not in ss.get("drafts", {})


def on_stop() -> None:
    d = ss.get("drafts", {}).get(ss.get("stream_key"))
    if d and d["status"] == "drafting":
        d["status"] = "stopped"


def run_stream(report: Report, raw: str, model: Optional[str], item_html: Callable,
               show_status: Callable) -> None:
    """Draw items as the model writes them, checking each one as it lands, then rerun."""
    ss.setdefault("drafts", {})
    key = _key(raw, model)
    d = {"items": [], "status": "drafting", "note": "", "model": llm.resolve_model(model), "started": time.time()}
    ss.drafts[key] = d
    ss.stream_key = key
    st.button("Stop", key="stop-draft", on_click=on_stop, help="End the draft and keep the items that arrived.")
    st.markdown(f"<div class='muted'>{_esc(d['model'])} is drafting. Each item is checked by the rules as it "
                "arrives. Nothing is final until you decide.</div>", unsafe_allow_html=True)
    show_status("Waiting for the first item", live=True)
    area = st.container()
    for ev in llm_live.stream_items(report, model):
        if ev.kind == "progress":
            show_status(f"Drafting {ev.item_id}", live=True)
        elif ev.kind == "item":
            d["items"].append(ev.item)
            found = [f for f in check_items(d["items"]) if f.location == ev.item.id]
            area.markdown(f"<div class='item arrive'>{item_html(ev.item, found, 'M')}</div>", unsafe_allow_html=True)
        elif ev.kind == "failed":
            d["note"] = ev.reason
            break
    d["elapsed"] = round(time.time() - d["started"])
    d["status"] = "failed" if d["note"] else "done"
    st.rerun()


def lead(report: Report, raw: str, use_ai: bool, model: Optional[str], line: str) -> tuple[Report, bool, str]:
    """(report with the model's items leading, whether the researcher can ask, status line)."""
    if not use_ai:
        return report, False, line
    d = ss.get("drafts", {}).get(_key(raw, model))
    if d is None:
        return report, True, line
    if d["status"] == "drafting":
        # The previous run ended mid-stream without Stop (for example a page interaction): keep what arrived.
        d["status"], d["note"] = "stopped", d["note"] or "interrupted"
    n = len(d["items"])
    if not n:
        st.info(f"Model unavailable ({d['model']}, {d['note'] or 'no items arrived'}). "
                "Showing the --no-llm report: the rules alone.")
        return report, True, line
    out = llm_live.report_from_stream(report, d["items"], d["model"])
    count = f"{n} item{'s' if n != 1 else ''}"
    if d["status"] == "stopped":
        state = f"Incomplete draft: stopped after {count}" + (" (interrupted)" if d["note"] == "interrupted" else "")
    elif d["status"] == "failed":
        state = f"Incomplete draft: stream ended early ({d['note']})"
    else:
        state = f"Drafted by {d['model']} in {d.get('elapsed', 0)} s"
    return out, True, f"{state} · {count}, each checked by the rules"


# ----------------------------------------------------------------------------- revise by asking
def on_ask(item_id: str, field_key: str) -> None:
    text = (ss.get(field_key) or "").strip()
    if text:
        ss.ask, ss.ask_error = {"item_id": item_id, "instruction": text}, None


def on_accept(pid: str, item: Item) -> None:
    p = next(x for x in ss.proposals if x.id == pid)
    ss.store, ss.proposals = llm_live.accept_proposal(ss.store, ss.proposals, p, item, now=_now())


def on_reject(pid: str) -> None:
    p = next(x for x in ss.proposals if x.id == pid)
    ss.proposals = llm_live.reject_proposal(ss.proposals, p, now=_now())


def handle_ask(report: Report, items: list[Item], model: Optional[str], show_status: Callable) -> None:
    """Send a pending instruction in the script run, so the status line can say what is happening."""
    if not ss.get("ask"):
        return
    ask, ss.ask = ss.ask, None
    mid = llm.resolve_model(model)
    shown = [us.shown(ss.store, i) for i in items]
    cur = next(i for i in shown if i.id == ask["item_id"])
    show_status(f"Asking {mid} to revise {cur.id}: {ask['instruction']}", live=True)
    try:
        found = [f for f in check_items(shown) if f.location == cur.id]
        text, why = llm_live.propose(report, cur, ask["instruction"], found, model)
        ss.proposals = ss.proposals + [llm_live.make_proposal(shown, cur.id, text, why, ask["instruction"], mid,
                                                              ss.proposals, now=_now())]
    except llm_live.ModelUnavailable as exc:
        ss.ask_error = (cur.id, f"No proposal: the model was unavailable ({exc}). "
                                "The item is unchanged; you can still revise it by hand.")
    st.rerun()


def _diff_html(a: str, b: str) -> str:
    return "".join(f"<ins>{_esc(t)}</ins>" if op == "ins" else f"<del>{_esc(t)}</del>" if op == "del" else _esc(t)
                   for op, t in us.word_diff(a, b))


def _delta_html(before, after) -> str:
    rows = us.findings_delta(before, after)
    if not rows:
        return "<div class='delta muted'>No findings before or after.</div>"
    word = {"gone": "gone", "new": "new", "kept": "still"}
    return "".join(f"<div class='delta'><span class='k'>{word[k]}</span><span class='mono'>{_esc(f.rule_id)}</span> "
                   f"<span class='muted'>{f.severity}</span> {_esc(f.message)}</div>" for k, f in rows)


def ask_or_proposal(item: Item, shown_item: Item) -> None:
    """Under an item: the pending proposal with its diff and the rules before and after, or the ask box."""
    p = llm_live.pending(ss.get("proposals", []), item.id)
    if p:
        st.markdown(
            f"<div class='proposal arrive'><div class='eyebrow'>Proposed revision · <span class='mono'>"
            f"{_esc(p.model)}</span></div><div class='muted'>You asked: “{_esc(p.instruction)}”</div>"
            + (f"<div class='why'>{_esc(p.rationale)}</div>" if p.rationale else "")
            + f"<div class='diff'>{_diff_html(shown_item.text, p.text)}</div>"
            + "<div class='eyebrow'>Checked by the rules, before and after</div>"
            + _delta_html(p.findings_before, p.findings_after) + "</div>", unsafe_allow_html=True)
        c1, c2, _ = st.columns([1.3, 1.2, 4], gap="small")
        c1.button("Accept proposal", type="primary", key=f"pacc-{p.id}", on_click=on_accept, args=(p.id, item))
        c2.button("Reject proposal", key=f"prej-{p.id}", on_click=on_reject, args=(p.id,),
                  help="Discards the proposal. The item stays as it was, and stays undecided if it was.")
        return
    fk = f"askq-{item.id}"
    with st.form(key=f"askf-{item.id}", clear_on_submit=True, border=False, enter_to_submit=True):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom", gap="small")
        c1.text_input("Ask the model to revise this item", key=fk, placeholder="For example: make it shorter")
        c2.form_submit_button("Ask", on_click=on_ask, args=(item.id, fk))
    err = ss.get("ask_error")
    if err and err[0] == item.id:
        st.markdown(f"<div class='muted'>{_esc(err[1])}</div>", unsafe_allow_html=True)
