"""Streamlit UI. Run: streamlit run cpr_tool/app.py

Review: each item with its findings inline and a provenance mark. The researcher accepts,
revises or rejects it; nothing is final until they decide.
Export: the decided items and the versioned export.
TEMPLATE: describe the tool's two modes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

# Streamlit runs this file as a script, so relative imports break. Use the repo root + absolute import.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cpr_tool import __version__, llm  # noqa: E402  TEMPLATE: rename package (litellm loads lazily)
from cpr_tool import ui_state as us  # noqa: E402
from cpr_tool.engine import analyze, check_items, rule_span  # noqa: E402
from cpr_tool.io import to_export  # noqa: E402
from cpr_tool.models import AI_PARADIGM, AI_PARADIGM_RATIONALE, TOOL_NAME  # noqa: E402
# TEMPLATE: LLM-only begin
from cpr_tool import app_live, llm_live  # noqa: E402
# TEMPLATE: LLM-only end

EXAMPLES_DIR = _ROOT / "examples"
EXAMPLES = sorted(p.name for p in EXAMPLES_DIR.glob("*.json"))
DEFAULT_EXAMPLE = "sample.json"  # TEMPLATE: the example the app opens on
# litellm ids. Check them against litellm's model list; each needs its provider key in the environment.
MODEL_PRESETS = {
    "Anthropic · Claude Sonnet 5.5": "anthropic/claude-sonnet-5-5",  # TEMPLATE: mark the tool's default
    "Anthropic · Claude Opus 5.5": "anthropic/claude-opus-5-5",
    "OpenAI · GPT-5.5": "openai/gpt-5.5",
    "Google · Gemini 3.5 Flash": "gemini/gemini-3.5-flash",
    "Local · Ollama llama3.1": "ollama/llama3.1",
    "Other (type a litellm id)": None,
}
MODES = ["Review", "Export"]  # TEMPLATE: name the modes for the tool's flow
SEV_MARK = {"high": "!!", "medium": "!", "low": ""}
ss = st.session_state


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def esc(text) -> str:
    return html.escape(str(text or ""))


st.set_page_config(page_title=TOOL_NAME, layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    "<style>\n@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,300;9..40,400;"
    "9..40,500;9..40,600&family=DM+Mono&display=swap');\n" + us.theme_css() + """
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], .stDeployButton { display: none !important; }
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1100px; }
.stMarkdown p, .stMarkdown li { font-weight: 400; color: var(--body); }
.mono, code { font-family: 'DM Mono', monospace; font-size: 0.86em; }
.brand { font-weight: 500; font-size: 1.02rem; color: var(--text); }
.brand .mono { color: var(--muted); font-weight: 400; margin-left: 6px; }
.progress { font-family: 'DM Mono', monospace; font-size: 0.85rem; color: var(--muted); text-align: right; }
.status { font-size: 0.88rem; color: var(--muted); min-height: 1.4rem; margin: 0.2rem 0 0.4rem 0; }
.status .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
  margin-right: 8px; vertical-align: 1px; animation: breathe 1.4s ease-in-out infinite; }
.muted { color: var(--muted); font-size: 0.88rem; }
.eyebrow { color: var(--muted); font-size: 0.8rem; letter-spacing: 0.03em; text-transform: uppercase; margin-bottom: 2px; }
.item { padding: 0.9rem 0 0.3rem 0; border-top: 1px solid var(--rule); line-height: 1.65; color: var(--text); }
.item .iid { font-family: 'DM Mono', monospace; font-size: 0.8rem; color: var(--muted); margin-right: 0.5rem; }
.item .why { color: var(--body); font-size: 0.9rem; margin-top: 0.3rem; }
.empty { color: var(--muted); font-style: italic; }
.decided { color: var(--body); font-size: 0.92rem; }
.decided .mark { color: var(--accent-text); font-weight: 600; margin-right: 6px; }
/* provenance: a thin margin bar with a letter, so it never relies on colour alone */
.pvrow { display: grid; grid-template-columns: 1.7rem 1fr; column-gap: 0.4rem; align-items: start; }
.pv { font-family: 'DM Mono', monospace; font-size: 0.68rem; line-height: 1; color: var(--muted);
  border-left: 2px solid var(--rule); padding: 0.25rem 0 0.25rem 0.35rem; margin-top: 0.3rem; }
.pv-M { border-color: var(--muted); } .pv-S { border-color: var(--rule); } .pv-Y { border-color: var(--body); }
.pv-R { border-color: var(--body); color: var(--body); } .pv-A { border-color: var(--accent); color: var(--accent-text); }
.legend { font-size: 0.76rem; color: var(--muted); line-height: 1.7; margin-top: 1.2rem; }
.legend .li { display: inline-block; white-space: nowrap; margin-right: 1rem; }
.legend .pv { display: inline-block; margin: 0 0.4rem 0 0; padding: 0.1rem 0 0.1rem 0.3rem; }
/* inline findings: underline style and a text marker carry severity, colour only reinforces it */
.flag { position: relative; text-decoration-line: underline; text-underline-offset: 4px; text-decoration-thickness: 1.5px;
  cursor: help; outline: none; border-radius: 2px; }
.flag:focus-visible { box-shadow: 0 0 0 2px var(--accent); }
.flag.sev-high { text-decoration-style: solid; text-decoration-color: var(--high); }
.flag.sev-medium { text-decoration-style: dashed; text-decoration-color: var(--medium); }
.flag.sev-low { text-decoration-style: dotted; text-decoration-color: var(--low); }
.flag .mk { font-family: 'DM Mono', monospace; font-size: 0.7rem; vertical-align: super; margin-left: 1px; }
.flag.sev-high .mk { color: var(--high); } .flag.sev-medium .mk { color: var(--medium); }
.flag .tip { position: absolute; left: 0; top: calc(100% + 6px); z-index: 20; width: max-content; max-width: 26rem;
  background: var(--tip); color: var(--tip-text); font-size: 0.8rem; line-height: 1.45; padding: 0.45rem 0.6rem;
  border-radius: 6px; text-decoration: none; font-weight: 400; white-space: normal;
  clip-path: inset(50%); opacity: 0; transition: opacity 120ms ease; pointer-events: none; }
.flag:hover .tip, .flag:focus .tip, .flag:focus-within .tip { clip-path: none; opacity: 1; }
.tip .rid { font-family: 'DM Mono', monospace; font-size: 0.76rem; display: block; margin-bottom: 2px; }
/* proposal and diff */
.proposal { border-left: 2px solid var(--accent); padding: 0.2rem 0 0.2rem 1rem; margin: 0.6rem 0; }
.proposal .why { color: var(--body); font-size: 0.93rem; margin: 0.3rem 0 0.6rem 0; }
.diff { line-height: 1.6; margin: 0.3rem 0 0.6rem 0; }
ins { text-decoration: none; background: var(--ins); color: var(--ins-text); border-radius: 3px; padding: 0 1px; }
del { background: var(--del); color: var(--del-text); border-radius: 3px; padding: 0 1px; }
.delta { font-size: 0.85rem; color: var(--body); margin: 0.15rem 0; }
.delta .k { font-family: 'DM Mono', monospace; font-size: 0.74rem; display: inline-block; min-width: 3.2rem; color: var(--muted); }
/* motion: only on arrival, and never with reduced motion */
.arrive { animation: arrive 220ms ease-out both; }
@keyframes arrive { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@keyframes breathe { 0%, 100% { opacity: 0.35; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .arrive, .status .dot { animation: none; } .flag .tip { transition: none; } }
</style>""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- render helpers
def flagged_html(text: str, findings) -> str:
    """Text with each finding underlined in place; hover, focus or tap shows rule id, severity and message."""
    out = []
    for piece, cover in us.flag_segments(text, findings, rule_span):
        shown = esc(piece) if piece else "<span class='empty'>(empty)</span>"
        if not cover:
            out.append(shown)
            continue
        worst = cover[0].severity
        tips = "".join(f"<span class='rid'>{esc(f.rule_id)} · {f.severity}</span>{esc(f.message)}<br/>" for f in cover)
        mark = f"<span class='mk' aria-hidden='true'>{SEV_MARK[worst]}</span>" if SEV_MARK[worst] else ""
        out.append(f"<span class='flag sev-{worst}' tabindex='0'>{shown}{mark}"
                   f"<span class='tip' role='tooltip'>{tips}</span></span>")
    return "".join(out)


def pv_html(code: str) -> str:
    return f"<span class='pv pv-{code}' title='{esc(us.PROVENANCE_LEGEND[code])}'>{code}</span>"


def item_html(item, findings, code: str) -> str:
    """One item: provenance mark, id, text with findings inline, and the model's rationale if any."""
    why = f"<div class='why'>{esc(item.rationale)}</div>" if item.rationale else ""
    return (f"<div class='pvrow'>{pv_html(code)}<div><span class='iid'>{esc(item.id)}</span>"
            f"{flagged_html(item.text, findings)}{why}</div></div>")


def legend_html() -> str:
    return "<div class='legend'>" + "".join(f"<span class='li'>{pv_html(c)}{esc(w)}</span>"
                                            for c, w in us.PROVENANCE_LEGEND.items()) + "</div>"


# ----------------------------------------------------------------------------- top bar + settings
qp = st.query_params
if "mode" not in ss:
    ss["mode"] = "Export" if qp.get("mode", "").lower() == "export" else "Review"
_wanted = qp.get("example", DEFAULT_EXAMPLE)
_first = _wanted if _wanted in EXAMPLES else (DEFAULT_EXAMPLE if DEFAULT_EXAMPLE in EXAMPLES else EXAMPLES[0])
_use_ai_default = qp.get("no_llm", "").lower() not in ("1", "true")  # ?no_llm=1 opens on the rules alone
_labels = list(MODEL_PRESETS)
_start = next((i for i, k in enumerate(_labels) if MODEL_PRESETS[k] == llm.resolve_model(None)), len(_labels) - 1)

# Known before the top bar renders, so its controls can be disabled while the model streams.
streaming = False
# TEMPLATE: LLM-only begin
_raw = (ss.get("paste") or "").strip() or (EXAMPLES_DIR / ss.get("example", _first)).read_text(encoding="utf-8")
_model = MODEL_PRESETS.get(ss.get("preset", _labels[_start])) or (ss.get("custom_model") or "").strip() or None
streaming = app_live.needs_stream(_raw, ss.get("use_ai", _use_ai_default), _model)
# TEMPLATE: LLM-only end

bar_brand, bar_mode, bar_progress, bar_settings = st.columns([2.4, 2.2, 1.6, 0.9], vertical_alignment="center")
with bar_brand:
    st.markdown(f"<div class='brand'>{TOOL_NAME}<span class='mono'>v{__version__}</span></div>", unsafe_allow_html=True)
with bar_mode:
    st.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed", disabled=streaming)
mode = ss.get("mode") or MODES[0]
settings = bar_settings.popover("Settings", disabled=streaming)
with settings:
    st.markdown("**Input**")
    example = st.selectbox("Example", EXAMPLES, index=EXAMPLES.index(_first), key="example")
    pasted = st.text_area("Or paste an input (JSON)", key="paste", height=120, placeholder='{"field": "..."}')
    st.markdown("**Model**")
    use_ai = st.toggle("Use the model", value=_use_ai_default, key="use_ai",
                       help="Off is the --no-llm report: the rules alone.")
    preset = st.selectbox("Preset", _labels, index=_start, key="preset", disabled=not use_ai)
    custom = st.text_input("litellm model id", value="" if MODEL_PRESETS[preset] else llm.resolve_model(None),
                           key="custom_model", placeholder="provider/model",
                           disabled=not use_ai or MODEL_PRESETS[preset] is not None)
    model = MODEL_PRESETS[preset] or custom.strip() or None
    st.caption(f"Using `{llm.resolve_model(model)}`. Precedence: picker, then CPR_LLM_MODEL, then {llm.DEFAULT_MODEL}.")
    with st.expander("Why this paradigm"):
        st.caption(AI_PARADIGM)
        st.write(AI_PARADIGM_RATIONALE)

status_box = st.empty()


def show_status(text: str, live: bool = False) -> None:
    dot = "<span class='dot' aria-hidden='true'></span>" if live else ""
    status_box.markdown(f"<div class='status' role='status' aria-live='polite'>{dot}{esc(text)}</div>",
                        unsafe_allow_html=True)


# ----------------------------------------------------------------------------- input
raw = pasted.strip() or (EXAMPLES_DIR / example).read_text(encoding="utf-8")
try:
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object at the top level.")
    report = analyze(doc)
except (json.JSONDecodeError, ValueError) as exc:
    st.error(f"Could not read the input: {exc}")
    st.stop()

can_ask = False  # whether the researcher can ask the model to revise an item
line = f"{len(report.items)} items, checked by the rules"
# TEMPLATE: LLM-only begin
if streaming:
    app_live.run_stream(report, raw, model, item_html, show_status)
    st.stop()
report, can_ask, line = app_live.lead(report, raw, use_ai, model, line)
# TEMPLATE: LLM-only end
items = report.items

# ----------------------------------------------------------------------------- state
run_key = hashlib.sha1(f"{raw}|{use_ai}|{model}|{[(i.id, i.text) for i in items]}".encode()).hexdigest()
if ss.get("run_key") != run_key:
    ss.run_key = run_key
    ss.store = {}
    ss.editing = None
    ss.enrichment = None
    # TEMPLATE: LLM-only begin
    app_live.reset()
    # TEMPLATE: LLM-only end

by_id = {i.id: i for i in items}
shown_items = [us.shown(ss.store, i) for i in items]
shown_findings = check_items(shown_items)  # every item is checked by the same rules, as it is shown now
done, total = us.progress(ss.store, items)
with bar_progress:
    st.markdown(f"<div class='progress'>{done} of {total} decided</div>", unsafe_allow_html=True)
show_status(line)
# TEMPLATE: LLM-only begin
app_live.handle_ask(report, items, model, show_status)
# TEMPLATE: LLM-only end


# ----------------------------------------------------------------------------- callbacks
def on_decide(iid: str, action: str) -> None:
    ss.store = us.record(ss.store, by_id[iid], action, decided_at=now_iso())
    ss.editing = None


def on_edit(iid: str) -> None:
    ss.editing = iid


def on_cancel() -> None:
    ss.editing = None


def on_save(iid: str) -> None:
    ss.store = us.record(ss.store, by_id[iid], "revise", ss.get(f"edit-{iid}", ""), decided_at=now_iso())
    ss.editing = None


def on_clear(iid: str) -> None:
    ss.store = us.clear(ss.store, by_id[iid])


def on_enrich() -> None:
    note = llm.enrich(dataclasses.replace(report, items=shown_items, findings=shown_findings), model)
    ss.enrichment = note or "Model unavailable: no note. The rules' findings stand as they are."


# ----------------------------------------------------------------------------- review
def render_item(item) -> None:
    sh = us.shown(ss.store, item)
    found = [f for f in shown_findings if f.location == item.id]
    state = us.status(ss.store, item)
    st.markdown(f"<div class='item'>{item_html(sh, found, us.provenance(ss.store, item))}</div>",
                unsafe_allow_html=True)
    if ss.editing == item.id:
        st.text_area("Revise", value=sh.text, key=f"edit-{item.id}", label_visibility="collapsed")
        c1, c2, _ = st.columns([1, 1, 5], gap="small")
        c1.button("Save", type="primary", key=f"save-{item.id}", on_click=on_save, args=(item.id,))
        c2.button("Cancel", key=f"cancel-{item.id}", on_click=on_cancel)
    elif state == "undecided":
        c1, c2, c3, _ = st.columns([1, 1, 1, 4], gap="small")
        c1.button("Accept", key=f"acc-{item.id}", on_click=on_decide, args=(item.id, "accept"))
        c2.button("Revise", key=f"rev-{item.id}", on_click=on_edit, args=(item.id,))
        c3.button("Reject", key=f"rej-{item.id}", on_click=on_decide, args=(item.id, "reject"))
    else:
        c1, c2 = st.columns([3, 4], vertical_alignment="center")
        c1.markdown(f"<div class='decided'><span class='mark'>{us.STATUS_MARK[state]}</span>"
                    f"{us.STATUS_WORD[state]}</div>", unsafe_allow_html=True)
        c2.button("Mark undecided", key=f"clr-{item.id}", on_click=on_clear, args=(item.id,))
    # TEMPLATE: LLM-only begin
    if can_ask and ss.editing != item.id:
        app_live.ask_or_proposal(item, sh)
    # TEMPLATE: LLM-only end


def render_review() -> None:
    if use_ai and not can_ask:
        # Non-LLM tools: the model's note is additive and never changes a finding.
        st.button("Add a model note", key="enrich", on_click=on_enrich)
        if ss.enrichment:
            st.markdown(f"<div class='eyebrow'>Model note · additive, not a computed value</div>"
                        f"<div class='muted'>{esc(ss.enrichment)}</div>", unsafe_allow_html=True)
    for item in items:
        render_item(item)
    st.markdown(legend_html(), unsafe_allow_html=True)


def render_export() -> None:
    decided = us.decided_items(items, ss.store)
    if not decided:
        st.markdown("<div class='muted'>Nothing decided yet. Accept or revise items in Review.</div>",
                    unsafe_allow_html=True)
        return
    found = check_items(decided)
    for item in decided:
        st.markdown(f"<div class='item'>{item_html(item, [f for f in found if f.location == item.id], us.provenance(ss.store, by_id[item.id]))}</div>",
                    unsafe_allow_html=True)
    # The export always records the decisions, including rejections, and the friction events.
    extra_events = []
    # TEMPLATE: LLM-only begin
    extra_events = llm_live.proposal_events(report, ss.get("proposals", []))
    # TEMPLATE: LLM-only end
    ds = us.decisions(items, ss.store)
    payload = to_export(dataclasses.replace(report, decisions=ds), extra_events)
    counts = ", ".join(f"{sum(1 for d in ds if d.action == a)} {us.STATUS_WORD[a]}" for a in ("accept", "revise", "reject"))
    st.markdown(f"<div class='muted'>The export records {len(ds)} decision{'s' if len(ds) != 1 else ''} "
                f"({counts}) and {len(payload['events'])} friction event{'s' if len(payload['events']) != 1 else ''}."
                "</div>", unsafe_allow_html=True)
    st.download_button("Download export (JSON)", json.dumps(payload, indent=2), key="download",
                       file_name=f"{TOOL_NAME}.export.json", mime="application/json")


if mode == "Export":
    render_export()
else:
    render_review()
