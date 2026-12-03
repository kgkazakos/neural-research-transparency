"""Streamlit UI. Run: streamlit run neural_research_transparency/app.py

Review: the guardrails the rules propose, each accepted, revised or rejected by the researcher,
then each data item with the shadow model's label, its findings inline, the probe results,
approximate attribution and SAE features with Neuronpedia's proposed labels.
Export: the decided guardrails and the versioned export.
The app reads recorded traces; recording one needs the interp extra (`nrt trace`).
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

from neural_research_transparency import __version__, llm  # noqa: E402  (litellm loads lazily)
from neural_research_transparency import ui_state as us  # noqa: E402
from neural_research_transparency.engine import analyze  # noqa: E402
from neural_research_transparency.io import (PROVISIONAL, SHADOW_CAVEAT, default_trace_path, to_export,  # noqa: E402
                                             trace_from_dict)
from neural_research_transparency.models import Thresholds  # noqa: E402
from neural_research_transparency.tasks import load_task  # noqa: E402
from neural_research_transparency.models import AI_PARADIGM, AI_PARADIGM_RATIONALE, TOOL_NAME  # noqa: E402

EXAMPLES_DIR = _ROOT / "examples"
EXAMPLES = sorted(p.name for p in EXAMPLES_DIR.glob("*.json") if default_trace_path(p).exists())
DEFAULT_EXAMPLE = "coding.json"
# litellm ids. Check them against litellm's model list; each needs its provider key in the environment.
MODEL_PRESETS = {
    "Anthropic · Claude Sonnet 5.5 (default)": "anthropic/claude-sonnet-5-5",
    "Anthropic · Claude Opus 5.5": "anthropic/claude-opus-5-5",
    "OpenAI · GPT-6.2 Astra": "openai/gpt-6.2-astra",
    "Google · Gemini 4 Carbon": "gemini/gemini-4-carbon",
    "Local · Ollama llama3.1": "ollama/llama3.1",
    "Other (type a litellm id)": None,
}
MODES = ["Review", "Export"]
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
.measure { font-size: 0.86rem; color: var(--body); margin: 0.2rem 0 0 2.1rem; line-height: 1.55; }
.measure .k { color: var(--muted); display: inline-block; min-width: 9.5rem; }
.measure .mono { color: var(--muted); }
.caveat { font-size: 0.86rem; color: var(--muted); border-left: 2px solid var(--accent); padding: 0.1rem 0 0.1rem 0.7rem;
  margin: 0.2rem 0 0.8rem 0; }
h4.sec { font-weight: 500; font-size: 0.95rem; color: var(--text); margin: 1.4rem 0 0.2rem 0; }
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
    for piece, cover in us.flag_segments(text, findings):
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


def guardrail_html(item, code: str) -> str:
    return (f"<div class='pvrow'>{pv_html(code)}<div><span class='iid'>{esc(item.id)}</span>{esc(item.text)}"
            f"<div class='why'>{esc(item.rationale)}</div></div></div>")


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
try:
    _effort_start = llm.EFFORTS.index(llm.resolve_effort(None))
except ValueError:  # a bad CPR_LLM_EFFORT: fall back to the default in the picker
    _effort_start = llm.EFFORTS.index(llm.DEFAULT_EFFORT)

bar_brand, bar_mode, bar_progress, bar_settings = st.columns([2.4, 2.2, 1.6, 0.9], vertical_alignment="center")
with bar_brand:
    st.markdown(f"<div class='brand'>{TOOL_NAME}<span class='mono'>v{__version__}</span></div>", unsafe_allow_html=True)
with bar_mode:
    st.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed")
mode = ss.get("mode") or MODES[0]
settings = bar_settings.popover("Settings")
with settings:
    st.markdown("**Input**")
    example = st.selectbox("Example", EXAMPLES, index=EXAMPLES.index(_first), key="example")
    pasted_task = st.text_area("Or paste a task (JSON)", key="paste", height=100, placeholder='{"instruction": "..."}')
    pasted_trace = st.text_area("and its trace (JSON, from nrt trace)", key="paste_trace", height=80,
                                placeholder='{"schema": "cpr.nrt.trace/1", ...}')
    from neural_research_transparency.labels import Labels, fetching_default

    fetch_labels = st.toggle("Fetch proposed labels from Neuronpedia", value=fetching_default(), key="fetch_labels",
                             help="Machine-written feature descriptions, fetched when shown and cached locally. "
                                  "Off: indices and links only.")
    with st.expander("Thresholds (provisional)"):
        st.caption(PROVISIONAL)
        _d = Thresholds()
        th = Thresholds(**{f: st.number_input(f.replace("_", " "), value=getattr(_d, f), min_value=0.0, max_value=1.0,
                                              step=0.05, key=f"th-{f}")
                           for f in ("probe_shift", "blank_confirm_shift", "ablation_shift", "low_margin", "sae_fve")})
    st.markdown("**Model** (an additive note and the hosted-model comparison)")
    use_ai = st.toggle("Use the model", value=_use_ai_default, key="use_ai",
                       help="Off is the --no-llm report: the shadow trace and the rules alone.")
    preset = st.selectbox("Preset", _labels, index=_start, key="preset", disabled=not use_ai)
    custom = st.text_input("litellm model id", value="" if MODEL_PRESETS[preset] else llm.resolve_model(None),
                           key="custom_model", placeholder="provider/model",
                           disabled=not use_ai or MODEL_PRESETS[preset] is not None)
    model = MODEL_PRESETS[preset] or custom.strip() or None
    effort = st.selectbox("Reasoning effort", llm.EFFORTS, index=_effort_start, key="effort", disabled=not use_ai,
                          help="Sent only to reasoning-capable models. Precedence: picker, then CPR_LLM_EFFORT, then medium.")
    st.caption(f"Using `{llm.resolve_model(model)}` at effort {effort}. "
               f"Precedence: picker, then CPR_LLM_MODEL, then {llm.DEFAULT_MODEL}.")
    with st.expander("Why this paradigm"):
        st.caption(AI_PARADIGM)
        st.write(AI_PARADIGM_RATIONALE)

status_box = st.empty()


def show_status(text: str) -> None:
    status_box.markdown(f"<div class='status' role='status' aria-live='polite'>{esc(text)}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- input
if pasted_task.strip():
    raw_task, raw_trace = pasted_task.strip(), pasted_trace.strip()
else:
    raw_task = (EXAMPLES_DIR / example).read_text(encoding="utf-8")
    raw_trace = default_trace_path(EXAMPLES_DIR / example).read_text(encoding="utf-8")
try:
    task = load_task(json.loads(raw_task))
    if not raw_trace:
        raise ValueError("Paste the task's trace too. Record one with `nrt trace <task.json>` (needs the interp extra).")
    trace = trace_from_dict(json.loads(raw_trace))
    report = analyze(task, trace, th)
except (json.JSONDecodeError, ValueError, KeyError) as exc:
    st.error(f"Could not read the input: {exc}")
    st.stop()

items = report.items  # guardrails
names = Labels(trace.shadow.neuronpedia, fetch=fetch_labels)
by_id = {i.id: i for i in items}
data_by_id = {d.id: d for d in task.items}

# ----------------------------------------------------------------------------- state
run_key = hashlib.sha1(f"{raw_task}|{raw_trace}|{th}|{use_ai}|{model}|{effort}".encode()).hexdigest()
if ss.get("run_key") != run_key:
    ss.run_key = run_key
    ss.store = {}
    ss.editing = None
    ss.enrichment = None
    ss.comparison = None

done, total = us.progress(ss.store, items)
with bar_progress:
    st.markdown(f"<div class='progress'>{done} of {total} decided</div>", unsafe_allow_html=True)
c = report.counts()
show_status(f"{len(task.items)} items, {len(report.findings)} findings (high {c['high']}, medium {c['medium']}, "
            f"low {c['low']}), {len(items)} guardrails")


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
    out = llm.enrich(report, model, effort)
    # Never swallowed: on failure the note says what went wrong.
    ss.enrichment = out.enrichment or f"No note: {out.model_note}. The findings stand as they are."


def on_compare() -> None:
    from neural_research_transparency.compare import compare

    ss.comparison = compare(task, trace, llm.resolve_model(model), repeats=3, effort=effort)


# ----------------------------------------------------------------------------- review
def render_guardrail(item) -> None:
    sh = us.shown(ss.store, item)
    state = us.status(ss.store, item)
    st.markdown(f"<div class='item'>{guardrail_html(sh, us.provenance(ss.store, item))}</div>", unsafe_allow_html=True)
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


def render_data_item(it) -> None:
    d = data_by_id[it.id]
    found = report.findings_for(it.id)
    st.markdown(f"<div class='item'><span class='iid'>{esc(it.id)}</span>{flagged_html(d.text, found)}</div>",
                unsafe_allow_html=True)
    rows = [("shadow label", f"{esc(it.label)} · margin {it.margin:.2f} · probability on the labels {it.label_mass:.2f}")]
    rows += [(us.PROBE_NAMES[v], f"{esc(what)}" + (f" · moved {shift}" if shift else "")) for v, what, shift in us.probe_rows(it)]
    rows.append(("attribution (approx.)", esc(us.attribution_text(it))))
    st.markdown("<div class='measure'>" + "<br/>".join(f"<span class='k'>{k}</span>{v}" for k, v in rows) + "</div>",
                unsafe_allow_html=True)
    with st.expander("Features"):
        fired = [w for w in it.watch if w.fired]
        names.prefetch([w.index for w in fired] + [f.index for fs in it.features.values() for f in fs])

        def proposed(i: int) -> str:
            lab = names.get(i)
            return f"proposed label '{esc(lab)}'" if lab else "no proposed label fetched"

        lines = ["Proposed labels are machine-written descriptions from Neuronpedia, not verified ones."]
        for w in fired:
            url = us.neuronpedia_url(trace.shadow, w.index)
            idx = f"<a href='{esc(url)}'>#{w.index}</a>" if url else f"#{w.index}"
            lines.append(f"watchlist · {esc(w.group)} · {idx} {proposed(w.index)} · on the {esc(w.span)} · "
                         f"ablation moved the label {w.ablation_shift:.2f}")
        for span in us.SPAN_ORDER:
            for f in it.features.get(span, []):
                url = us.neuronpedia_url(trace.shadow, f.index)
                idx = f"<a href='{esc(url)}'>#{f.index}</a>" if url else f"#{f.index}"
                lines.append(f"{esc(span)} · {idx} {proposed(f.index)} · activation {f.activation:.1f}")
        st.markdown("<div class='muted'>" + "<br/>".join(lines) + "</div>",
                    unsafe_allow_html=True)


def render_comparison() -> None:
    cmp = ss.comparison
    if cmp is None:
        return
    st.markdown(f"<div class='eyebrow'>Hosted-model comparison · {esc(cmp.model)} · {cmp.repeats} repeats · "
                "counts of items, not a score</div>", unsafe_allow_html=True)
    lines = [f"{esc(us.PROBE_NAMES[p])}: agree {n['agree']} · disagree {n['disagree']} · undetermined {n['undetermined']}"
             for p, n in cmp.counts().items()]
    lines += [f"Note: {esc(n)}" for n in cmp.notes]
    st.markdown("<div class='muted'>" + "<br/>".join(lines) + "</div>", unsafe_allow_html=True)


def render_review() -> None:
    s = trace.shadow
    st.markdown(f"<div class='caveat'>{esc(SHADOW_CAVEAT)}<br/><span class='mono'>{esc(s.model)} · {esc(s.sae_release)}/"
                f"{esc(s.sae_id)}</span> · {esc(PROVISIONAL)}</div>", unsafe_allow_html=True)
    if use_ai:
        c1, c2, _ = st.columns([1.3, 1.9, 3])
        c1.button("Add a model note", key="enrich", on_click=on_enrich)
        c2.button("Compare on the hosted model", key="compare", on_click=on_compare,
                  help="Runs the four probes on the picked model, 3 repeats per prompt. Many calls.")
        if ss.enrichment:
            st.markdown(f"<div class='eyebrow'>Model note · additive, not a computed value</div>"
                        f"<div class='muted'>{esc(ss.enrichment)}</div>", unsafe_allow_html=True)
        render_comparison()
    st.markdown("<h4 class='sec'>Guardrails</h4>", unsafe_allow_html=True)
    if not items:
        st.markdown("<div class='muted'>No rule fired at these thresholds.</div>", unsafe_allow_html=True)
    for item in items:
        render_guardrail(item)
    for f in report.findings:
        if f.location is None:
            st.markdown(f"<div class='muted'>{esc(f.rule_id)} · {f.severity}: {esc(f.message)}</div>",
                        unsafe_allow_html=True)
    st.markdown("<h4 class='sec'>Items</h4>", unsafe_allow_html=True)
    for it in trace.items:
        render_data_item(it)
    render_watch_reference()
    st.markdown(legend_html(), unsafe_allow_html=True)


def render_watch_reference() -> None:
    rows = report.watch_reference
    if not rows:
        return
    st.markdown("<h4 class='sec'>Watchlist features that fired without moving the label</h4>"
                "<div class='muted'>Reference, not findings. Fired means above the feature's cutoff from the "
                "watchlist check. A null result for one feature at one layer does not show it is irrelevant.</div>",
                unsafe_allow_html=True)
    st.table([{"item": r["item"], "feature": r["feature"], "group": r["group"], "span": r["span"],
               "activation": f"{r['activation']:.1f}", "cutoff": f"{r['fires_above']:.1f}",
               "ablation shift": f"{r['ablation_shift']:.3f}"} for r in rows])


def render_export() -> None:
    decided = us.decided_items(items, ss.store)
    if not decided:
        st.markdown("<div class='muted'>Nothing decided yet. Accept or revise guardrails in Review.</div>",
                    unsafe_allow_html=True)
        return
    for item in decided:
        st.markdown(f"<div class='item'>{guardrail_html(item, us.provenance(ss.store, by_id[item.id]))}</div>",
                    unsafe_allow_html=True)
    ds = us.decisions(items, ss.store)
    out = dataclasses.replace(report, decisions=ds, comparison=ss.get("comparison"))
    payload = to_export(out)
    counts = ", ".join(f"{sum(1 for d in ds if d.action == a)} {us.STATUS_WORD[a]}" for a in ("accept", "revise", "reject"))
    st.markdown(f"<div class='muted'>The export records {len(ds)} decision{'s' if len(ds) != 1 else ''} "
                f"({counts}).</div>", unsafe_allow_html=True)
    st.download_button("Download export (JSON)", json.dumps(payload, indent=2, ensure_ascii=False), key="download",
                       file_name=f"{TOOL_NAME}.export.json", mime="application/json")


if mode == "Export":
    render_export()
else:
    render_review()
