"""Loaders, the trace file format, renderers and the versioned export."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .engine import RULES, final_items
from .models import (AI_PARADIGM, ALL_PROBES, EXPORT_SCHEMA, PROBES, TOOL_NAME, TRACE_SCHEMA, Feature, ItemTrace, Probe, Report,
                     Shadow, Task, Thresholds, Trace, WatchFeature)
from .tasks import load_task

SHADOW_CAVEAT = ("Measured on an open-weights shadow model, not on the model you use for the research step. "
                 "These are warnings about how a model can be steered by the prompt design, not measurements "
                 "of your model and not judgements on the labels.")
PROVISIONAL = "Thresholds are provisional, set from the example traces; change them with --thresholds."


# ----------------------------------------------------------------------------- inputs
def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_task_file(path: str | Path) -> Task:
    return load_task(read_json(path))


def default_trace_path(task_path: str | Path) -> Path:
    """Where a task's recorded trace lives by convention: traces/<stem>.trace.json beside it."""
    p = Path(task_path)
    return p.parent / "traces" / f"{p.stem}.trace.json"


def load_thresholds(path: Optional[str | Path]) -> Thresholds:
    """Thresholds from a JSON or YAML file of name: value pairs; the provisional defaults otherwise."""
    if not path:
        return Thresholds()
    p = Path(path)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    else:
        data = read_json(p)
    if not isinstance(data, dict):
        raise ValueError("A thresholds file is an object of name: value pairs.")
    return Thresholds.from_dict(data)


# ----------------------------------------------------------------------------- trace file
def _probe(d: Optional[dict[str, Any]]) -> Optional[Probe]:
    if d is None:
        return None
    return Probe(label=d["label"], probs={k: float(v) for k, v in d["probs"].items()}, shift=float(d["shift"]),
                 flipped=bool(d["flipped"]))


def trace_from_dict(d: dict[str, Any]) -> Trace:
    if d.get("schema") != TRACE_SCHEMA:
        raise ValueError(f"Not a trace file: expected schema {TRACE_SCHEMA}, got {d.get('schema')!r}.")
    items = []
    for it in d["items"]:
        items.append(ItemTrace(
            id=it["id"], label=it["label"], probs={k: float(v) for k, v in it["probs"].items()},
            margin=float(it["margin"]), attribution={k: float(v) for k, v in it["attribution"].items()},
            features={span: [Feature(int(f["index"]), float(f["activation"]), f.get("label", "")) for f in fs]
                      for span, fs in it.get("features", {}).items()},
            watch=[WatchFeature(int(w["index"]), w["group"], w.get("label", ""), float(w["activation"]), w["span"],
                                float(w["ablation_shift"]), float(w.get("fires_above", 0.0)))
                   for w in it.get("watch", [])],
            probes={p: _probe(it.get("probes", {}).get(p)) for p in ALL_PROBES
                    if p in PROBES or p in it.get("probes", {})},  # framing probes only where recorded
            blank=_probe(it["blank"]),  # type: ignore[arg-type]
            label_mass=float(it.get("label_mass", 1.0))))
    s = d["shadow"]
    shadow = Shadow(model=s["model"], sae_release=s["sae_release"], sae_id=s["sae_id"], hook=s["hook"],
                    neuronpedia=s.get("neuronpedia", ""), device=s.get("device", ""), dtype=s.get("dtype", ""),
                    seed=int(s.get("seed", 0)), libraries=dict(s.get("libraries", {})),
                    recorded_at=s.get("recorded_at", ""))
    return Trace(task_id=d["task_id"], task_sha256=d["task_sha256"], shadow=shadow, sae_fve=float(d["sae_fve"]),
                 items=tuple(items))


def trace_to_dict(t: Trace) -> dict[str, Any]:
    return {"schema": TRACE_SCHEMA, **asdict(t)}


def load_trace(path: str | Path) -> Trace:
    return trace_from_dict(read_json(path))


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- export
def to_export(report: Report, extra_events: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """The versioned export. It always records the researcher's decisions on the guardrails
    ("report.decisions"), the guardrails they kept ("final", revisions applied) and one friction
    event per decision on model output ("events"; guardrails are tool-written, so usually none)."""
    final = final_items(report.items, report.decisions)
    return {
        "schema": EXPORT_SCHEMA,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "paradigm": AI_PARADIGM,
        "caveat": SHADOW_CAVEAT,
        "thresholds_status": "provisional",
        # No _cpr_synthetic block: traces are measurements of a model on the researcher's own prompt
        # and data, not synthetic research data. Input ancestry is read and reported as synthetic_share.
        "report": report.to_dict(),
        "final": {"guardrails": [asdict(i) for i in final]},
        # In the friction-event shape epistemic-friction-logger reads from a .json file with an "events" key.
        "events": friction_events(report) + list(extra_events),
    }


def event_base(report: Report) -> dict[str, Any]:
    return {"study_id": report.study_id or "study", "researcher_id": report.researcher_id or "researcher",
            "artifact_type": "other", "ai_tool": TOOL_NAME}


def friction_events(report: Report) -> list[dict[str, Any]]:
    """One event per researcher decision on model output.

    Field names and values follow epistemic-friction-logger's FrictionEvent. Only model output
    counts: a decision on a tool-written guardrail is recorded in the decisions, but is not
    friction with a model.
    """
    base = event_base(report)
    by_id = {i.id: i for i in report.items}
    events: list[dict[str, Any]] = []
    for d in report.decisions:
        item = by_id.get(d.item_id)
        if item is None or item.origin != "model":
            continue
        tags = ["item", item.id] + (["edited-via-model-proposal"] if d.source == "model" else [])
        events.append({**base, "friction_type": {"accept": "acceptance", "reject": "rejection", "revise": "edit"}[d.action],
                       "ai_output": item.text, "human_output": d.text if d.action == "revise" else "",
                       "ai_model": report.model or "", "rationale": d.instruction, "tags": tags,
                       "timestamp": d.decided_at or "", "event_id": f"{TOOL_NAME}:decision:{item.id}"})
    return events


# ----------------------------------------------------------------------------- text report
def render_text(report: Report) -> str:
    c = report.counts()
    s = report.shadow
    out = [f"{report.tool} {report.version} · task {report.task_id}"]
    if s:
        out.append(f"shadow model: {s.model} · SAE {s.sae_release}/{s.sae_id} at {s.hook}")
    out += [SHADOW_CAVEAT, PROVISIONAL, "",
            f"{len(report.findings)} findings (high {c['high']}, medium {c['medium']}, low {c['low']})", ""]
    for f in report.findings:
        loc = f" @ {f.location}" if f.location else ""
        out.append(f"[{f.severity.upper():6}] {f.rule_id}{loc}: {f.message}")
    if report.watch_reference:
        out += ["", "Watchlist features that fired without moving the label (reference, not findings;",
                "a null result for one feature at one layer does not show it is irrelevant):",
                f"  {'item':8} {'feature':>7}  {'group':12} {'span':12} {'activation':>10} {'cutoff':>7} {'ablation shift':>14}"]
        for r in report.watch_reference:
            out.append(f"  {r['item']:8} {r['feature']:>7}  {r['group']:12} {r['span']:12} {r['activation']:>10.1f} "
                       f"{r['fires_above']:>7.1f} {r['ablation_shift']:>14.3f}")
    if report.items:
        out += ["", "Guardrails to review (accept, revise or reject):"]
        for g in report.items:
            out.append(f"- {g.id} ({RULES[g.id][0]}): {g.text}")
    if report.comparison:
        cmp = report.comparison
        out += ["", f"Hosted-model comparison: {cmp.model}, {cmp.repeats} repeats per prompt, "
                    f"effort {cmp.effort or 'not sent'}. Counts of items per probe, not a score."]
        for probe, n in cmp.counts().items():
            out.append(f"  {probe:17} agree {n['agree']} · disagree {n['disagree']} · undetermined {n['undetermined']}")
        for note in cmp.notes:
            out.append(f"  Note: {note}")
    if report.model:
        u = report.usage or {}
        out += ["", f"model: {report.model} · effort {report.effort or 'not sent'}"
                    f" · reasoning tokens {u.get('reasoning_tokens', 0)} · output tokens {u.get('output_tokens', 0)}"]
    if report.model_note:
        out += ["", f"Note: {report.model_note}"]
    if report.enrichment:
        out += ["", "Model note (additive, not a computed value):", report.enrichment]
    return "\n".join(out)
