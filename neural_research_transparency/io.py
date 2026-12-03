"""Loaders, renderers and the versioned export."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .engine import check_items, final_items
from .models import AI_PARADIGM, EXPORT_SCHEMA, TOOL_NAME, Report


def load_input(path: str | Path) -> dict[str, Any]:
    """TEMPLATE: extend for the tool's real input formats (txt, csv, jsonl, ...)."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object at the top level.")
        return data
    return {"text": p.read_text(encoding="utf-8")}


def to_export(report: Report, extra_events: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """The versioned export. It always records the researcher's decisions ("report.decisions"),
    the items they kept ("final", revisions applied and checked again) and one friction event
    per decision on model output ("events")."""
    final = final_items(report.items, report.decisions)
    return {
        "schema": EXPORT_SCHEMA,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "paradigm": AI_PARADIGM,
        # No _cpr_synthetic block: this skeleton produces no synthetic data.
        # TEMPLATE: if the tool produces synthetic data, add the Provenance Hash block here.
        "report": report.to_dict(),
        "final": {"items": [asdict(i) for i in final], "findings": [asdict(f) for f in check_items(final)]},
        # In the friction-event shape epistemic-friction-logger reads from a .json file with an "events" key.
        "events": friction_events(report) + list(extra_events),
    }


def event_base(report: Report) -> dict[str, Any]:
    return {"study_id": report.study_id or "study", "researcher_id": report.researcher_id or "researcher",
            "artifact_type": "other", "ai_tool": TOOL_NAME}  # TEMPLATE: artifact_type from the logger's list


def friction_events(report: Report) -> list[dict[str, Any]]:
    """One event per researcher decision on model output.

    Field names and values follow epistemic-friction-logger's FrictionEvent, as in
    discussion-guide-architect. Only model output counts: a decision on a scaffold or
    researcher-written item is recorded in the decisions, but is not friction with a model.
    accept -> acceptance, reject -> rejection, revise -> edit (human_output is the revised
    text; a revision the model wrote at the researcher's instruction carries the instruction
    as rationale and the tag "edited-via-model-proposal").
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


def render_text(report: Report) -> str:
    c = report.counts()
    out = [
        f"{report.tool} {report.version}",
        f"{len(report.findings)} findings (high {c['high']}, medium {c['medium']}, low {c['low']})",
        "",
    ]
    for f in report.findings:
        loc = f" @ {f.location}" if f.location else ""
        out.append(f"[{f.severity.upper():6}] {f.rule_id}{loc}: {f.message}")
    if report.model:
        u = report.usage or {}
        out += ["", f"model: {report.model} · effort {report.effort or 'not sent'}"
                    f" · reasoning tokens {u.get('reasoning_tokens', 0)} · output tokens {u.get('output_tokens', 0)}"]
    if report.model_note:
        out += ["", f"Note: {report.model_note}"]
    if report.enrichment:
        out += ["", "AI enrichment (additive, not a computed value):", report.enrichment]
    return "\n".join(out)
