"""Deterministic core. Runs with no model (--no-llm)."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .models import TOOL_NAME, Decision, Finding, Item, Report

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# TEMPLATE: placeholder rules. A phrase-level rule maps to a pattern, so the UI can underline
# the phrase it found; any other rule covers the whole item.
PHRASE_RULES = {
    "PLACEHOLDER_TEXT": (re.compile(r"\b(TODO|TBD)\b"), "medium", "Placeholder text left in '{id}'."),
}


def rule_span(rule_id: str, text: str) -> Optional[tuple[int, int]]:
    """Where a phrase-level rule matched in `text`, or None (the finding covers the whole item)."""
    rule = PHRASE_RULES.get(rule_id)
    m = rule[0].search(text or "") if rule else None
    return m.span() if m else None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False) if value else ""
    return str(value)


META_KEYS = ("study_id", "researcher_id")  # read into the report, not reviewed as items


def items_from(doc: dict[str, Any], origin: str = "human") -> list[Item]:
    """TEMPLATE: turn the tool's input into the items the researcher reviews."""
    return [Item(id=str(k), text=_text(doc[k]), origin=origin) for k in sorted(doc) if k not in META_KEYS]


def final_items(items: list[Item], decisions: list[Decision]) -> list[Item]:
    """The accepted and revised items, revisions applied, in item order. Rejected and
    undecided items are left out."""
    by_id = {d.item_id: d for d in decisions}
    out = []
    for it in items:
        d = by_id.get(it.id)
        if d and d.action == "accept":
            out.append(it)
        elif d and d.action == "revise":
            out.append(Item(id=it.id, text=d.text or "", origin=it.origin, rationale=it.rationale))
    return out


def check_items(items: list[Item]) -> list[Finding]:
    """Run the rules over items. Same input, same findings, same order.

    TEMPLATE: replace the placeholder rules with the tool's real rules or algorithm.
    """
    findings: list[Finding] = []
    for it in items:
        if not it.text.strip():
            findings.append(Finding("EMPTY_FIELD", "low", f"Field '{it.id}' is empty.", it.id))
        for rule_id, (pattern, severity, message) in PHRASE_RULES.items():
            if pattern.search(it.text):
                findings.append(Finding(rule_id, severity, message.format(id=it.id), it.id))
    findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.rule_id, f.location or ""))
    return findings


def analyze(doc: dict[str, Any]) -> Report:
    """Run the rule-based engine over an input document."""
    from . import __version__

    items = items_from(doc)
    return Report(tool=TOOL_NAME, version=__version__, items=items, findings=check_items(items),
                  study_id=str(doc.get("study_id") or ""), researcher_id=str(doc.get("researcher_id") or ""))
