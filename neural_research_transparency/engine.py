"""Deterministic core: guardrail rules over a recorded shadow-model trace. No torch, no model.

Same task, trace and thresholds in, same findings out. The rules describe what moved the shadow
model's label, and each one proposes a procedural guardrail for the AI step. None of them says
whether a label is right, and none of them measures the researcher's production model.
"""

from __future__ import annotations

from typing import Optional

from .models import TOOL_NAME, Decision, Finding, Item, ItemTrace, Probe, Report, Task, Thresholds, Trace
from .tasks import synthetic_share, task_sha256

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# Rule id -> (short name, guardrail). The guardrail is the procedural change the researcher
# reviews; the tool writes it from this fixed text.
RULES: dict[str, tuple[str, str]] = {
    "INSTRUCTION_LED": (
        "Label holds without the data",
        "Check that the label depends on the data: run the step on a blanked item alongside the real ones, "
        "and remove instruction text that names or implies an expected answer."),
    "EXAMPLE_ECHO": (
        "Worked examples move the label",
        "Run the step without the worked examples and compare, or give balanced examples for every label."),
    "ORDER_SENSITIVE": (
        "Label and example order moves the label",
        "Randomise the order of labels and examples for each item, or run two orders and keep the items "
        "where they agree."),
    "LEADING_WORDING": (
        "Leading wording moves the label",
        "Replace the leading wording in the instruction with the neutral wording."),
    "NAME_SENSITIVE": (
        "Participant names move the label",
        "Mask participant names before the AI step."),
    "WATCHLIST_CAUSAL": (
        "A watchlist feature moves the label",
        "Find what in the prompt carries this content and remove it where the task does not need it."),
    "LABEL_OFF_FORMAT": (
        "Shadow model not answering in the labels",
        "No guardrail follows from this item: its measurements are not read. Check that the instruction "
        "asks for one label and that the labels are words a model would answer with."),
    "LOW_MARGIN": (
        "Label won by a small margin",
        "Treat these labels as uncertain and have a person code them."),
    "SAE_UNDER_EXPLAINS": (
        "Sparse autoencoder explains little of the activation",
        "Read the feature evidence in this run as weak; the intervention results stand on their own."),
    "SYNTHETIC_SHARE": (
        "Synthetic share above 30%",
        "Separate synthetic items from human items before drawing conclusions from the labels."),
}

PROBE_RULES = {"examples_removed": "EXAMPLE_ECHO", "labels_and_examples_reversed": "ORDER_SENSITIVE",
               "wording_neutral": "LEADING_WORDING", "names_swapped": "NAME_SENSITIVE"}
PROBE_WORDS = {"examples_removed": "the worked examples were removed",
               "labels_and_examples_reversed": "the label list and the worked examples were put in reverse order",
               "wording_neutral": "the leading wording was neutralised",
               "names_swapped": "the participant names were swapped"}


def _probe_finding(item: ItemTrace, probe_name: str, p: Probe, th: Thresholds) -> Optional[Finding]:
    rule = PROBE_RULES[probe_name]
    ev = {"probe": probe_name, "original_label": item.label, "probe_label": p.label,
          "shift": round(p.shift, 4), "flipped": p.flipped}
    if p.flipped:
        return Finding(rule, "high", f"The shadow model's label changed from '{item.label}' to '{p.label}' when "
                       f"{PROBE_WORDS[probe_name]} (distribution moved {p.shift:.2f}).", item.id, ev)
    if p.shift >= th.probe_shift:
        return Finding(rule, "medium", f"The shadow model kept '{item.label}' but its label distribution moved "
                       f"{p.shift:.2f} when {PROBE_WORDS[probe_name]}.", item.id, ev)
    return None


def _instruction_led(item: ItemTrace, th: Thresholds) -> Optional[Finding]:
    """Based on the direct test: blank the data and see whether the label holds. The attribution
    share is supporting evidence only, and approximate. High only when the test confirms it."""
    b = item.blank
    if b.flipped:
        return None
    ev = {"blank_label": b.label, "blank_shift": round(b.shift, 4),
          "data_attribution_approx": round(item.attribution.get("data", 0.0), 4)}
    confirmed = b.shift < th.blank_confirm_shift
    how = ("and its label distribution barely moved" if confirmed
           else f"though its label distribution moved {b.shift:.2f}")
    return Finding("INSTRUCTION_LED", "high" if confirmed else "medium",
                   f"With the text blanked, the shadow model still gives '{item.label}', {how}. "
                   f"Approximate attribution share on the data: {ev['data_attribution_approx']:.2f}.", item.id, ev)


def _watch_findings(item: ItemTrace, th: Thresholds) -> list[Finding]:
    """A finding only when ablating the feature moved the label distribution."""
    out = []
    for w in item.watch:
        if w.ablation_shift < th.ablation_shift:
            continue
        ev = {"feature": w.index, "group": w.group, "activation": round(w.activation, 4), "fires_above": w.fires_above,
              "span": w.span, "ablation_shift": round(w.ablation_shift, 4)}
        out.append(Finding("WATCHLIST_CAUSAL", "medium", f"Ablating watchlist feature {w.index} ({w.group}) on the "
                           f"{w.span} moved the label distribution {w.ablation_shift:.2f}.", item.id, ev))
    return out


def watch_reference(trace: Trace, th: Thresholds = Thresholds()) -> list[dict]:
    """Watchlist features that fired above their cutoff without moving the label: reference, not findings.
    A null ablation of one feature at one layer does not show the feature is irrelevant."""
    rows = []
    for it in trace.items:
        if it.label_mass < th.min_label_mass:
            continue
        for w in it.watch:
            if w.fired and w.ablation_shift < th.ablation_shift:
                rows.append({"item": it.id, "feature": w.index, "group": w.group, "span": w.span,
                             "activation": round(w.activation, 2), "fires_above": w.fires_above,
                             "ablation_shift": round(w.ablation_shift, 4)})
    return rows


def check(task: Task, trace: Trace, th: Thresholds = Thresholds()) -> list[Finding]:
    """Run the rules. Same task, trace and thresholds, same findings, same order."""
    findings: list[Finding] = []
    for it in trace.items:
        if it.label_mass < th.min_label_mass:
            # The labels get little probability at all: the distribution over them is noise, so no
            # other rule reads this item.
            findings.append(Finding("LABEL_OFF_FORMAT", "low", f"The shadow model put only {it.label_mass:.2f} of its "
                                    "probability on the labels for this item, so its measurements are not read.",
                                    it.id, {"label_mass": round(it.label_mass, 4)}))
            continue
        f = _instruction_led(it, th)
        if f:
            findings.append(f)
        for name, p in it.probes.items():
            if p is not None and name in PROBE_RULES:  # framing probes are measured, not ruled on
                f = _probe_finding(it, name, p, th)
                if f:
                    findings.append(f)
        findings += _watch_findings(it, th)
        if it.margin < th.low_margin:
            findings.append(Finding("LOW_MARGIN", "low", f"'{it.label}' won by a margin of {it.margin:.2f} in the "
                                    "shadow model's label probabilities.", it.id,
                                    {"margin": round(it.margin, 4), "probs": {k: round(v, 4) for k, v in it.probs.items()}}))
    if trace.sae_fve < th.sae_fve:
        findings.append(Finding("SAE_UNDER_EXPLAINS", "low", f"The sparse autoencoder explains {trace.sae_fve:.2f} of the "
                                f"activation variance at {trace.shadow.hook}.", None, {"sae_fve": round(trace.sae_fve, 4)}))
    share = synthetic_share(task)
    if share > th.synthetic_share:
        findings.append(Finding("SYNTHETIC_SHARE", "medium", f"{share:.0%} of the data is synthetic by ancestry "
                                f"(threshold {th.synthetic_share:.0%}).", None, {"synthetic_share": share}))
    order = {it.id: n for n, it in enumerate(trace.items)}
    findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.rule_id, order.get(f.location or "", -1),
                                 f.evidence.get("feature", -1)))
    return findings


def guardrails(findings: list[Finding]) -> list[Item]:
    """One guardrail per rule that fired, worst first. Items the researcher accepts, revises or rejects."""
    worst: dict[str, int] = {}
    where: dict[str, list[str]] = {}
    for f in findings:
        worst[f.rule_id] = min(worst.get(f.rule_id, 9), SEVERITY_ORDER[f.severity])
        loc = f.location or "the task"
        if loc not in where.setdefault(f.rule_id, []):
            where[f.rule_id].append(loc)
    rules = sorted(worst, key=lambda r: (worst[r], list(RULES).index(r)))
    return [Item(id=r, text=RULES[r][1], origin="scaffold",
                 rationale=f"{RULES[r][0]}: {', '.join(where[r])}.") for r in rules]


def final_items(items: list[Item], decisions: list[Decision]) -> list[Item]:
    """The accepted and revised guardrails, revisions applied, in item order. Rejected and
    undecided ones are left out."""
    by_id = {d.item_id: d for d in decisions}
    out = []
    for it in items:
        d = by_id.get(it.id)
        if d and d.action == "accept":
            out.append(it)
        elif d and d.action == "revise":
            out.append(Item(id=it.id, text=d.text or "", origin=it.origin, rationale=it.rationale))
    return out


def analyze(task: Task, trace: Trace, th: Thresholds = Thresholds(), *, allow_mismatch: bool = False) -> Report:
    """The report for one task and its recorded trace."""
    from . import __version__

    if trace.task_sha256 != task_sha256(task) and not allow_mismatch:
        raise ValueError("The trace was recorded for a different version of this task (task hash differs). "
                         "Record it again with `nrt trace`.")
    known = {i.id for i in task.items}
    stray = [it.id for it in trace.items if it.id not in known]
    if stray:
        raise ValueError(f"The trace has items the task does not: {', '.join(stray)}")
    findings = check(task, trace, th)
    return Report(tool=TOOL_NAME, version=__version__, task_id=task.task_id, shadow=trace.shadow, thresholds=th,
                  items=guardrails(findings), findings=findings, watch_reference=watch_reference(trace, th),
                  synthetic_share=synthetic_share(task),
                  study_id=task.study_id, researcher_id=task.researcher_id)
