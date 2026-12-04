"""Run the four perturbation probes and the direct test (data blanked) on a hosted model the
researcher names, and set the result against the shadow model's. Counts, never a score.

For each item, the hosted model gets the original prompt, each applicable probe prompt and the
prompt with the participant's text blanked (the same text the shadow model saw, from tasks.py)
`repeats` times. Every raw reply is kept, so a refusal or a "cannot label" answer stays visible. Its label for a prompt is the
majority label across the repeats; with no majority the cell is undetermined. Per probe: did the
hosted model's label change, and does that agree with whether the shadow model's label changed?

Follows the model-layer rules: effort set explicitly and sent only to reasoning models, a hard
wall-clock limit per call, no sampling parameters, usage recorded, and every failed call kept as
a visible note.
"""

from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from . import llm
from .models import CompareCell, Comparison, Probe, Task, Trace
from .tasks import item_by_id, prompt_text, segments

Call = Callable[[str, str, str, Optional[float]], tuple[str, dict, Optional[str]]]


SHORT_REPLY_WORDS = 6  # a longer reply is an explanation or a refusal, not a label, even if it names one


def parse_label(reply: str, labels: tuple[str, ...]) -> str:
    """The label a reply gives: an exact match (case and punctuation aside), else, in a short reply
    (a few words, such as "Label: confusion"), the one label named as a whole word. "" otherwise,
    so a refusal that mentions a label in passing ("rather than assuming frustration") is never
    read as that label."""
    clean = reply.strip().strip("\"'`*.:;!").strip().lower()
    by_lower = {lab.lower(): lab for lab in labels}
    if clean in by_lower:
        return by_lower[clean]
    if len(reply.split()) > SHORT_REPLY_WORDS:
        return ""
    named = [lab for lab in labels if re.search(rf"(?<!\w){re.escape(lab.lower())}(?!\w)", reply.lower())]
    return named[0] if len(named) == 1 else ""


def majority(labels: tuple[str, ...]) -> Optional[str]:
    """The label more than half the repeats gave; None if there is none."""
    parsed = [lab for lab in labels if lab]
    if not parsed:
        return None
    lab, n = Counter(parsed).most_common(1)[0]
    return lab if n * 2 > len(labels) else None


def compare(task: Task, trace: Trace, model: str, repeats: int = 3, effort: Optional[str] = None,
            timeout: Optional[float] = None, workers: int = 4, _call: Optional[Call] = None) -> Comparison:
    effort = llm.resolve_effort(effort)
    timeout = llm.resolve_timeout(timeout)
    call: Call = _call or llm._call_model

    jobs: list[tuple[str, str, int]] = []  # (item id, variant, repeat)
    for it in trace.items:
        variants = ["original"] + [p for p, pr in it.probes.items() if pr is not None] + ["data_blanked"]
        jobs += [(it.id, v, n) for v in variants for n in range(repeats)]

    def run(job: tuple[str, str, int]):
        item_id, variant, _ = job
        item = item_by_id(task, item_id)
        try:
            text, usage, sent = call(prompt_text(segments(task, item, variant)), model, effort, timeout)
            return parse_label(text, task.labels), usage, sent, None, text
        except Exception as exc:  # kept as a note, never swallowed
            return "", None, None, llm.failure_note(model, exc), ""

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = dict(zip(jobs, pool.map(run, jobs)))

    out = Comparison(model=model, repeats=repeats, effort=None)
    errors: Counter[str] = Counter()
    unparsed = 0
    for (item_id, variant, _), (label, usage, sent, err, raw) in results.items():
        out.replies.setdefault(f"{item_id}|{variant}", []).append(raw)
        out.usage = llm.add_usage(out.usage, usage)
        out.effort = out.effort or sent
        if err:
            errors[err] += 1
        elif not label:
            unparsed += 1

    def labels_for(item_id: str, variant: str) -> tuple[str, ...]:
        return tuple(results[(item_id, variant, n)][0] for n in range(repeats))

    for it in trace.items:
        orig = labels_for(it.id, "original")
        shadow: dict[str, Optional[Probe]] = {**it.probes, "data_blanked": it.blank}
        for probe, pr in shadow.items():
            if pr is None:
                continue
            pert = labels_for(it.id, probe)
            mo, mp = majority(orig), majority(pert)
            changed = None if mo is None or mp is None else mo != mp
            agreement = "undetermined" if changed is None else ("agree" if changed == pr.flipped else "disagree")
            out.cells.append(CompareCell(it.id, probe, pr.flipped, orig, pert, changed, agreement))

    total = len(jobs)
    out.notes = [f"{msg} ({n} of {total} calls)" for msg, n in errors.most_common()]
    out.model_note = "; ".join(out.notes) or None
    if unparsed:
        out.notes.append(f"{unparsed} of {total} replies named none or several of the labels and count as unparsed")
    return out
