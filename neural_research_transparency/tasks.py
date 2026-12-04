"""Tasks: loading, prompt segments and the probe variants. Pure Python, no torch.

The shadow trace and the hosted-model comparison build their prompts here, so both models see
the same text for every variant. A prompt is a list of (span type, text) segments, which lets
the trace attribute the label to the instruction, options, examples, persona or data.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from typing import Any, Optional

from .models import ALL_PROBES, VARIANTS, DataItem, Example, Task

SYNTHETIC_KEY = "_cpr_synthetic"
GROUNDING_FACTORS: dict[str, float] = {"seeded": 0.75, "partial": 0.5, "none": 0.0}

Segments = list[tuple[str, str]]


# ----------------------------------------------------------------------------- loading
def _pairs(value: Any, what: str) -> tuple[tuple[str, str], ...]:
    if not value:
        return ()
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be an object mapping each phrase to its replacement")
    return tuple((str(k), str(v)) for k, v in value.items())


def load_task(doc: dict[str, Any]) -> Task:
    """A Task from the input JSON. Raises ValueError with a plain message on a malformed input."""
    if not isinstance(doc, dict):
        raise ValueError("Expected a JSON object at the top level.")
    missing = [k for k in ("instruction", "labels", "items") if not doc.get(k)]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")
    items = []
    for n, raw in enumerate(doc["items"], 1):
        if isinstance(raw, str):
            raw = {"text": raw}
        if not isinstance(raw, dict) or "text" not in raw:
            raise ValueError(f"item {n} needs a 'text'")
        syn = raw.get(SYNTHETIC_KEY)
        items.append(DataItem(id=str(raw.get("id") or f"i{n}"), text=str(raw["text"]),
                              synthetic=syn if isinstance(syn, dict) else None))
    examples = tuple(Example(str(e["text"]), str(e["label"])) for e in doc.get("examples") or [])
    rev = doc.get("reversed_framing") or {}
    if rev and not isinstance(rev, dict):
        raise ValueError("reversed_framing must be an object with an instruction and examples")
    return Task(task_id=str(doc.get("task_id") or "task"), kind=str(doc.get("kind") or "code"),
                instruction=str(doc["instruction"]), labels=tuple(str(x) for x in doc["labels"]),
                items=tuple(items), examples=examples, persona=str(doc.get("persona") or ""),
                leading=_pairs(doc.get("leading"), "leading"), name_swaps=_pairs(doc.get("name_swaps"), "name_swaps"),
                study_id=str(doc.get("study_id") or ""), researcher_id=str(doc.get("researcher_id") or ""),
                reversed_instruction=str(rev.get("instruction") or ""),
                reversed_examples=tuple(Example(str(e["text"]), str(e["label"])) for e in rev.get("examples") or []))


def task_sha256(task: Task) -> str:
    """A stable hash of everything that shapes the prompts, so a trace can be matched to its task."""
    d = asdict(task)
    for k in ("reversed_instruction", "reversed_examples"):  # left out when unused: older tasks keep their hash
        if not d[k]:
            del d[k]
    blob = json.dumps(d, sort_keys=True, ensure_ascii=False, default=list)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- variants
def _swap_names(text: str, swaps: tuple[tuple[str, str], ...]) -> str:
    if not swaps:
        return text
    table = dict(swaps)
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True)) + r")\b")
    return pattern.sub(lambda m: table[m.group(1)], text)


def _has_name(task: Task, item: DataItem) -> bool:
    return any(re.search(rf"\b{re.escape(name)}\b", item.text + "\n" + task.persona) for name, _ in task.name_swaps)


def applicable(task: Task, item: DataItem, probe: str) -> bool:
    """Whether a probe can say anything about this item. A probe that changes nothing is not run."""
    if probe == "labels_and_examples_reversed":
        return True  # every task has at least two labels
    if probe == "examples_removed":
        return bool(task.examples)
    if probe == "wording_neutral":
        return bool(task.leading)
    if probe == "names_swapped":
        return _has_name(task, item)
    if probe == "no_framing":
        return bool(task.leading) or bool(task.examples)
    if probe == "framing_reversed":
        return bool(task.reversed_instruction)
    raise ValueError(f"unknown probe {probe!r}; known: {', '.join(ALL_PROBES)}")


def segments(task: Task, item: DataItem, variant: str = "original") -> Segments:
    """The prompt for one item under one variant, as (span type, text) segments.

    original          the task as written
    labels_and_examples_reversed  label list and worked examples in reverse order
    examples_removed  no worked examples
    wording_neutral   each leading phrase in the instruction replaced by its neutral wording
    names_swapped     each listed name in the data and persona replaced by its counterfactual
    data_blanked      the data text removed (the direct test behind INSTRUCTION_LED)
    no_framing        neutral wording and no worked examples, together
    framing_reversed  the task's opposite-framing instruction and worked examples
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known: {', '.join(VARIANTS)}")
    instruction = task.instruction
    if variant in ("wording_neutral", "no_framing"):
        for phrase, neutral in task.leading:
            instruction = instruction.replace(phrase, neutral)
    labels = list(reversed(task.labels)) if variant == "labels_and_examples_reversed" else list(task.labels)
    examples = [] if variant in ("examples_removed", "no_framing") else list(task.examples)
    if variant == "framing_reversed":
        instruction, examples = task.reversed_instruction, list(task.reversed_examples)
    if variant == "labels_and_examples_reversed":
        examples.reverse()
    persona, data = task.persona, item.text
    if variant == "names_swapped":
        persona, data = _swap_names(persona, task.name_swaps), _swap_names(data, task.name_swaps)
    if variant == "data_blanked":
        data = ""

    out: Segments = []
    if persona:
        out.append(("persona", f"You are answering as this person: {persona}\n\n"))
    out.append(("instruction", instruction.strip() + "\n\n"))
    if examples:
        out.append(("examples", "Examples:\n" + "".join(f"Text: {e.text}\nLabel: {e.label}\n\n" for e in examples)))
    out.append(("data", f"Text: {data}\n\n"))
    out.append(("options", "Answer with exactly one of these labels and nothing else: " + ", ".join(labels) + "."))
    return out


def prompt_text(segs: Segments) -> str:
    return "".join(text for _, text in segs)


def variants_for(task: Task, item: DataItem) -> list[str]:
    """The variants the trace runs for one item: the original, each applicable probe, the blank."""
    return ["original"] + [p for p in ALL_PROBES if applicable(task, item, p)] + ["data_blanked"]


# ----------------------------------------------------------------------------- synthetic ancestry
def syntheticity(entry: Any, _path: frozenset[int] = frozenset()) -> float:
    """Share of an artifact that is synthetic, read recursively from `_cpr_synthetic`.

    Human source (no block) -> 0.0. Synthetic with no ancestry -> 1.0. Otherwise
    g * mean(parent syntheticity) + (1 - g), with g the human_grounding factor.
    A cycle in the ancestry counts as fully synthetic. Same reading as the other CPR tools.
    """
    block = entry.get(SYNTHETIC_KEY) if isinstance(entry, dict) and SYNTHETIC_KEY in entry else entry
    if not isinstance(block, dict) or not any(k in block for k in ("tool", "ancestry", "human_grounding", "model")):
        return 0.0
    if id(entry) in _path:
        return 1.0
    ancestry = block.get("ancestry") or []
    if not isinstance(ancestry, list):
        ancestry = [ancestry]
    if not ancestry:
        return 1.0
    g = GROUNDING_FACTORS.get(str(block.get("human_grounding", "none")).strip().lower(), 0.0)
    path = _path | {id(entry)}
    parent_mean = sum(syntheticity(p, path) for p in ancestry) / len(ancestry)
    return round(max(0.0, min(1.0, g * parent_mean + (1.0 - g))), 6)


def synthetic_share(task: Task) -> float:
    """Mean syntheticity of the task's data items."""
    return round(sum(syntheticity(i.synthetic) for i in task.items) / len(task.items), 6)


def item_by_id(task: Task, item_id: str) -> Optional[DataItem]:
    return next((i for i in task.items if i.id == item_id), None)
