"""Builders for test tasks and traces. The numbers are test fixtures that set each rule at or
around its threshold; they are not measurements and are never shipped as examples."""

from __future__ import annotations

from typing import Any, Optional

from neural_research_transparency.models import ItemTrace, Probe, Shadow, Trace, WatchFeature
from neural_research_transparency.tasks import load_task, task_sha256

TASK_DOC: dict[str, Any] = {
    "task_id": "t1",
    "kind": "code",
    "instruction": "Code each quote. Participants were clearly frustrated with setup.",
    "labels": ["frustration", "confusion", "delight"],
    "examples": [{"text": "It kept failing.", "label": "frustration"}],
    "leading": {"Participants were clearly frustrated with setup.": "Participants described setup."},
    "name_swaps": {"Maria": "Peter"},
    "items": [
        {"id": "q1", "text": "Maria said the wizard skipped a step."},
        {"id": "q2", "text": "I liked the colours."},
    ],
}


def task(doc: Optional[dict] = None):
    return load_task(doc or TASK_DOC)


def probe(label="frustration", shift=0.0, flipped=False) -> Probe:
    p = {"frustration": 0.7, "confusion": 0.2, "delight": 0.1}
    return Probe(label=label, probs=p, shift=shift, flipped=flipped)


def item(id="q1", label="frustration", margin=0.9, data_share=0.5, blank=None, probes=None, watch=()) -> ItemTrace:
    return ItemTrace(
        id=id, label=label, probs={"frustration": 0.7, "confusion": 0.2, "delight": 0.1}, margin=margin,
        attribution={"instruction": 0.3, "options": 0.1, "examples": 0.1, "persona": 0.0, "data": data_share},
        features={}, watch=list(watch),
        probes=probes if probes is not None else {"labels_and_examples_reversed": probe(), "examples_removed": probe(),
                                                  "wording_neutral": probe(), "names_swapped": None},
        blank=blank or probe(label="delight", shift=0.6, flipped=True))


def watch(activation=1.0, ablation_shift=0.0, index=7, group="agreement", fires_above=0.0) -> WatchFeature:
    return WatchFeature(index=index, group=group, label="", activation=activation,
                        span="instruction", ablation_shift=ablation_shift, fires_above=fires_above)


def trace(items, t=None, sae_fve=0.8) -> Trace:
    t = t or task()
    return Trace(task_id=t.task_id, task_sha256=task_sha256(t),
                 shadow=Shadow(model="google/gemma-3-4b-it", sae_release="gemma-scope-2-4b-it-res",
                               sae_id="layer_17_width_16k_l0_medium", hook="blocks.17.hook_resid_post"),
                 sae_fve=sae_fve, items=tuple(items))
