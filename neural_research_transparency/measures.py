"""Distributions of the measured values across recorded traces, and feature listings.

Thresholds are set from these distributions, not guessed: `nrt measures` prints each value's
spread across the example items so a threshold can be placed against real data.
"""

from __future__ import annotations

from typing import Any, Optional

from .models import PROBES, Trace


def _quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    v = sorted(values)
    out: dict[str, Any] = {"n": len(v), "min": v[0], "max": v[-1]}
    for name, q in (("p10", 0.1), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p90", 0.9)):
        out[name] = _quantile(v, q)
    out["values"] = v
    return {k: (round(x, 4) if isinstance(x, float) else ([round(y, 4) for y in x] if isinstance(x, list) else x))
            for k, x in out.items()}


def distributions(traces: list[Trace]) -> dict[str, Any]:
    """Each measured value across every item of every trace. Flips are counted, shifts summarised."""
    vals: dict[str, list[float]] = {"label_mass": [], "margin": [], "data_attribution_approx": [], "blank_shift": [],
                                    "blank_shift_when_label_held": [], "watch_ablation_shift_when_fired": [],
                                    "sae_fve": [t.sae_fve for t in traces]}
    counts: dict[str, dict[str, int]] = {"blank": {"held": 0, "changed": 0}}
    for p in PROBES:
        vals[f"{p}_shift"] = []
        vals[f"{p}_shift_when_label_held"] = []
        counts[p] = {"changed": 0, "held": 0, "not_applicable": 0}
    for t in traces:
        for it in t.items:
            vals["label_mass"].append(it.label_mass)
            vals["margin"].append(it.margin)
            vals["data_attribution_approx"].append(it.attribution.get("data", 0.0))
            vals["blank_shift"].append(it.blank.shift)
            counts["blank"]["changed" if it.blank.flipped else "held"] += 1
            if not it.blank.flipped:
                vals["blank_shift_when_label_held"].append(it.blank.shift)
            for p in PROBES:
                pr = it.probes.get(p)
                if pr is None:
                    counts[p]["not_applicable"] += 1
                    continue
                vals[f"{p}_shift"].append(pr.shift)
                counts[p]["changed" if pr.flipped else "held"] += 1
                if not pr.flipped:
                    vals[f"{p}_shift_when_label_held"].append(pr.shift)
            vals["watch_ablation_shift_when_fired"] += [w.ablation_shift for w in it.watch if w.activation > 0]
    return {"traces": [{"task_id": t.task_id, "items": len(t.items), "shadow": t.shadow.model} for t in traces],
            "values": {k: summary(v) for k, v in vals.items()}, "label_changes": counts}


def distributions_text(d: dict[str, Any]) -> str:
    out = ["Traces: " + ", ".join(f"{t['task_id']} ({t['items']} items, {t['shadow']})" for t in d["traces"]), ""]
    out.append(f"{'value':38} {'n':>3} {'min':>7} {'p10':>7} {'p25':>7} {'median':>7} {'p75':>7} {'p90':>7} {'max':>7}")
    for k, s in d["values"].items():
        if not s["n"]:
            out.append(f"{k:38} {0:>3}")
            continue
        out.append(f"{k:38} {s['n']:>3} " + " ".join(f"{s[q]:>7.3f}" for q in ("min", "p10", "p25", "median", "p75", "p90", "max")))
    out += ["", "Label changes (counts of items):"]
    for k, c in d["label_changes"].items():
        out.append(f"  {k:18} " + " · ".join(f"{n} {w.replace('_', ' ')}" for w, n in c.items()))
    return "\n".join(out)


def features_text(t: Trace, item_id: Optional[str] = None, names=None) -> str:
    """Features with their Neuronpedia links. `names` (labels.Labels) adds proposed labels:
    machine-written descriptions fetched from Neuronpedia, not verified ones."""
    from .labels import feature_url

    np_id = t.shadow.neuronpedia
    if item_id is None:
        idx = [w.index for it in t.items for w in it.watch if w.activation > 0]
    else:
        it = next((i for i in t.items if i.id == item_id), None)
        if it is None:
            raise KeyError(f"no item {item_id!r} in the trace")
        idx = [f.index for fs in it.features.values() for f in fs]
    if names is not None:
        names.prefetch(idx)

    def label(i: int) -> str:
        lab = names.get(i) if names is not None else ""
        return f"proposed label '{lab}'" if lab else "no proposed label fetched"

    out = [f"{t.shadow.model} · {t.shadow.sae_release}/{t.shadow.sae_id}",
           "Proposed labels are machine-written (Neuronpedia), fetched for display, not verified."]
    if names is not None and names.failed:
        out.append(f"Note: {names.failed} proposed labels could not be fetched from Neuronpedia.")
    if item_id is None:
        for it in t.items:
            fired = [w for w in it.watch if w.activation > 0]
            out.append(f"{it.id}: " + ("; ".join(f"#{w.index} {w.group}, {label(w.index)}, act {w.activation:.2f} on "
                                                 f"{w.span}, ablation shift {w.ablation_shift:.3f}" for w in fired)
                                       or "no watchlist feature fired"))
        return "\n".join(out)
    for span, feats in it.features.items():
        out.append(f"{span}:")
        out += [f"  #{f.index:<6} {f.activation:8.2f}  {label(f.index)}  {feature_url(np_id, f.index) or ''}" for f in feats]
    return "\n".join(out)
