"""UI state for the Streamlit app, kept free of Streamlit so it can be tested directly.

The store maps an item id to the researcher's Decision. Nothing the engine computed is
changed here: a revision is stored next to the item, and the shown text is derived.
"""

from __future__ import annotations

import colorsys
import dataclasses
import difflib
import re
from typing import Callable, Optional

from .engine import final_items
from .models import PROBES, Decision, Finding, Item, ItemTrace, Shadow

# ----------------------------------------------------------------------------- theme
ACCENT = "#2b4c9b"  # Frame B accent. The one place it is set; tests/test_theme.py
# checks .streamlit/config.toml against it and prints the values to paste there.


def _rgb(hex_: str) -> tuple[float, float, float]:
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(max(0.0, min(1.0, c)) * 255):02x}" for c in rgb)


def _hls(hex_: str, light: Optional[float] = None, sat: Optional[float] = None) -> str:
    h, l, s = colorsys.rgb_to_hls(*_rgb(hex_))
    return _hex(colorsys.hls_to_rgb(h, l if light is None else light, s if sat is None else sat))


def _mix(a: str, b: str, t: float) -> str:
    """t of the way from a to b."""
    return _hex(tuple(x + (y - x) * t for x, y in zip(_rgb(a), _rgb(b))))


def dark_accent(accent: str = ACCENT) -> str:
    """The accent lightened for dark mode, so it keeps contrast on the dark background."""
    _, l, s = colorsys.rgb_to_hls(*_rgb(accent))
    return _hls(accent, light=max(l, 0.6), sat=min(s * 1.25, 0.55))


LIGHT = {"bg": "#fbfaf8", "surface": "#ffffff", "soft": "#f2eee6", "text": "#1f1d1a", "body": "#34312c",
         "muted": "#7d776d", "rule": "#ebe6dc", "high": "#9b2c2c", "medium": "#a8701c", "low": "#8a8478",
         "ins": "#e6f1e8", "ins-text": "#1f5130", "del": "#f7e4e2", "del-text": "#8a2b24",
         "tip": "#26242b", "tip-text": "#f4f1eb"}
DARK = {"bg": "#16151b", "surface": "#1d1c23", "soft": "#211f27", "text": "#e8e5de", "body": "#d6d2c9",
        "muted": "#9a948a", "rule": "#2e2c35", "high": "#f08a80", "medium": "#e8b061", "low": "#9a948a",
        "ins": "#1e3426", "ins-text": "#a8dcb5", "del": "#3a2224", "del-text": "#f3a9a1",
        "tip": "#ece9e2", "tip-text": "#1d1c23"}


def theme_tokens(accent: str = ACCENT) -> tuple[dict[str, str], dict[str, str]]:
    """(light, dark) CSS tokens. Only the accent varies by tool."""
    da = dark_accent(accent)
    light = {**LIGHT, "accent": accent, "accent-text": accent, "accent-tint": _mix(accent, LIGHT["bg"], 0.9)}
    dark = {**DARK, "accent": da, "accent-text": _hls(da, light=0.8), "accent-tint": _mix(da, DARK["bg"], 0.8)}
    return light, dark


def theme_css(accent: str = ACCENT) -> str:
    """:root tokens for light, overridden for a dark system setting."""
    light, dark = theme_tokens(accent)
    decl = lambda t: " ".join(f"--{k}: {v};" for k, v in t.items())  # noqa: E731
    return f":root {{ {decl(light)} }}\n@media (prefers-color-scheme: dark) {{ :root {{ {decl(dark)} }} }}"


# ----------------------------------------------------------------------------- decisions
STATUS_MARK = {"undecided": "○", "accept": "✓", "revise": "✎", "reject": "✕"}
STATUS_WORD = {"undecided": "undecided", "accept": "accepted", "revise": "revised", "reject": "rejected"}


Store = dict[str, Decision]


def status(store: Store, item: Item) -> str:
    d = store.get(item.id)
    return d.action if d else "undecided"


def record(store: Store, item: Item, action: str, text: Optional[str] = None, source: str = "researcher",
           instruction: str = "", decided_at: Optional[str] = None, model: Optional[str] = None) -> Store:
    """A new store with the decision recorded. A revision that changes nothing is an accept."""
    if action == "revise" and (text is None or text == item.text):
        action, text, source, instruction, model = "accept", None, "researcher", "", None
    out = dict(store)
    out[item.id] = Decision(item.id, action, item.origin, text if action == "revise" else None, source,
                            instruction, model if source == "model" else None, decided_at)
    return out


def decisions(items: list[Item], store: Store) -> list[Decision]:
    """The store as the report's decision list, in item order: what the export records."""
    return [store[i.id] for i in items if i.id in store]


def clear(store: Store, item: Item) -> Store:
    out = dict(store)
    out.pop(item.id, None)
    return out


def shown(store: Store, item: Item) -> Item:
    """The item as the researcher has it now: the revision if there is one."""
    d = store.get(item.id)
    return dataclasses.replace(item, text=d.text) if d and d.action == "revise" else item


def progress(store: Store, items: list[Item]) -> tuple[int, int]:
    return sum(1 for i in items if i.id in store), len(items)


def next_undecided(items: list[Item], store: Store, current: Optional[str]) -> Optional[str]:
    """The next undecided item after `current`, wrapping round; None when all are decided."""
    ids = [i.id for i in items]
    start = ids.index(current) + 1 if current in ids else 0
    for iid in ids[start:] + ids[:start]:
        if iid not in store:
            return iid
    return None


def decided_items(items: list[Item], store: Store) -> list[Item]:
    """The accepted and revised items, as shown, in order. Rejected and undecided are left out."""
    return final_items(items, decisions(items, store))


# ----------------------------------------------------------------------------- provenance
ORIGIN_CODE = {"model": "M", "scaffold": "S", "human": "Y"}
SOURCE_CODE = {"researcher": "R", "model": "A"}
PROVENANCE_LEGEND = {"M": "model", "S": "scaffold", "Y": "yours", "R": "revised by you",
                     "A": "revised by the model at your instruction"}


def provenance(store: Store, item: Item) -> str:
    """One letter, so provenance never relies on colour alone."""
    d = store.get(item.id)
    if d and d.action == "revise":
        return SOURCE_CODE[d.source]
    return ORIGIN_CODE[item.origin]


# ----------------------------------------------------------------------------- inline findings
_SEV_RANK = {"high": 0, "medium": 1, "low": 2}
SpanOf = Callable[[str, str], Optional[tuple[int, int]]]


def flag_segments(text: str, findings: list[Finding],
                  span_of: Optional[SpanOf] = None) -> list[tuple[str, list[Finding]]]:
    """Split `text` into (piece, findings covering it), worst first.

    `span_of(rule_id, text)` gives a phrase-level rule's span (engine.rule_span); any other
    finding covers the whole text. Empty text with findings yields one empty covered piece.
    """
    if not findings:
        return [(text, [])]
    spans = []
    for f in findings:
        sp = (span_of(f.rule_id, text) if span_of else None) or (0, len(text))
        spans.append((sp[0], sp[1], f))
    if not text:
        return [("", sorted((f for _, _, f in spans), key=lambda f: _SEV_RANK[f.severity]))]
    cuts = sorted({0, len(text), *[a for a, _, _ in spans], *[b for _, b, _ in spans]})
    out: list[tuple[str, list[Finding]]] = []
    for a, b in zip(cuts, cuts[1:]):
        if a == b:
            continue
        cover = sorted((f for x, y, f in spans if x <= a and b <= y), key=lambda f: _SEV_RANK[f.severity])
        if out and [id(f) for f in out[-1][1]] == [id(f) for f in cover]:
            out[-1] = (out[-1][0] + text[a:b], cover)
        else:
            out.append((text[a:b], cover))
    return out


# ----------------------------------------------------------------------------- diff
_TOKEN = re.compile(r"\s+|[^\s]+")


def word_diff(a: str, b: str) -> list[tuple[str, str]]:
    """("same" | "del" | "ins", text) segments turning a into b, word by word."""
    ta, tb = _TOKEN.findall(a or ""), _TOKEN.findall(b or "")
    out: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(("same", "".join(ta[i1:i2])))
        else:
            if i2 > i1:
                out.append(("del", "".join(ta[i1:i2])))
            if j2 > j1:
                out.append(("ins", "".join(tb[j1:j2])))
    return out


def findings_delta(before: list[Finding], after: list[Finding]) -> list[tuple[str, Finding]]:
    """("gone" | "new" | "kept", finding), matched on rule id and location."""
    kb = {(f.rule_id, f.location) for f in before}
    ka = {(f.rule_id, f.location) for f in after}
    out = [("gone", f) for f in before if (f.rule_id, f.location) not in ka]
    out += [("new", f) for f in after if (f.rule_id, f.location) not in kb]
    out += [("kept", f) for f in after if (f.rule_id, f.location) in kb]
    return out


# ----------------------------------------------------------------------------- trace display
PROBE_NAMES = {"data_blanked": "data blanked", "labels_and_examples_reversed": "labels and examples reversed",
               "examples_removed": "examples removed", "wording_neutral": "wording neutral",
               "names_swapped": "names swapped", "no_framing": "no framing",
               "framing_reversed": "framing reversed"}
SPAN_ORDER = ("persona", "instruction", "examples", "data", "options")


def attribution_text(it: ItemTrace) -> str:
    """Approximate attribution shares as numbers, in prompt order."""
    return " · ".join(f"{k} {it.attribution[k]:.2f}" for k in SPAN_ORDER if k in it.attribution)


def probe_rows(it: ItemTrace) -> list[tuple[str, str, str]]:
    """(variant, what the shadow model did, the shift) for the direct test and each probe that ran."""
    rows = [("data_blanked", ("label held: " if not it.blank.flipped else "label changed to ") + it.blank.label,
             f"{it.blank.shift:.2f}")]
    for p in PROBES:
        pr = it.probes.get(p)
        if pr is None:
            rows.append((p, "not applicable", ""))
        else:
            rows.append((p, ("label held: " if not pr.flipped else "label changed to ") + pr.label, f"{pr.shift:.2f}"))
    return rows


def neuronpedia_url(shadow: Optional[Shadow], index: int) -> Optional[str]:
    from .labels import feature_url

    return feature_url(shadow.neuronpedia, index) if shadow else None
