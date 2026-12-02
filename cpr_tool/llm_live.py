"""Streaming and revise by asking, for LLM-paradigm tools.

TEMPLATE: LLM-paradigm tools only. A non-LLM tool deletes this file, app_live.py,
tests/test_llm_live.py, tests/test_app_live.py and every block between "TEMPLATE: LLM-only
begin" and "TEMPLATE: LLM-only end" (/new-tool does this). An LLM tool keeps them and
removes only the marker lines.

The model writes items one JSON object per line, so each item is shown and checked as it
arrives. At the researcher's instruction the model proposes a revision of one item; the
engine checks the item before and after, and nothing changes until the researcher accepts.
Any score, grade or confidence the model returns is ignored.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from . import llm
from . import ui_state as us
from .engine import check_items
from .models import Finding, Item, Report


# ----------------------------------------------------------------------------- streaming
@dataclass
class StreamEvent:
    """One step of a streamed draft: "progress" (text arriving for `item_id`), "item" (a complete
    item), "done", or "failed" (with a reason)."""

    kind: str
    item: Optional[Item] = None
    item_id: str = ""
    reason: str = ""


def build_stream_prompt(report: Report) -> str:
    """TEMPLATE: the tool's drafting prompt. Ask for a written rationale as part of the
    deliverable, never for the model's own deliberation: that wording is refused."""
    lines = [f"- {i.id}: {i.text or '(empty)'}" for i in report.items]
    return "\n".join([
        "You are drafting material for a human researcher, who will accept, revise or reject each item.",
        "Rewrite each input field below as one clear sentence. Do not invent data or citations, and do "
        "not say whether any claim is true.",
        "",
        "Input:",
        *lines,
        "",
        "Write one JSON object per line and nothing else, in the order of the input:",
        '{"id": "<field>", "text": "<the sentence>", "rationale": "<why this wording, one sentence>"}',
    ])


def _stream_model(prompt: str, model: str) -> Iterator[str]:
    """Yield text chunks from a streamed completion. Raises ModelRefused on a refusal."""
    import litellm  # lazy: --no-llm paths never import it

    with llm._silenced():
        it = iter(litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                     max_tokens=llm.MAX_TOKENS, stream=True))
    got_text = False
    while True:
        # Silence each fetch, never the consumer: a generator suspended inside redirect_stdout
        # would swallow the caller's own output.
        with llm._silenced():
            try:
                chunk = next(it)
            except StopIteration:
                break
        choice = chunk["choices"][0]
        delta = llm._get(choice, "delta")
        text = llm._get(delta, "content") if delta else None
        if text:
            got_text = True
            yield text
        if llm._get(choice, "finish_reason") in ("content_filter", "refusal") and not got_text:
            raise llm.ModelRefused(f"refused ({llm._get(choice, 'finish_reason')})")
    if not got_text:
        raise llm.ModelRefused("empty reply")


_ID_IN_PROGRESS = re.compile(r'"id"\s*:\s*"([^"]+)"')


def _item(obj: Any, n: int) -> Optional[Item]:
    if not isinstance(obj, dict):
        return None
    text = obj.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    rationale = obj.get("rationale")
    return Item(id=str(obj.get("id") or "").strip() or f"I{n}", text=text.strip(), origin="model",
                rationale=rationale.strip() if isinstance(rationale, str) else "")


def _parse_line(line: str, n: int) -> Optional[Item]:
    line = line.strip().rstrip(",")
    if not line.startswith("{"):
        return None  # fences, prose and blank lines
    try:
        return _item(json.loads(line), n)
    except json.JSONDecodeError:
        return None


def _whole_reply(text: str) -> list[Item]:
    """The fallback: the model ignored the line format and sent one JSON value."""
    m = re.search(r"[\[{].*[\]}]", text or "", re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return []
    objs = data.get("items", [data]) if isinstance(data, dict) else data if isinstance(data, list) else []
    return [it for n, o in enumerate(objs, start=1) if (it := _item(o, n))]


def stream_items(report: Report, model: Optional[str] = None,
                 _chunks: Optional[Iterator[str]] = None) -> Iterator[StreamEvent]:
    """Stream the model's items one by one.

    Yields "progress" while an item's line is arriving, "item" when it is complete, then
    "done", or "failed" with a reason if the model refuses, errors or returns nothing usable.
    Items that already arrived stay valid after a failure. `_chunks` replaces the model in tests.
    """
    model = llm.resolve_model(model)
    buf, whole, seen = "", "", set()

    def emit(item: Optional[Item]) -> Iterator[StreamEvent]:
        if item and item.id not in seen:
            seen.add(item.id)
            yield StreamEvent("item", item=item)

    try:
        for text in (_chunks if _chunks is not None else _stream_model(build_stream_prompt(report), model)):
            buf += text
            whole += text
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                yield from emit(_parse_line(line, len(seen) + 1))
            m = _ID_IN_PROGRESS.search(buf)
            yield StreamEvent("progress", item_id=m.group(1) if m else f"item {len(seen) + 1}")
        yield from emit(_parse_line(buf, len(seen) + 1))
        if not seen:
            for item in _whole_reply(whole):
                yield from emit(item)
        yield StreamEvent("done") if seen else StreamEvent("failed", reason="unusable reply")
    except llm.ModelRefused as exc:
        yield StreamEvent("failed", reason=f"no content: {str(exc)[:160]}")
    except Exception as exc:  # the items already yielded stand
        yield StreamEvent("failed", reason=type(exc).__name__)


def report_from_stream(report: Report, items: list[Item], model: Optional[str]) -> Report:
    """The report with the streamed items leading, verified by the engine."""
    items = list(items)
    return dataclasses.replace(report, items=items, findings=check_items(items), model=llm.resolve_model(model))


# ----------------------------------------------------------------------------- revise by asking
class ModelUnavailable(RuntimeError):
    """No usable proposal: the model failed, refused or replied with nothing usable."""


@dataclass(frozen=True)
class Proposal:
    id: str
    item_id: str
    instruction: str
    model: str
    text: str
    rationale: str = ""
    findings_before: list[Finding] = field(default_factory=list)
    findings_after: list[Finding] = field(default_factory=list)
    status: str = "pending"  # pending | accepted | rejected
    created_at: Optional[str] = None
    decided_at: Optional[str] = None


def build_revise_prompt(report: Report, item: Item, instruction: str, findings: list[Finding]) -> str:
    """TEMPLATE: the tool's revision prompt."""
    flags = [f"- {f.rule_id} ({f.severity}): {f.message}" for f in findings] or ["- none"]
    return "\n".join([
        "A human researcher asks you to revise one item. Change only what the instruction asks for.",
        "Do not invent data or citations, and do not say whether any claim is true.",
        "",
        f"Item {item.id}: {item.text}",
        f"Instruction: {instruction}",
        "Rule-based findings on the item now:",
        *flags,
        "",
        'Return JSON only: {"text": "<the revised item>", "rationale": "<what you changed and why, one sentence>"}',
    ])


def _json_object(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        raise ModelUnavailable("unusable reply")
    return data


def propose(report: Report, item: Item, instruction: str, findings: list[Finding],
            model: Optional[str] = None) -> tuple[str, str]:
    """(revised text, rationale) for one item. Raises ModelUnavailable; never changes the item."""
    model = llm.resolve_model(model)
    try:
        data = _json_object(llm._call_model(build_revise_prompt(report, item, instruction, findings), model))
    except ModelUnavailable:
        raise
    except llm.ModelRefused as exc:
        raise ModelUnavailable(f"no content: {str(exc)[:160]}") from None
    except Exception as exc:
        raise ModelUnavailable(type(exc).__name__) from None
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ModelUnavailable("unusable reply")
    rationale = data.get("rationale")
    return text.strip(), rationale.strip() if isinstance(rationale, str) else ""


def make_proposal(shown_items: list[Item], item_id: str, text: str, rationale: str, instruction: str,
                  model: str, proposals: list[Proposal], now: Optional[str] = None) -> Proposal:
    """A pending proposal with the engine's findings on the item before and after.

    All shown items are checked, so rules that look across items still see the whole set.
    """
    after_items = [dataclasses.replace(i, text=text) if i.id == item_id else i for i in shown_items]
    return Proposal(
        id=f"P{len(proposals) + 1}", item_id=item_id, instruction=instruction, model=model, text=text,
        rationale=rationale,
        findings_before=[f for f in check_items(shown_items) if f.location == item_id],
        findings_after=[f for f in check_items(after_items) if f.location == item_id],
        created_at=now,
    )


def pending(proposals: list[Proposal], item_id: str) -> Optional[Proposal]:
    return next((p for p in reversed(proposals) if p.item_id == item_id and p.status == "pending"), None)


def _replace(proposals: list[Proposal], p: Proposal) -> list[Proposal]:
    return [p if x.id == p.id else x for x in proposals]


def accept_proposal(store: us.Store, proposals: list[Proposal], proposal: Proposal, item: Item,
                    now: Optional[str] = None) -> tuple[us.Store, list[Proposal]]:
    """Record the proposal as the researcher's revision, made by the model at their instruction."""
    store = us.record(store, item, "revise", proposal.text, source="model",
                      instruction=proposal.instruction, decided_at=now, model=proposal.model)
    return store, _replace(proposals, dataclasses.replace(proposal, status="accepted", decided_at=now))


def proposal_events(report: Report, proposals: list[Proposal]) -> list[dict[str, Any]]:
    """One friction event per proposal the researcher accepted or rejected, in the same shape
    as io.friction_events. Rejecting a proposal is not a decision on the item."""
    from .io import event_base  # local: io does not depend on this module

    base = event_base(report)
    return [{**base, "friction_type": "acceptance" if p.status == "accepted" else "rejection",
             "ai_output": p.text, "human_output": "", "ai_model": p.model, "rationale": p.instruction,
             "tags": ["model-proposal", p.item_id], "timestamp": p.decided_at or "",
             "event_id": f"{report.tool}:proposal:{p.id}"}
            for p in proposals if p.status != "pending"]


def reject_proposal(proposals: list[Proposal], proposal: Proposal, now: Optional[str] = None) -> list[Proposal]:
    """The item stays as it was, and stays undecided if it was."""
    return _replace(proposals, dataclasses.replace(proposal, status="rejected", decided_at=now))
