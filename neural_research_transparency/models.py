"""Data models and paradigm constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

TOOL_NAME = "neural-research-transparency"
EXPORT_SCHEMA = "cpr.nrt.export/1"

AI_PARADIGM = "Rule-based"  # TEMPLATE: the roadmap's primary paradigm
AI_PARADIGM_RATIONALE = (
    # TEMPLATE: one paragraph on why this paradigm fits this research task.
    "This skeleton uses a deterministic rule-based core so that every finding is "
    "reproducible and auditable without a model. Replace this paragraph with the "
    "methodological case for the tool's own paradigm."
)

SEVERITIES = ("high", "medium", "low")


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    location: Optional[str] = None

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")


ORIGINS = ("model", "scaffold", "human")


@dataclass(frozen=True)
class Item:
    """One unit of text the researcher reviews. TEMPLATE: rename and extend for the tool."""

    id: str
    text: str
    origin: str = "human"  # model | scaffold | human
    rationale: str = ""  # the model's written rationale, when the model wrote the item

    def __post_init__(self) -> None:
        if self.origin not in ORIGINS:
            raise ValueError(f"origin must be one of {ORIGINS}, got {self.origin!r}")


ACTIONS = ("accept", "revise", "reject")
SOURCES = ("researcher", "model")


@dataclass(frozen=True)
class Decision:
    """The researcher's decision on one item. Every CPR tool ends in one, so the export always
    records it: accepted, revised (with the revised text) or rejected, with any instruction."""

    item_id: str
    action: str  # accept | revise | reject
    origin: str = "human"  # origin of the item decided on
    text: Optional[str] = None  # the revised text, for revise
    source: str = "researcher"  # who wrote a revision: researcher, or model at the researcher's instruction
    instruction: str = ""  # what the researcher asked the model for
    model: Optional[str] = None  # the model that wrote a model revision
    decided_at: Optional[str] = None

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {self.action!r}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        if (self.action == "revise") != (self.text is not None):
            raise ValueError(f"{self.action} on {self.item_id}: only a revise carries text")
        if self.source == "model" and not self.instruction:
            raise ValueError(f"a model revision of {self.item_id} records the instruction that asked for it")


@dataclass
class Report:
    tool: str
    version: str
    items: list[Item] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    # Enrichment is additive and separate from computed values. None when --no-llm or on failure.
    enrichment: Optional[str] = None
    model: Optional[str] = None  # the model id behind any model output; None for --no-llm
    effort: Optional[str] = None  # the reasoning effort sent; None when not sent (--no-llm, non-reasoning model)
    # Token totals for the model calls: calls, input_tokens, output_tokens, reasoning_tokens.
    usage: Optional[dict[str, int]] = None
    # What went wrong when a model call failed or its reply was unusable. Never swallowed.
    model_note: Optional[str] = None
    decisions: list[Decision] = field(default_factory=list)  # in item order
    # Optional ids carried into the export's friction events. TEMPLATE: map from the tool's input.
    study_id: str = ""
    researcher_id: str = ""

    def findings_for(self, item_id: str) -> list[Finding]:
        return [f for f in self.findings if f.location == item_id]

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for f in self.findings if f.severity == s) for s in SEVERITIES}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["counts"] = self.counts()
        return d
