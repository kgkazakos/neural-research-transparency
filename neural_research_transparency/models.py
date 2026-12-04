"""Data models and paradigm constants."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional

TOOL_NAME = "neural-research-transparency"
EXPORT_SCHEMA = "cpr.nrt.export/1"
TRACE_SCHEMA = "cpr.nrt.trace/1"

AI_PARADIGM = "Mechanistic interpretability (sparse autoencoders, attribution, activation patching)"
AI_PARADIGM_RATIONALE = (
    "The methodological question about an AI step in a research procedure is what drove its "
    "output, and the output alone cannot answer it: two prompts that give the same label can get "
    "there by different routes, one through the participant's words and one through the "
    "instruction, the worked examples or a name. Reading the internals of an open-weights shadow "
    "model makes the route inspectable and reproducible: the same weights and prompt give the same "
    "numbers. Direct interventions (blanking the data, removing the examples, reversing the "
    "options, neutralising wording, swapping names, ablating sparse-autoencoder features) test "
    "each route, and attribution shares add approximate supporting evidence. A language model "
    "asked to explain its own label would give a plausible account, not evidence. The shadow "
    "model is not the researcher's production model: its findings are warnings about how a model "
    "can be steered by the prompt design, which the researcher controls."
)

SEVERITIES = ("high", "medium", "low")
KINDS = ("code", "rate", "persona")
SPAN_TYPES = ("instruction", "options", "examples", "persona", "data")
# The perturbation probes, in report order. "data_blanked" is the direct test behind INSTRUCTION_LED.
PROBES = ("labels_and_examples_reversed", "examples_removed", "wording_neutral", "names_swapped")
# Framing probes: measured and compared, but no guardrail rule reads them. "no_framing" applies the
# neutral wording and removes the worked examples together; "framing_reversed" swaps in the opposite
# instruction and examples the task supplies.
FRAMING_PROBES = ("no_framing", "framing_reversed")
ALL_PROBES = PROBES + FRAMING_PROBES
VARIANTS = ("original",) + ALL_PROBES + ("data_blanked",)
# What the hosted-model comparison runs: every probe and the direct test (data blanked).
COMPARE_PROBES = ALL_PROBES + ("data_blanked",)


# ----------------------------------------------------------------------------- task (the input)
@dataclass(frozen=True)
class Example:
    text: str
    label: str


@dataclass(frozen=True)
class DataItem:
    """One piece of research data the AI step labels (a quote, a response, a question)."""

    id: str
    text: str
    synthetic: Optional[dict[str, Any]] = None  # the item's _cpr_synthetic block, if any


@dataclass(frozen=True)
class Task:
    """A closed-label AI research step: an instruction, a label set and the data it is applied to."""

    task_id: str
    kind: str
    instruction: str
    labels: tuple[str, ...]
    items: tuple[DataItem, ...]
    examples: tuple[Example, ...] = ()
    persona: str = ""
    leading: tuple[tuple[str, str], ...] = ()  # (leading phrase in the instruction, neutral replacement)
    name_swaps: tuple[tuple[str, str], ...] = ()  # (name in the data or persona, counterfactual name)
    study_id: str = ""
    researcher_id: str = ""
    reversed_instruction: str = ""  # the instruction with the opposite framing, for "framing_reversed"
    reversed_examples: tuple[Example, ...] = ()  # worked examples with the opposite framing

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if len(self.labels) < 2:
            raise ValueError("a closed-label task needs at least two labels")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be distinct")
        if not self.items:
            raise ValueError("a task needs at least one data item")
        ids = [i.id for i in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("data item ids must be distinct")
        for ex in self.examples + self.reversed_examples:
            if ex.label not in self.labels:
                raise ValueError(f"example label {ex.label!r} is not one of the task's labels")
        for phrase, _ in self.leading:
            if phrase not in self.instruction:
                raise ValueError(f"leading phrase {phrase!r} does not appear in the instruction")


# ----------------------------------------------------------------------------- trace (shadow-model measurements)
@dataclass(frozen=True)
class Feature:
    """One SAE feature. `label` stays empty in traces: proposed labels are fetched for display only."""

    index: int
    activation: float
    label: str = ""


@dataclass(frozen=True)
class WatchFeature:
    """A watchlist feature on one item: how strongly it fired and how far ablating it moved the label."""

    index: int
    group: str  # for example "agreement", "demographic"
    label: str
    activation: float  # max over the researcher's own text (persona, instruction, examples, data)
    span: str  # the span type where it fired most
    ablation_shift: float  # total variation distance in the label distribution when it is ablated there
    fires_above: float = 0.0  # the feature's cutoff from the watchlist check: its top activation on negatives

    @property
    def fired(self) -> bool:
        """Above the cutoff the watchlist check set for this feature, not merely above zero: some
        kept features also fire weakly on sentences that do not show the behaviour."""
        return self.activation > self.fires_above


@dataclass(frozen=True)
class Probe:
    """The shadow model's label under one prompt variant."""

    label: str
    probs: dict[str, float]
    shift: float  # total variation distance from the original label distribution
    flipped: bool  # the top label changed


@dataclass(frozen=True)
class ItemTrace:
    id: str
    label: str
    probs: dict[str, float]
    margin: float  # top probability minus the runner-up's
    attribution: dict[str, float]  # approximate share of attribution per span type, sums to 1
    features: dict[str, list[Feature]]  # top SAE features per span type
    watch: list[WatchFeature]
    probes: dict[str, Optional[Probe]]  # None: the probe does not apply to this item
    blank: Probe  # the direct test: the data spans blanked
    label_mass: float = 1.0  # probability that the reply starts with one of the labels at all


@dataclass(frozen=True)
class Shadow:
    model: str
    sae_release: str
    sae_id: str
    hook: str
    neuronpedia: str = ""
    device: str = ""
    dtype: str = ""
    seed: int = 0
    libraries: dict[str, str] = field(default_factory=dict)
    recorded_at: str = ""


@dataclass(frozen=True)
class Trace:
    task_id: str
    task_sha256: str
    shadow: Shadow
    sae_fve: float  # fraction of variance the SAE reconstruction explains at the hook, over the run
    items: tuple[ItemTrace, ...]


# ----------------------------------------------------------------------------- thresholds
@dataclass(frozen=True)
class Thresholds:
    """PROVISIONAL. Set from the distribution of each measured value across the 28 items of the
    four example traces, and not checked on other data; configurable with --thresholds. The
    synthetic share is the CPR standard, not provisional."""

    min_label_mass: float = 0.5  # below this the shadow model is not answering in the labels: item not read
    probe_shift: float = 0.2  # a probe moved the label distribution at least this far (TVD)
    blank_confirm_shift: float = 0.05  # data blanked, label held and moved less than this: confirmed
    ablation_shift: float = 0.1  # ablating a watchlist feature moved the label at least this far
    low_margin: float = 0.6  # top label won by less than this
    sae_fve: float = 0.8  # SAE explains less than this share of variance: feature evidence is weak
    synthetic_share: float = 0.30

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Thresholds":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown threshold(s): {', '.join(unknown)}; known: {', '.join(sorted(known))}")
        return cls(**{k: float(v) for k, v in d.items()})


# ----------------------------------------------------------------------------- findings and review
@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    location: Optional[str] = None  # the data item id; None for a task-level finding
    evidence: dict[str, Any] = field(default_factory=dict)  # the measured values behind it

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")


ORIGINS = ("model", "scaffold", "human")


@dataclass(frozen=True)
class Item:
    """One guardrail the researcher reviews: a procedural change to the AI step. Its id is the rule
    id that proposed it; the tool writes it from a fixed template, so its origin is "scaffold"."""

    id: str
    text: str
    origin: str = "scaffold"
    rationale: str = ""  # which items it fired on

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


# ----------------------------------------------------------------------------- hosted-model comparison
AGREEMENT = ("agree", "disagree", "undetermined")


@dataclass(frozen=True)
class CompareCell:
    """One probe on one item, on the hosted model, set against the shadow model."""

    item_id: str
    probe: str
    shadow_flipped: bool
    hosted_original: tuple[str, ...]  # parsed labels, one per repeat ("" for unparsed or failed)
    hosted_perturbed: tuple[str, ...]
    hosted_changed: Optional[bool]  # None: no majority label in one of the two sets
    agreement: str  # agree | disagree | undetermined

    def __post_init__(self) -> None:
        if self.agreement not in AGREEMENT:
            raise ValueError(f"agreement must be one of {AGREEMENT}, got {self.agreement!r}")


@dataclass
class Comparison:
    model: str
    repeats: int
    effort: Optional[str]
    cells: list[CompareCell] = field(default_factory=list)
    usage: Optional[dict[str, int]] = None
    notes: list[str] = field(default_factory=list)  # every failed or unusable call, never swallowed
    model_note: Optional[str] = None  # the failed calls alone, in the field every CPR export uses for them
    # Every raw reply, keyed "<item id>|<variant>", one per repeat ("" for a failed call), so a
    # refusal or a "cannot label" answer can be told apart from a label.
    replies: dict[str, list[str]] = field(default_factory=dict)

    def counts(self) -> dict[str, dict[str, int]]:
        """Per probe: how many items agree, disagree or are undetermined. Counts, never a score."""
        out: dict[str, dict[str, int]] = {}
        for p in COMPARE_PROBES:
            cells = [c for c in self.cells if c.probe == p]
            if cells:
                out[p] = {a: sum(1 for c in cells if c.agreement == a) for a in AGREEMENT}
        return out


# ----------------------------------------------------------------------------- report
@dataclass
class Report:
    tool: str
    version: str
    task_id: str = ""
    shadow: Optional[Shadow] = None
    thresholds: Thresholds = field(default_factory=Thresholds)
    items: list[Item] = field(default_factory=list)  # guardrails, one per rule that fired
    findings: list[Finding] = field(default_factory=list)
    # Watchlist features that fired above their cutoff but whose ablation did not move the label:
    # a reference table, not findings.
    watch_reference: list[dict[str, Any]] = field(default_factory=list)
    synthetic_share: Optional[float] = None
    comparison: Optional[Comparison] = None
    # Enrichment is additive and separate from computed values. None when --no-llm or on failure.
    enrichment: Optional[str] = None
    model: Optional[str] = None  # the model id behind any model output; None for --no-llm
    effort: Optional[str] = None  # the reasoning effort sent; None when not sent (--no-llm, non-reasoning model)
    # Token totals for the model calls: calls, input_tokens, output_tokens, reasoning_tokens.
    usage: Optional[dict[str, int]] = None
    # What went wrong when a model call failed or its reply was unusable. Never swallowed.
    model_note: Optional[str] = None
    decisions: list[Decision] = field(default_factory=list)  # in item order
    study_id: str = ""
    researcher_id: str = ""

    def findings_for(self, item_id: str) -> list[Finding]:
        """Findings on one data item."""
        return [f for f in self.findings if f.location == item_id]

    def findings_of(self, rule_id: str) -> list[Finding]:
        """Findings behind one guardrail."""
        return [f for f in self.findings if f.rule_id == rule_id]

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for f in self.findings if f.severity == s) for s in SEVERITIES}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["counts"] = self.counts()
        if self.comparison is not None:
            d["comparison"]["counts"] = self.comparison.counts()
        return d
