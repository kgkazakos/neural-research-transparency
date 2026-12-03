import pytest

from neural_research_transparency.engine import RULES, analyze, check, guardrails
from neural_research_transparency.models import Finding, Thresholds

from helpers import TASK_DOC, item, probe, task, trace, watch

TH = Thresholds()


def rules(findings):
    return [(f.rule_id, f.severity, f.location) for f in findings]


def test_quiet_trace_fires_nothing():
    assert check(task(), trace([item("q1"), item("q2")])) == []


# --- INSTRUCTION_LED: the direct test is the basis; attribution is supporting evidence only
def test_instruction_led_high_when_blanking_confirms():
    t = trace([item(blank=probe(shift=TH.blank_confirm_shift - 0.01))])
    (f,) = check(task(), t)
    assert (f.rule_id, f.severity) == ("INSTRUCTION_LED", "high")
    assert f.evidence["data_attribution_approx"] == 0.5 and "Approximate attribution" in f.message


def test_instruction_led_medium_when_label_holds_but_distribution_moves():
    t = trace([item(blank=probe(shift=TH.blank_confirm_shift))])
    assert rules(check(task(), t)) == [("INSTRUCTION_LED", "medium", "q1")]


def test_low_attribution_alone_never_fires_instruction_led():
    t = trace([item(data_share=0.01, blank=probe(label="delight", shift=0.5, flipped=True))])
    assert check(task(), t) == []


# --- the four perturbation probes
@pytest.mark.parametrize("probe_name,rule", [("examples_removed", "EXAMPLE_ECHO"), ("labels_and_examples_reversed", "ORDER_SENSITIVE"),
                                             ("wording_neutral", "LEADING_WORDING"), ("names_swapped", "NAME_SENSITIVE")])
def test_probe_rules_at_the_threshold(probe_name, rule):
    def run(p):
        probes = {probe_name: p}
        return rules(check(task(), trace([item(probes=probes)])))

    assert run(probe(label="confusion", shift=0.4, flipped=True)) == [(rule, "high", "q1")]
    assert run(probe(shift=TH.probe_shift)) == [(rule, "medium", "q1")]
    assert run(probe(shift=TH.probe_shift - 0.01)) == []
    assert run(None) == []  # not applicable to this item


# --- watchlist features
def test_watchlist_finding_only_when_ablation_moves_the_label():
    w = [watch(ablation_shift=TH.ablation_shift, index=3), watch(ablation_shift=TH.ablation_shift - 0.01, index=4)]
    fs = check(task(), trace([item(watch=w)]))
    assert rules(fs) == [("WATCHLIST_CAUSAL", "medium", "q1")]
    assert "feature 3 (agreement)" in fs[0].message and fs[0].evidence["feature"] == 3
    assert "label" not in " ".join(f"{k}" for k in fs[0].evidence)  # no proposed label in a finding


def test_features_that_fired_without_effect_go_to_the_reference_table():
    w = [watch(ablation_shift=0.0, index=4, activation=300.0, fires_above=200.0),  # fired, no effect: listed
         watch(ablation_shift=0.0, index=5, activation=150.0, fires_above=200.0),  # under its cutoff: not listed
         watch(ablation_shift=0.5, index=6)]  # moved the label: a finding, not listed
    r = analyze(task(), trace([item(watch=w)]))
    assert [x["feature"] for x in r.watch_reference] == [4]
    assert r.watch_reference[0]["fires_above"] == 200.0
    assert [f.evidence["feature"] for f in r.findings_of("WATCHLIST_CAUSAL")] == [6]


# --- margin, instrument quality, synthetic share
def test_low_margin():
    assert rules(check(task(), trace([item(margin=TH.low_margin - 0.01)]))) == [("LOW_MARGIN", "low", "q1")]
    assert check(task(), trace([item(margin=TH.low_margin)])) == []


def test_sae_under_explains_is_task_level():
    assert rules(check(task(), trace([item()], sae_fve=TH.sae_fve - 0.01))) == [("SAE_UNDER_EXPLAINS", "low", None)]
    assert check(task(), trace([item()], sae_fve=TH.sae_fve)) == []


def test_synthetic_share_above_30_percent():
    syn = {"tool": "persona-gen", "ancestry": []}
    over = task({**TASK_DOC, "items": [{"id": "q1", "text": "a", "_cpr_synthetic": syn}, {"id": "q2", "text": "b"}]})
    assert rules(check(over, trace([item()], t=over))) == [("SYNTHETIC_SHARE", "medium", None)]
    at = task({**TASK_DOC, "items": [{"id": f"q{n}", "text": "a", **({"_cpr_synthetic": syn} if n < 3 else {})}
                                     for n in range(10)]})
    assert check(at, trace([item()], t=at)) == []  # 3 of 10 is not above 30%


# --- thresholds are configurable
def test_thresholds_change_what_fires_and_unknown_keys_are_refused():
    t = trace([item(margin=0.7)])
    assert check(task(), t) == []
    assert rules(check(task(), t, Thresholds.from_dict({"low_margin": 0.75}))) == [("LOW_MARGIN", "low", "q1")]
    with pytest.raises(ValueError, match="unknown threshold"):
        Thresholds.from_dict({"margin": 0.3})


# --- ordering, guardrails, determinism, mismatch
def test_findings_sorted_worst_first_then_rule_then_item_order():
    t = trace([item("q2", margin=0.1), item("q1", blank=probe(shift=0.0))])
    assert rules(check(task(), t)) == [("INSTRUCTION_LED", "high", "q1"), ("LOW_MARGIN", "low", "q2")]


def test_one_guardrail_per_rule_with_where_it_fired():
    t = trace([item("q1", margin=0.1, blank=probe(shift=0.0)), item("q2", margin=0.1)])
    gs = guardrails(check(task(), t))
    assert [g.id for g in gs] == ["INSTRUCTION_LED", "LOW_MARGIN"]
    assert gs[1].text == RULES["LOW_MARGIN"][1] and gs[1].rationale.endswith("q1, q2.")
    assert all(g.origin == "scaffold" for g in gs)


def test_analyze_is_deterministic_and_refuses_a_mismatched_trace():
    t = trace([item(margin=0.1)])
    assert analyze(task(), t).to_dict() == analyze(task(), t).to_dict()
    other = task({**TASK_DOC, "instruction": "Code each quote. Participants were clearly frustrated with setup. "})
    with pytest.raises(ValueError, match="different version of this task"):
        analyze(other, t)
    assert analyze(other, t, allow_mismatch=True).findings


def test_findings_never_claim_correctness_or_the_production_model():
    t = trace([item(margin=0.1, blank=probe(shift=0.0), watch=[watch(ablation_shift=0.5)],
                    probes={p: probe(label="delight", shift=0.5, flipped=True) for p in
                            ("examples_removed", "labels_and_examples_reversed", "wording_neutral", "names_swapped")})],
              sae_fve=0.1)
    text = " ".join(f.message for f in check(task(), t)).lower()
    for word in ("correct", "wrong", "true", "false", "accurate", "your model", "claude", "gpt"):
        assert word not in text


def test_invalid_severity_rejected():
    with pytest.raises(ValueError):
        Finding(rule_id="X", severity="critical", message="m")


def test_label_off_format_suppresses_every_other_item_rule():
    it = item(margin=0.01, blank=probe(shift=0.0), watch=[watch(ablation_shift=0.9)],
              probes={"labels_and_examples_reversed": probe(label="delight", shift=0.9, flipped=True)})
    off = it.__class__(**{**it.__dict__, "label_mass": TH.min_label_mass - 0.01})
    assert rules(check(task(), trace([off]))) == [("LABEL_OFF_FORMAT", "low", "q1")]
    on = it.__class__(**{**it.__dict__, "label_mass": TH.min_label_mass})
    assert "LABEL_OFF_FORMAT" not in {f.rule_id for f in check(task(), trace([on]))}
