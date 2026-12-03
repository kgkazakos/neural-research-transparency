from neural_research_transparency.measures import distributions, summary

from helpers import item, probe, trace, watch


def test_summary_quantiles():
    s = summary([0.0, 0.1, 0.2, 0.3, 0.4])
    assert (s["n"], s["min"], s["median"], s["max"], s["p25"]) == (5, 0.0, 0.2, 0.4, 0.1)
    assert summary([]) == {"n": 0}


def test_distributions_count_changes_and_split_held_shifts():
    t = trace([item("q1", blank=probe(shift=0.1), watch=[watch(ablation_shift=0.3), watch(activation=0, ablation_shift=0.9)],
                    probes={"labels_and_examples_reversed": probe(label="delight", shift=0.5, flipped=True),
                            "examples_removed": probe(shift=0.05), "wording_neutral": None, "names_swapped": None}),
               item("q2")])
    d = distributions([t])
    assert d["label_changes"]["blank"] == {"held": 1, "changed": 1}
    assert d["label_changes"]["labels_and_examples_reversed"] == {"changed": 1, "held": 1, "not_applicable": 0}
    assert d["label_changes"]["wording_neutral"]["not_applicable"] == 1
    assert d["values"]["blank_shift_when_label_held"]["values"] == [0.1]
    assert d["values"]["watch_ablation_shift_when_fired"]["values"] == [0.3]  # a feature that did not fire is left out
