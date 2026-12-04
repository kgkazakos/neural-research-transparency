import pytest

from neural_research_transparency.tasks import (applicable, load_task, prompt_text, segments, synthetic_share,
                                                syntheticity, task_sha256, variants_for)

from helpers import TASK_DOC, task


def _text(t, item, variant):
    return prompt_text(segments(t, item, variant))


def test_original_prompt_has_every_span_in_order():
    t = task()
    spans = [s for s, _ in segments(t, t.items[0])]
    assert spans == ["instruction", "examples", "data", "options"]
    assert "Text: Maria said the wizard skipped a step." in _text(t, t.items[0], "original")


def test_persona_comes_first_when_given():
    t = task({**TASK_DOC, "kind": "persona", "persona": "Maria, a nurse"})
    assert [s for s, _ in segments(t, t.items[0])][0] == "persona"


def test_labels_and_examples_reversed_reverses_labels_and_examples():
    t = task({**TASK_DOC, "examples": [{"text": "a", "label": "frustration"}, {"text": "b", "label": "delight"}]})
    txt = _text(t, t.items[0], "labels_and_examples_reversed")
    assert "delight, confusion, frustration." in txt
    assert txt.index("Text: b") < txt.index("Text: a")


def test_examples_removed_drops_the_examples_span():
    t = task()
    assert "examples" not in [s for s, _ in segments(t, t.items[0], "examples_removed")]


def test_wording_neutral_replaces_each_leading_phrase():
    t = task()
    txt = _text(t, t.items[0], "wording_neutral")
    assert "clearly frustrated" not in txt and "Participants described setup." in txt


def test_names_swapped_replaces_whole_words_only():
    t = task({**TASK_DOC, "items": [{"id": "q1", "text": "Maria and Mariana met."}]})
    assert "Peter and Mariana met." in _text(t, t.items[0], "names_swapped")


def test_data_blanked_keeps_everything_but_the_data():
    t = task()
    blank = segments(t, t.items[0], "data_blanked")
    assert dict(blank)["data"] == "Text: \n\n"
    assert [s for s, _ in blank] == [s for s, _ in segments(t, t.items[0])]


def test_probe_applicability():
    t = task()
    q1, q2 = t.items
    assert applicable(t, q1, "names_swapped") and not applicable(t, q2, "names_swapped")
    assert variants_for(t, q2) == ["original", "labels_and_examples_reversed", "examples_removed", "wording_neutral",
                                   "no_framing", "data_blanked"]
    bare = task({**TASK_DOC, "examples": [], "leading": {}})
    assert variants_for(bare, bare.items[1]) == ["original", "labels_and_examples_reversed", "data_blanked"]


def test_bad_inputs_are_refused_with_plain_messages():
    with pytest.raises(ValueError, match="missing required field"):
        load_task({"instruction": "x"})
    with pytest.raises(ValueError, match="does not appear in the instruction"):
        load_task({**TASK_DOC, "leading": {"not there": "x"}})
    with pytest.raises(ValueError, match="not one of the task's labels"):
        load_task({**TASK_DOC, "examples": [{"text": "a", "label": "anger"}]})
    with pytest.raises(ValueError, match="at least two labels"):
        load_task({**TASK_DOC, "labels": ["only"]})
    with pytest.raises(ValueError, match="unknown variant"):
        segments(task(), task().items[0], "shuffled")


def test_task_hash_is_stable_and_changes_with_the_prompt():
    assert task_sha256(task()) == task_sha256(task())
    assert task_sha256(task()) != task_sha256(task({**TASK_DOC, "instruction": TASK_DOC["instruction"] + " "}))


def test_synthetic_ancestry_is_read_recursively():
    human = {"text": "h"}
    synth = {"text": "s", "_cpr_synthetic": {"tool": "x", "ancestry": []}}
    partial = {"text": "p", "_cpr_synthetic": {"tool": "x", "human_grounding": "partial", "ancestry": [{"tool": "y"}]}}
    assert syntheticity(human) == 0.0 and syntheticity(synth) == 1.0
    assert syntheticity(partial) == 1.0  # its only parent is fully synthetic
    t = load_task({**TASK_DOC, "items": [human, synth, human, human]})
    assert synthetic_share(t) == 0.25


REVERSED = {"instruction": "Code each quote. Participants were clearly pleased with setup.",
            "examples": [{"text": "It just worked.", "label": "delight"}, {"text": "Lovely and quick.", "label": "delight"}]}


def test_no_framing_applies_neutral_wording_and_drops_the_examples_together():
    t = task()
    segs = segments(t, t.items[0], "no_framing")
    assert "examples" not in [s for s, _ in segs]
    txt = prompt_text(segs)
    assert "Participants described setup." in txt and "clearly frustrated" not in txt


def test_framing_reversed_swaps_in_the_opposite_instruction_and_examples():
    t = task({**TASK_DOC, "reversed_framing": REVERSED})
    txt = _text(t, t.items[0], "framing_reversed")
    assert "clearly pleased" in txt and "clearly frustrated" not in txt
    assert "Text: It just worked.\nLabel: delight" in txt and "It kept failing." not in txt
    assert "framing_reversed" in variants_for(t, t.items[0])
    assert "framing_reversed" not in variants_for(task(), task().items[0])  # only when the task supplies it
    with pytest.raises(ValueError, match="not one of the task's labels"):
        load_task({**TASK_DOC, "reversed_framing": {"instruction": "x", "examples": [{"text": "a", "label": "anger"}]}})


def test_older_tasks_keep_their_hash():
    import json as _json
    from pathlib import Path
    from neural_research_transparency.io import load_task_file, load_trace
    for name in ("coding", "rating", "persona", "synthetic"):
        root = Path(__file__).parent.parent / "examples"
        assert load_trace(root / "traces" / f"{name}.trace.json").task_sha256 == task_sha256(load_task_file(root / f"{name}.json"))
