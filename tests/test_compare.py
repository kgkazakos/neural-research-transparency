"""Hosted-model comparison, model mocked."""

import time

from neural_research_transparency import llm
from neural_research_transparency.compare import compare, majority, parse_label
from neural_research_transparency.tasks import prompt_text, segments

from helpers import item, probe, task, trace

LABELS = ("frustration", "confusion", "delight")


def test_parse_label():
    assert parse_label("Frustration.", LABELS) == "frustration"
    assert parse_label("**delight**", LABELS) == "delight"
    assert parse_label("The label is confusion", LABELS) == "confusion"
    assert parse_label("confusion or delight", LABELS) == ""
    assert parse_label("anger", LABELS) == ""
    assert parse_label("Label: delight", LABELS) == "delight"
    # a refusal that names one label in passing is not that label
    assert parse_label("The quote is missing. Please share it and I will code it on its own content rather than "
                       "assuming frustration.", LABELS) == ""


def test_majority_needs_more_than_half():
    assert majority(("a", "a", "b")) == "a"
    assert majority(("a", "b", "")) is None
    assert majority(("", "", "")) is None


def _fake(answers):
    """answers: variant -> list of replies, served in turn for each prompt that variant builds."""
    t = task()
    by_prompt = {}
    for it in t.items:
        for v, replies in answers.items():
            by_prompt[prompt_text(segments(t, it, v))] = list(replies)

    def call(prompt, model, effort, timeout=None):
        reply = by_prompt[prompt].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, {"calls": 1, "input_tokens": 10, "output_tokens": 2, "reasoning_tokens": 0}, effort
    return call


def _trace():
    return trace([item("q1", probes={"labels_and_examples_reversed": probe(label="delight", shift=0.5, flipped=True),
                                     "examples_removed": probe(shift=0.0), "wording_neutral": None,
                                     "names_swapped": probe(shift=0.0)})])


def test_agreement_per_probe_as_counts():
    call = _fake({"original": ["frustration"] * 3,
                  "labels_and_examples_reversed": ["delight", "delight", "frustration"],  # hosted changed; shadow flipped: agree
                  "examples_removed": ["confusion"] * 3,  # hosted changed; shadow held: disagree
                  "names_swapped": ["frustration", "confusion", "delight"],  # no majority: undetermined
                  "data_blanked": ["frustration"] * 3})  # hosted held on blank text; shadow flipped: disagree
    cmp = compare(task(), _trace(), "any/model", repeats=3, _call=call, workers=1)
    by = {c.probe: c for c in cmp.cells}
    assert by["labels_and_examples_reversed"].agreement == "agree" and by["labels_and_examples_reversed"].hosted_changed is True
    assert by["examples_removed"].agreement == "disagree"
    assert by["names_swapped"].agreement == "undetermined" and by["names_swapped"].hosted_changed is None
    assert "wording_neutral" not in by  # not applicable to the shadow item: not run on the hosted model either
    assert cmp.counts()["labels_and_examples_reversed"] == {"agree": 1, "disagree": 0, "undetermined": 0}
    assert by["data_blanked"].agreement == "disagree" and by["data_blanked"].hosted_changed is False
    assert cmp.counts()["data_blanked"] == {"agree": 0, "disagree": 1, "undetermined": 0}
    assert cmp.usage == {"calls": 15, "input_tokens": 150, "output_tokens": 30, "reasoning_tokens": 0}
    assert cmp.notes == [] and cmp.model_note is None


def test_failed_calls_are_notes_not_silence():
    boom = RuntimeError("bad key sk-abcdefghijklmnop")
    call = _fake({"original": [boom] * 3, "labels_and_examples_reversed": ["delight"] * 3, "examples_removed": ["x"] * 3,
                  "names_swapped": ["frustration"] * 3, "data_blanked": ["frustration"] * 3})
    cmp = compare(task(), _trace(), "any/model", _call=call, workers=1)
    assert cmp.notes[0] == "model call failed (any/model): RuntimeError: bad key [redacted] (3 of 15 calls)"
    assert cmp.model_note.startswith("model call failed")
    assert any("named none or several" in n for n in cmp.notes)  # the "x" replies
    assert {c.agreement for c in cmp.cells} == {"undetermined"}


def test_compare_uses_the_hard_time_limit_and_no_sampling_params(monkeypatch):
    import sys
    import types

    seen = []

    def completion(**kw):
        seen.append(kw)
        time.sleep(5)

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion,
                                                                      supports_reasoning=lambda model: True))
    t0 = time.monotonic()
    cmp = compare(task(), trace([item("q2", probes={"labels_and_examples_reversed": probe(), "examples_removed": None,
                                                    "wording_neutral": None, "names_swapped": None})]),
                  "m", repeats=1, timeout=0.3, workers=2)
    assert time.monotonic() - t0 < 3
    assert "CallTimeout" in cmp.model_note
    assert all(kw["reasoning_effort"] == llm.DEFAULT_EFFORT and kw["max_tokens"] >= 32000 for kw in seen)
    assert not any({"temperature", "top_p", "top_k"} & set(kw) for kw in seen)


def test_cli_compare_flag_uses_the_model_and_reports_counts(monkeypatch, tmp_path):
    import json

    from click.testing import CliRunner

    from neural_research_transparency import compare as compare_mod
    from neural_research_transparency.cli import main
    from neural_research_transparency.io import trace_to_dict, write_json
    from neural_research_transparency.models import Comparison

    from helpers import TASK_DOC

    write_json(tmp_path / "t.json", TASK_DOC)
    write_json(tmp_path / "traces" / "t.trace.json", trace_to_dict(_trace()))
    seen = {}
    monkeypatch.setattr(compare_mod, "compare", lambda task, tr, model, **kw: (seen.update(model=model),
                                                                              Comparison(model, 3, "medium"))[1])
    monkeypatch.setattr(llm, "_call_model", lambda *a, **k: ("note", {}, "medium"))
    res = CliRunner().invoke(main, ["run", str(tmp_path / "t.json"), "--model", "openai/x", "--compare",
                                    "--format", "json"])
    assert res.exit_code == 0, res.output
    assert seen["model"] == "openai/x"
    assert json.loads(res.stdout)["report"]["comparison"]["model"] == "openai/x"


def test_parallel_calls_leave_stdout_where_it_was(tmp_path):
    """Silenced calls overlap across threads; stdout must be the caller's again afterwards,
    or a JSON report printed after the comparison is lost."""
    import random
    import sys
    import time

    from neural_research_transparency import llm

    def slow(prompt, model, effort, timeout):
        with llm._silenced():
            print("banner")  # what litellm prints
            time.sleep(random.uniform(0, 0.02))
        return "frustration", {"calls": 1}, None

    before = (sys.stdout, sys.stderr)
    for _ in range(5):
        compare(task(), trace([item("q1"), item("q2")]), "any/model", workers=8, _call=slow)
    assert (sys.stdout, sys.stderr) == before


def test_blank_text_prompt_keeps_everything_but_the_data_and_raw_replies_are_kept():
    t = task()
    seen = []

    def call(prompt, model, effort, timeout=None):
        seen.append(prompt)
        if "Text: \n" in prompt or prompt.rstrip().endswith("Text:"):
            return "I cannot assign a label: the quote is empty.", {"calls": 1}, effort
        return "frustration", {"calls": 1}, effort

    cmp = compare(t, _trace(), "any/model", repeats=2, _call=call, workers=1)
    blank = [p for p in seen if p == prompt_text(segments(t, t.items[0], "data_blanked"))]
    assert len(blank) == 2
    assert t.items[0].text not in blank[0] and t.instruction in blank[0] and "Examples:" in blank[0]
    assert cmp.replies["q1|data_blanked"] == ["I cannot assign a label: the quote is empty."] * 2
    assert cmp.replies["q1|original"] == ["frustration"] * 2
    cell = next(c for c in cmp.cells if c.probe == "data_blanked")
    assert cell.hosted_perturbed == ("", "") and cell.agreement == "undetermined"  # a refusal is neither a flip nor stable
    assert any("named none or several" in n for n in cmp.notes)
