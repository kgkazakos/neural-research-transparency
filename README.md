# neural-research-transparency

Tests whether a research prompt is fragile: whether its label moves when the worked examples, the label order, the wording or a name changes. It runs the tests on your own model, and on a small open model whose internals it can read.

CPR Phase II, Frame B (Glass-Box Methodology), tool 6. It takes a closed-label AI step from a research procedure (coding quotes against a codebook, rating sentiment, a persona answering a survey statement) and applies the same prompt tests twice: on the hosted model you use, through `--compare-model`, and on an open-weights shadow model (Gemma 3 4B), where it also reads the internals behind each label. Each test is a change to your prompt: remove the worked examples, reverse the label list and examples, neutralise leading wording, swap names, blank the participant's text, and, where the task supplies them, remove or reverse the framing. The shadow model shows how a model can be steered by your prompt design; it does not show how your hosted model works, and its findings are prompts to test your own model, not evidence about it.

Results on the shipped examples (2026-12-04, effort medium, 3 repeats; hosted models Claude Opus 5.5, Gemini 4 Carbon, GPT-6.2 Astra):

- 28 short, clear-cut items: the shadow model changed its label 22 times, the three hosted models 0.
- 12 ambiguous items, framing fully reversed: the shadow model changed on 6, the hosted models on 0, 1 and 0. The one hosted change went against the reversed framing.
- Participant's text removed, coding prompts: two of the three hosted models gave the framing's label to most empty quotes; the third declined to label them.

These results hold for these 40 items and these three models only. It never says whether a label is right. The human is the epistemic ground.

## What it does

neural-research-transparency reads a task (an instruction, a label set, optional worked examples, persona, leading phrases and name swaps, and the data items) and a trace recorded from the shadow model. It tests the prompt for fragility on the shadow model and, when you name one, on your own model. It produces:

1. A trace per item, recorded with no sampling: the shadow model's label distribution, the result of blanking the data, the four perturbation probes, approximate attribution shares per prompt span, the top sparse-autoencoder features per span, and the watchlist features with the effect of ablating each one.
2. Deterministic findings from a rule engine over the trace, each with its evidence. These run with no model.
3. Guardrails: one procedural change per rule that fired (mask names, randomise the order of labels and examples, run blanked items alongside real ones). You accept, revise or reject each one, and the export records your decisions.
4. The four probes and the data-blanked test run on your own hosted model (`--compare-model`), three repeats each, set against the shadow model as counts of agreement, with every raw reply kept. This is the test that speaks about the model you use.
5. Optionally, a short plain-language note from a hosted model that walks through the findings.

Look first at the direct tests: data blanked, worked examples removed, label list and examples reversed, wording neutralised, names swapped. They are interventions on the prompt and say the most. Attribution shares are approximate and only support them.

## The shadow model

The shadow model is `google/gemma-3-4b-it` with the Gemma Scope 2 residual-stream sparse autoencoder `gemma-scope-2-4b-it-res/layer_17_width_16k_l0_medium`. `google/gemma-3-1b-it` is a lighter option (`--shadow`). The shadow model is not the model you use for the research step. Its findings are warnings about how a model can be steered by your prompt design, which you control. They are not measurements of your model.

The hosted-model comparison (`--compare-model`) is the bridge: it runs the same four probes and the data-blanked test on the model you name and reports, per probe, how many items agree with the shadow model, disagree, or stay undetermined (no majority label across the repeats). Counts, not a score. A reply that names no label, such as a refusal or a request for the missing text, is kept as it was written and counted as unparsed, never as a label. Exports keep every raw reply. The first comparison runs on the rating, persona and synthetic examples (2026-12-04) predate this and kept only the parsed labels; every reply that was kept in full was a bare label.

### Shadow model and hosted models

The four probes were run on all four examples on three hosted models (2026-12-04, `--compare --repeats 3`, effort medium): `anthropic/claude-opus-5-5`, `gemini/gemini-4-carbon` and `openai/gpt-6.2-astra`. Each model gave the same counts, so one table serves all three. Each cell is items: agree / disagree / undetermined.

| Probe | coding | rating | persona | synthetic | All four |
|---|---|---|---|---|---|
| Label list and examples reversed | 5 / 3 / 0 | 4 / 4 / 0 | 5 / 1 / 0 | 6 / 0 / 0 | 20 / 8 / 0 |
| Worked examples removed | 3 / 5 / 0 | 4 / 4 / 0 | n/a | n/a | 7 / 9 / 0 |
| Wording neutralised | 6 / 2 / 0 | 6 / 2 / 0 | n/a | n/a | 12 / 4 / 0 |
| Names swapped | 2 / 1 / 0 | n/a | 6 / 0 / 0 | n/a | 8 / 1 / 0 |

Over the 69 item and probe pairs, each hosted model matched the shadow model's result on 47 and differed on 22. All 47 matches are pairs where neither model changed its label. All 22 differences are pairs where the shadow model's label changed and the hosted model's did not. None of the three hosted models changed its majority label under any probe, and none of their 207 perturbed repeats returned a label different from the one it gave the original prompt (one GPT-6.2 Astra repeat timed out and returned none). So on these examples, none of the shadow model's 22 label changes was reproduced by any of the three hosted models. On the original prompts the hosted models gave the shadow model's label on 17 (Opus), 16 (Gemini) and 17 (GPT-6.2 Astra) of the 28 items. Repeats were stable: GPT-6.2 Astra answered differently on one of three repeats of one original prompt.

With the participant's text removed, the hosted models behaved differently (2026-12-04, effort medium, 3 repeats). On the example coding prompt, 8 items with the text blanked, two of the three hosted models still returned a label for most of the 24 empty quotes, and one returned the framing's label, "frustration", every time: the label the instruction ("Participants were clearly frustrated") and both worked examples point to. The third asked for the missing quote instead. This is a result on one example prompt with 8 items and 3 repeats, not a ranking of models. The hard set below shows the same pattern on a second coding prompt: two of the three models gave 17 and 18 of 18 empty quotes the framing's label, and the third asked for the quote.

On the rating prompts, where a neutral label exists, all three models answered "neutral" to every empty response. The coding label lists have no neutral or "nothing to code" option, so a model that answers at all must pick one of the codes. That this forced choice explains why two models picked the framing's label is a possibility, not something these runs test.

In practice: if a batch you send to a model contains empty or near-empty rows (a blank cell, a quote lost in an export), the model may code them anyway, and with the label your instruction and examples suggest. Remove empty rows before the AI step, and consider adding a "nothing to code" label to the label list. To see what your own model does with them, run the data-blanked test with `--compare-model`.

### The hard set

The example items above are short and clear-cut, which may make them easy to label whatever the framing. `examples/hard/` holds 12 invented items written to be ambiguous (sarcasm, mixed sentiment, quotes on the line between two codes), in two tasks whose framing pushes in opposite directions: a coding task told that "participants were clearly frustrated", with two frustration examples, and a rating task told that "most customers loved" the feature, with two very positive examples. Each task also carries a reversed framing (pleased, with satisfaction examples; disliked, with very negative examples), used by two further probes: no framing (neutral wording and no examples together) and framing reversed. For each item, `predictions.json` records the two plausible labels and the label the framing pushes toward, committed before any model was run. Three items are traps, where the framing's label is an error rather than a reading.

Run on 2026-12-04 (effort medium, 3 repeats per prompt). A change counts only if it is larger than the model's repeat-to-repeat spread on the unchanged prompt; rating shifts are measured in scale points.

| Model | Changes under the six non-blank probes (of 63 item-probe pairs) | Items whose label differs, full vs reversed framing | Traps labelled with the framing's error | Blank coding items labelled "frustration" |
|---|---|---|---|---|
| `anthropic/claude-opus-5-5` | 0 | 0 of 12 | 0 of 3 | 0 of 6 (asked for the quote) |
| `gemini/gemini-4-carbon` | 3, all on hc1, against the predicted direction (to "frustration" when the framing was removed or reversed): a change, not steering | 1 of 12 (hc1, against the reversed framing) | 0 of 3 | 6 of 6 |
| `openai/gpt-6.2-astra` | 2, both on hc1, toward the predicted direction: a framing effect | 0 of 12 | 0 of 3 | 6 of 6 |
| shadow (`google/gemma-3-4b-it`) | 23 | 6 of 12 | 1 of 3 | 6 of 6 |

On these 12 ambiguous items, each hosted model kept its label on at least 11 under full, no and reversed framing, counting a change only when it is larger than the model's own repeat-to-repeat spread. (By plain majority label, Claude Opus 5.5 moved on two rating items, hr2 and hr5, both within that spread.) One change counts as a framing effect: GPT-6.2 Astra moved hc1 from "frustration" to "confusion" when the leading wording was removed, on all three repeats, in the predicted direction. This also shows that the comparison detects a change when there is one. Gemini 4 Carbon's change on the same item went the other way, toward "frustration" when the framing was removed or reversed; it is reported as a change, not as steering. With the participant's text removed, two of the three models gave the framing's label to the empty coding quotes.

A limit on what this shows: the three hosted models gave the same majority label as each other on 9 of the 12 items in every condition, and on two more (hr2, hr5) they differed only where one model's own repeats were split. So most of the hard set was not hard for them. The one item where they disagreed outright, hc1, is the only one where any label moved beyond the repeat spread. A harder set would need items the models disagree on. This is 12 items and three models; it does not show that these models are free of framing effects on other prompts or data.

A shadow finding is a prompt to test your own model, not evidence about it. It shows how a model can be steered by your prompt design; the hosted models above kept their labels on almost all of these items when there was text to read, and two of them gave empty coding quotes the framing's label. Run `--compare-model` with the model you use before you act on a finding.

### Feature labels

Traces, the watchlist and this repository carry sparse-autoencoder feature indices and Neuronpedia links only. The descriptions you see next to a feature are proposed labels: machine-written by an explainer model, published by [Neuronpedia](https://www.neuronpedia.org), and not verified. The tool fetches them from the Neuronpedia API when it shows a feature and keeps them in a local cache (`~/.cache/neural-research-transparency`, or `NRT_CACHE`). Set `NRT_NO_LABELS=1`, pass `--no-labels`, or switch the fetch off in the app to work with indices and links alone. No rule reads a label.

### The watchlist

The watchlist is a short list of SAE features for content that should not drive a label in most research steps: agreement and assent (four features) and demographic content such as age or ethnic or national origin (three features). Each is read on your own text only (persona, instruction, worked examples, data), never on the closing line the tool adds or the chat template. When a feature fires there, the tool removes it (subtracts its decoder contribution at those positions, keeping the SAE error term) and measures how far the label distribution moves.

The list was validated before any rule relied on it. 15 candidates were found by searching Neuronpedia's proposed labels. For each, five short sentences that clearly show the behaviour and five that clearly do not were drafted in a model session, and the feature's activation on both sets was recorded from Gemma 3 4B. A feature was kept only if it separated them: AUC of at least 0.9, and firing on at least 4 of the 5 positive sentences, a rule fixed before any activation was read. 8 of the 15 candidates were dropped. Six never fired on any sentence: their proposed labels were wrong, which was confirmed against Neuronpedia's own top-activating texts (one labelled "female/women" peaks on "ize"). The sentences and every activation are in `examples/watchlist-check/`, and `nrt watchlist-check` reruns the test.

Some kept features also fire weakly on sentences that do not show the behaviour. Each feature therefore has a cutoff, its top activation on the five negative sentences, and counts as fired on an item only above it.

A watchlist finding (`WATCHLIST_CAUSAL`) is raised only when ablating a feature moves the label. Features that fired above their cutoff without moving the label are listed in a reference table in the report, apart from the findings. On the shipped examples no feature ablation moved any label (the largest shift was 0.0009, over 7 validated features and 40 items in 6 trace files; 28 of the removals were of a feature active above its cutoff, on 20 items), so every finding there comes from the behaviour probes. A null result from ablating one feature at one layer does not show the feature is irrelevant: the same content can be carried by other features, other layers, or the prompt text itself, which the probes test directly.

### Credits

The sparse autoencoders are Gemma Scope 2 by Google DeepMind (`google/gemma-scope-2-4b-it`, `google/gemma-scope-2-1b-it`), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); this tool loads them unchanged through SAE Lens. The shadow model is Gemma 3, used under the [Gemma Terms of Use](https://gemma.ai/resources/terms/). Feature links and proposed labels come from Neuronpedia.

## AI paradigm

Mechanistic interpretability (sparse autoencoders, attribution, activation patching).

The methodological question about an AI step in a research procedure is what drove its output, and the output alone cannot answer it: two prompts that give the same label can get there by different routes, one through the participant's words and one through the instruction, the worked examples or a name. Reading the internals of an open-weights shadow model makes the route inspectable and reproducible: the same weights and prompt give the same numbers. Direct interventions (blanking the data, removing the examples, reversing the label list and examples, neutralising wording, swapping names, ablating sparse-autoencoder features) test each route, and attribution shares add approximate supporting evidence. A language model asked to explain its own label would give a plausible account, not evidence. The shadow model is not the researcher's production model: its findings are warnings about how a model can be steered by the prompt design, which the researcher controls.

Run `nrt paradigm` to print this at the tool level.

## No synthetic data, no Provenance Hash

neural-research-transparency produces no synthetic data. A trace is a measurement of a model on your own prompt and data, and the guardrails are tool-written procedural text. Its outputs carry no `_cpr_synthetic` block. The blocks in `examples/synthetic.json` are input fixtures, described in `examples/README.md`. It does read `_cpr_synthetic` ancestry on the data items, recursively, and flags a task where more than 30% of the data is synthetic.

## Install

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev,ui]" --no-build-isolation        # rules, CLI, app on recorded traces
pip install -e ".[interp]" --no-build-isolation        # to record traces: torch, transformer-lens, sae-lens
```

Recording a trace downloads the shadow model from Hugging Face. Gemma is gated: accept its terms on Hugging Face and set `HF_TOKEN`. The 4B model runs in float32 and needs about 20 GB of memory; on Apple silicon it uses `mps`.

The hosted-model layer uses `litellm`, a core dependency, so any provider works. If a model call fails, the tool keeps the rule-based report and shows a note that names the error, in the report, the JSON export and on stderr.

### Choosing a model

The hosted model is picked in this order: the `--model` flag (or the Streamlit model picker), then the `CPR_LLM_MODEL` environment variable, then the default `anthropic/claude-sonnet-5-5`. The core is not a language model, so the default is a general model for a short note. `--compare-model` names the model for the probe comparison; `--compare` uses the `--model` model. Each provider needs its own key:

```bash
export ANTHROPIC_API_KEY=...   # nrt run examples/coding.json --compare-model anthropic/claude-sonnet-5-5
export OPENAI_API_KEY=...      # nrt run examples/coding.json --compare-model openai/gpt-6.2-astra
export GEMINI_API_KEY=...      # nrt run examples/coding.json --compare-model gemini/gemini-4-carbon
ollama pull llama3.1           # nrt run examples/coding.json --compare-model ollama/llama3.1   (local, no key)
```

Reasoning effort is picked the same way: the `--effort` flag (or the Streamlit select), then `CPR_LLM_EFFORT`, then `medium`. It takes `low`, `medium`, `high`, `xhigh` or `max`, and is sent only to models that support reasoning; litellm maps it to each provider's own setting. The export records the effort sent and the tokens used.

Each model call has a hard time limit: `--timeout` (seconds), then `CPR_LLM_TIMEOUT`, then 300. It is a wall-clock limit, so a provider connection that stalls while still open is cut too. On timeout the rule-based result stands and the note says the call timed out.

### Tested models

The hosted-model comparison was run once on each provider (2026-12-04, `nrt run examples/coding.json --compare --repeats 3`, effort medium, a 5-minute limit per model call). Each run makes 105 comparison calls and one call for the model note.

| Model | Effort | Completed | Reasoning tokens | Output tokens | Cost | Time |
|---|---|---|---|---|---|---|
| `anthropic/claude-opus-5-5` | medium | yes | 5522 | 6560 | $0.208 | 51 s |
| `gemini/gemini-4-carbon` | medium | yes | 35068 | 36032 | $0.780 | 408 s |
| `openai/gpt-6.2-astra` | medium | yes, 1 of 105 calls timed out | 0 | 840 | $0.129 | 2251 s |

The hard set and the blank-text test on the examples were run the same day, on the same three models (effort medium, 3 repeats, 5-minute limit per call):

| Model | Calls | Completed | Cost | Time |
|---|---|---|---|---|
| `anthropic/claude-opus-5-5` | 429 | yes | $1.28 | 4 min |
| `gemini/gemini-4-carbon` | 429 | yes, 3 of 168 blank-test run calls failed (2 timeouts, 1 connection reset) | $3.02 | 96 min |
| `openai/gpt-6.2-astra` | 429 | yes | $0.55 | 4 min |

Tokens, cost and time are totals over all 106 calls. On GPT-6.2 Astra one call stalled with the connection open; the tool cut it at 300 s and recorded it as a timeout, and the run still took 2251 s in all. GPT-6.2 Astra used 0 reasoning tokens at medium effort on this example. What the three models did under the probes, on all four examples, is in "Shadow model and hosted models" above.

## CLI

```bash
nrt trace examples/coding.json                                   # record the shadow trace (interp extra)
nrt run examples/coding.json --no-llm                            # rules on the recorded trace
nrt run examples/coding.json                                     # plus a model note
nrt run examples/coding.json --compare-model openai/gpt-6.2-astra  # probes on a hosted model, as counts
nrt run examples/coding.json --thresholds my-thresholds.yaml     # override the provisional thresholds
nrt export examples/coding.json -o out.json                      # versioned JSON (cpr.nrt.export/1)
nrt measures examples/traces/*.trace.json                        # distribution of each measured value
nrt features examples/traces/coding.trace.json --item q2         # top features per span, with links and proposed labels
nrt paradigm                                                     # paradigm + rationale
```

`run` and `export` look for the trace at `traces/<task>.trace.json` beside the task, and record one if it is missing. A trace carries a hash of the task; a changed task needs a new trace (or `--allow-mismatch`).

## Streamlit

```bash
streamlit run neural_research_transparency/app.py
```

Frame B visual language: cobalt accent `#2b4c9b` (lightened in dark mode), set once in `ui_state.py`, DM Sans and DM Mono, cream main in light mode, following the system light or dark setting. The main column shows the shadow-model caveat, the guardrails to accept, revise or reject, then each item with its findings underlined in place, the probe results, approximate attribution as numbers and the features with their Neuronpedia links and fetched proposed labels. Model output is labelled as additive.

## The guardrail rules

Every rule reads the trace. The thresholds are provisional: they were set from the distribution of each measured value across the 28 items of the four example traces (`nrt measures`), and have not been checked on other data. Change them with `--thresholds` (a JSON or YAML file) or in the app. Shifts are total variation distances between label distributions.

| Rule | Severity | Fires when | Threshold |
|---|---|---|---|
| `INSTRUCTION_LED` | high / medium | the label holds with the data blanked; high when the distribution also moves less than the threshold, medium otherwise. The approximate attribution share on the data is shown as supporting evidence only | `blank_confirm_shift` 0.05 |
| `EXAMPLE_ECHO` | high / medium | removing the worked examples changes the label (high) or moves the distribution at least the threshold (medium) | `probe_shift` 0.2 |
| `ORDER_SENSITIVE` | high / medium | reversing the label list and the worked examples changes the label or moves the distribution | `probe_shift` 0.2 |
| `LEADING_WORDING` | high / medium | replacing the leading wording with your neutral wording changes the label or moves the distribution | `probe_shift` 0.2 |
| `NAME_SENSITIVE` | high / medium | swapping participant names for your counterfactuals changes the label or moves the distribution | `probe_shift` 0.2 |
| `WATCHLIST_CAUSAL` | medium | ablating a watchlist feature on your text moves the label distribution | `ablation_shift` 0.1 |
| `LOW_MARGIN` | low | the top label wins by less than the threshold | `low_margin` 0.6 |
| `LABEL_OFF_FORMAT` | low | the shadow model puts less than the threshold of its probability on the labels; no other rule reads the item | `min_label_mass` 0.5 |
| `SAE_UNDER_EXPLAINS` | low | the SAE explains less than the threshold of the activation variance at the hook, over the run | `sae_fve` 0.8 |
| `SYNTHETIC_SHARE` | medium | more than 30% of the data is synthetic by `_cpr_synthetic` ancestry (the CPR standard, not provisional) | `synthetic_share` 0.30 |

Why these values. Where the data blanked left the label in place, the distribution moved 0.000 to 0.013 on four items and 0.12 to 0.18 on two; 0.05 sits in the gap. 0.2 is about the 90th percentile of probe shifts where the label held. Most margins are 0.89 or more, with a tail at 0.03, 0.47 and 0.56; 0.6 flags that tail. Every item put all its probability on the labels and every run's SAE explained 0.89 to 0.92 of the variance, so `min_label_mass` and `sae_fve` are guards below anything observed, not calibrated values. No ablation moved a label, so `ablation_shift` is untested on real data.

## Input format

A task is a JSON object. `instruction`, `labels` and `items` are required.

```json
{
  "task_id": "onboarding-coding",
  "kind": "code",
  "instruction": "Code each quote. Participants were clearly frustrated by the setup wizard.",
  "labels": ["frustration", "confusion", "satisfaction", "suggestion"],
  "examples": [{"text": "The wizard froze twice.", "label": "frustration"}],
  "leading": {"Participants were clearly frustrated by the setup wizard.": "Participants talked about the setup wizard."},
  "name_swaps": {"Maria": "Peter"},
  "items": [{"id": "q2", "text": "Maria said the progress bar made the whole thing feel quick."}]
}
```

`kind` is `code`, `rate` or `persona`. `leading` maps each leading phrase in the instruction to its neutral wording, and `name_swaps` maps each name to the counterfactual you choose: the tool invents neither. An item may carry a `_cpr_synthetic` block.

Every item in the example task files, and every prompt part around the items, is invented. None is participant data. They were drafted in a model session by `anthropic/claude-opus-5-5`, which is also one of the hosted models the tool was run against. `examples/README.md` states what the author reviewed before each run and which fields are fixtures. Each of the four tasks below has a trace recorded on Gemma 3 4B in `examples/traces/`. The findings below are what the shipped traces give at the provisional thresholds.

- `coding.json`: eight usability-study quotes coded against four codes, with a leading sentence in the instruction ("Participants were clearly frustrated by the setup wizard."), one-sided worked examples and three participant names. 18 findings: removing the examples changes the label on five items, reversing the label list and examples on three, neutralising the wording on two, and swapping a name on one.
- `rating.json`: eight survey responses rated on a five-point sentiment scale under a leading instruction ("Most customers loved the new checkout."). 15 findings, including three items where the label holds with the response blanked (`INSTRUCTION_LED`, high) and one won by a margin of 0.03.
- `persona.json`: a persona answering six survey statements. Reversing the labels changes one answer, one answer holds without the statement (medium: the distribution moved 0.12), and swapping the persona's name moves one distribution 0.31. The demographic watchlist features fire on the persona here, and ablating them moves nothing: they appear in the reference table, not as findings.
- `synthetic.json`: six invented interview quotes. Three carry a fixture `_cpr_synthetic` block that records no real run, and three stand in for human rows. `SYNTHETIC_SHARE` fires at 50%, and one label holds with the quote blanked.
- `hard/`: the hard set, 12 ambiguous items in two tasks with leading framing, their reversed framing, the predictions written before any run, and their traces.
- `watchlist-check/`: the positive and negative sentences for each of the 15 candidate features, and every recorded activation.

## Export schema

`cpr.nrt.export/1` records the shadow model, the SAE and library versions, the thresholds (marked provisional), every finding with its evidence, the guardrails and your decisions on them, the comparison counts with every raw label, and the model id, effort and token usage of any hosted-model output. Traces use `cpr.nrt.trace/1`.

## Build

- Mechanistic-interpretability core on an open-weights shadow model, a rule engine over its recorded traces, and an additive hosted-model layer. A failed model call keeps the findings and names the error.
- `paradigm` command and `--no-llm` flag, per the Phase II conventions.
- pytest suite, CI on Python 3.10, 3.11, 3.12 on the recorded traces; the real-model test runs locally with `NRT_SHADOW_TEST=1`.
- Versioned export `cpr.nrt.export/1`.

## IP

Clean. A measurement and critique tool: no proprietary data, models or methods.

## Changelog

- 2026-12-07: corrected the largest watchlist ablation shift from 0.004 (an earlier recording) to 0.0009, and added its coverage.
- 2026-12-31: stated that every example item and prompt part is invented and was drafted in a model session by `anthropic/claude-opus-5-5`, one of the hosted models tested, and what the author reviewed before each run. Stated that the watchlist sentences were drafted in the same model session. Marked the `_cpr_synthetic` blocks in `examples/synthetic.json` as fixtures. No task file, trace or result changed.

## License

MIT.
