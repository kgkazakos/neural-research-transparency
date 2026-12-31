# Examples

Every item in the six task files here, and every prompt part around the items, is invented. None is participant data.

The six files are `coding.json`, `rating.json`, `synthetic.json`, `persona.json`, `hard/hard-coding.json` and `hard/hard-rating.json`. The prompt parts are the instructions with their leading sentences, the label lists, the worked examples, the neutral wordings, the name swaps, the persona and the reversed framings.

## Who drafted them

The items and the prompt parts were drafted in a model session by `anthropic/claude-opus-5-5`. That model is also one of the hosted models the tool was run against. The sentences in `watchlist-check/sentences.json` were drafted in the same model session.

## What the author reviewed before each run

- The 12 ambiguous items in `hard/` and their prompts were shown to the author and approved before any run.
- The reversed-framing instruction and its worked examples in `hard/` were specified by the author and drafted in the same model session. They ran before the author read the text.
- The 28 clear-cut items in `coding.json`, `rating.json`, `synthetic.json` and `persona.json`, and their prompts, were not reviewed by the author before their first run.

## Fixtures in the files

- `synthetic.json`, items s1 to s3: the `_cpr_synthetic` blocks are fixtures written with the items. They do not record a real run of any tool.
- `synthetic.json`, items h1 to h3: these stand in for human rows and are also invented.
- `"researcher_id": "researcher"` in the four clear-cut files is a schema placeholder.
