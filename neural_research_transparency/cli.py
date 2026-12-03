"""Click CLI. The `paradigm` command is mandatory on every CPR Phase II tool."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click

from . import __version__
from .engine import analyze
from .io import default_trace_path, load_task_file, load_thresholds, load_trace, render_text, to_export, write_json
from .models import AI_PARADIGM, AI_PARADIGM_RATIONALE, TOOL_NAME

# Listed here, not imported from llm.py, so --no-llm paths never import the model layer.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
INTERP_HINT = 'The shadow trace needs the interp extra: pip install -e ".[interp]"'


def _record(task_path: str, out: Optional[str] = None, **shadow_opts):
    try:
        from . import shadow
    except ImportError as exc:  # torch, transformer-lens or sae-lens missing
        raise click.ClickException(f"{INTERP_HINT} ({exc})")
    task = load_task_file(task_path)
    tr = shadow.record(task, **{k: v for k, v in shadow_opts.items() if v is not None},
                       progress=lambda m: click.echo(m, err=True))
    if out:
        from .io import trace_to_dict

        write_json(out, trace_to_dict(tr))
        click.echo(f"Wrote {out}", err=True)
    return tr


def _report(path: str, trace_path: Optional[str], thresholds: Optional[str], allow_mismatch: bool, no_llm: bool,
            model: Optional[str], effort: Optional[str], timeout: Optional[float], compare_model: Optional[str],
            compare_flag: bool, repeats: int):
    try:
        task = load_task_file(path)
        th = load_thresholds(thresholds)
    except (ValueError, json.JSONDecodeError) as exc:
        raise click.ClickException(f"Could not read the input: {exc}")
    tp = Path(trace_path) if trace_path else default_trace_path(path)
    if tp.exists():
        trace = load_trace(tp)
    elif trace_path:
        raise click.ClickException(f"No trace at {tp}")
    else:
        click.echo(f"No recorded trace at {tp}; recording one now.", err=True)
        trace = _record(path)
    try:
        report = analyze(task, trace, th, allow_mismatch=allow_mismatch)
    except ValueError as exc:
        raise click.ClickException(str(exc))
    if compare_flag and not compare_model:
        from .llm import resolve_model

        compare_model = resolve_model(model)
    if compare_model:
        if no_llm:
            raise click.ClickException("--compare-model calls a hosted model; drop --no-llm to use it.")
        from .compare import compare

        report.comparison = compare(task, trace, compare_model, repeats=repeats, effort=effort, timeout=timeout)
        for note in report.comparison.notes:
            click.echo(f"Note: {note}", err=True)
    if not no_llm:
        from .llm import enrich

        report = enrich(report, model=model, effort=effort, timeout=timeout)
        if report.model_note:
            # Never swallowed: the note is in the text and JSON output and on stderr.
            click.echo(f"Note: {report.model_note}", err=True)
    return report


def report_options(fn):
    opts = [
        click.option("--trace", "trace_path", type=click.Path(dir_okay=False), default=None,
                     help="Recorded trace (default: traces/<task>.trace.json beside the task; recorded if missing)."),
        click.option("--thresholds", type=click.Path(exists=True, dir_okay=False), default=None,
                     help="JSON or YAML file of threshold overrides. The defaults are provisional."),
        click.option("--allow-mismatch", is_flag=True, help="Use a trace recorded for an earlier version of the task."),
        click.option("--no-llm", is_flag=True, help="Shadow trace and rules only; never calls a hosted model."),
        click.option("--model", default=None, help="litellm model id for the additive note (or set CPR_LLM_MODEL)."),
        click.option("--effort", type=click.Choice(EFFORTS), default=None,
                     help="Reasoning effort (or set CPR_LLM_EFFORT; default medium). Sent only to reasoning models."),
        click.option("--timeout", type=click.FloatRange(min=0, min_open=True), default=None,
                     help="Seconds of wall-clock time per model call (or set CPR_LLM_TIMEOUT; default 300)."),
        click.option("--compare-model", default=None,
                     help="litellm id of a hosted model to run the four probes on, for comparison with the shadow model."),
        click.option("--compare", "compare_flag", is_flag=True,
                     help="Run the four probes on the --model model (a shortcut for --compare-model with that id)."),
        click.option("--repeats", type=click.IntRange(min=1), default=3, show_default=True,
                     help="Calls per prompt in the comparison."),
    ]
    for o in reversed(opts):
        fn = o(fn)
    return fn


@click.group()
@click.version_option(__version__, prog_name=TOOL_NAME)
def main() -> None:
    """Read what drove a model's label in an AI research step, on an open-weights shadow model,
    and turn it into methodology guardrails."""


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None,
              help="Trace file to write (default: traces/<task>.trace.json beside the task).")
@click.option("--shadow", "model", default=None, help="Open-weights shadow model (default google/gemma-3-4b-it).")
@click.option("--sae-release", default=None, help="SAE Lens release matching the shadow model.")
@click.option("--sae-id", default=None, help="SAE id within the release.")
@click.option("--device", default=None, help="torch device (default: mps, then cuda, then cpu).")
def trace(path: str, output: Optional[str], model, sae_release, sae_id, device) -> None:
    """Run a task through the shadow model and record its trace (needs the interp extra).
    The trace stores feature indices only, never proposed labels."""
    _record(path, output or str(default_trace_path(path)), model=model, sae_release=sae_release, sae_id=sae_id,
            device=device)


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@report_options
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def run(path: str, fmt: str, **kw) -> None:
    """Check a task against its shadow trace and print the findings and guardrails."""
    report = _report(path, **kw)
    if fmt == "json":
        click.echo(json.dumps(to_export(report), indent=2, ensure_ascii=False))
    else:
        click.echo(render_text(report))


@main.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None)
@report_options
def export(path: str, output: Optional[str], **kw) -> None:
    """Write the versioned JSON export."""
    payload = json.dumps(to_export(_report(path, **kw)), indent=2, ensure_ascii=False)
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
        click.echo(f"Wrote {output}", err=True)
    else:
        sys.stdout.write(payload + "\n")


@main.command()
@click.argument("trace_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--item", "item_id", default=None, help="Show one item's top features per span.")
@click.option("--no-labels", is_flag=True, help="Do not fetch proposed labels from Neuronpedia (or set NRT_NO_LABELS=1).")
def features(trace_path: str, item_id: Optional[str], no_labels: bool) -> None:
    """Watchlist features per item, or one item's top SAE features, with Neuronpedia links and
    proposed labels (machine-written, fetched from Neuronpedia and cached locally)."""
    from .labels import Labels, fetching_default
    from .measures import features_text

    tr = load_trace(trace_path)
    names = Labels(tr.shadow.neuronpedia, fetch=fetching_default() and not no_labels)
    try:
        click.echo(features_text(tr, item_id, names))
    except KeyError as exc:
        raise click.ClickException(str(exc))


@main.command()
@click.argument("trace_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def measures(trace_paths: tuple[str, ...], fmt: str) -> None:
    """Distribution of each measured value across traces: the basis for setting thresholds."""
    from .measures import distributions, distributions_text

    d = distributions([load_trace(p) for p in trace_paths])
    click.echo(json.dumps(d, indent=2) if fmt == "json" else distributions_text(d))


@main.command("watchlist-check")
@click.argument("sentences", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(dir_okay=False), default=None, help="Results JSON to write.")
@click.option("--device", default=None)
def watchlist_check(sentences: str, output: Optional[str], device: Optional[str]) -> None:
    """Test candidate watchlist features on sentences that do and do not show their behaviour
    (needs the interp extra). Prints each feature's activations, AUC and whether it is kept."""
    try:
        from . import shadow
    except ImportError as exc:
        raise click.ClickException(f"{INTERP_HINT} ({exc})")
    from .io import read_json

    res = shadow.check_watchlist(read_json(sentences), device=device, progress=lambda m: click.echo(m, err=True))
    if output:
        write_json(output, res)
        click.echo(f"Wrote {output}", err=True)
    click.echo(f"{'feature':>8} {'group':12} {'pos fire':>8} {'neg fire':>8} {'AUC':>5}  kept")
    for f in res["features"]:
        click.echo(f"{f['index']:>8} {f['group']:12} {f['positive_firing']:>6}/5 {f['negative_firing']:>6}/5 "
                   f"{f['auc']:>5.2f}  {'yes' if f['kept'] else 'no'}")


@main.command()
def paradigm() -> None:
    """Print the AI paradigm and why it fits this research task."""
    click.echo(f"AI paradigm: {AI_PARADIGM}\n")
    click.echo(AI_PARADIGM_RATIONALE)


if __name__ == "__main__":
    main()
