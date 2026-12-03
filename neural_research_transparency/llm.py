"""AI layer for neural-research-transparency.

Strictly additive. It never reads or mutates any value the engine computed. If no backend
is configured or a call fails, the report equals the --no-llm report apart from a visible
`model_note` that names the error: model errors are never swallowed.

Reasoning effort is set explicitly (default medium) and sent only to reasoning-capable models.
Every model call has a hard wall-clock limit (default 300 s, --timeout or CPR_LLM_TIMEOUT);
on timeout the rule-based result stands and the note says so.
No sampling parameters (temperature, top_p, top_k) are ever sent.

Two uses: `enrich` writes a plain-language note walking a practitioner through the fired
findings (it never changes a finding, number or guardrail, and never claims what the
researcher's own model does), and compare.py calls `_call_model` to run the probes on a hosted
model the researcher names.
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
import re
import sys
import threading
from dataclasses import replace
from typing import Any, Optional

from .models import Report

DEFAULT_MODEL = "anthropic/claude-sonnet-5-5"  # non-LLM paradigm with an optional model layer
MODEL_ENV = "CPR_LLM_MODEL"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
EFFORT_ENV = "CPR_LLM_EFFORT"
# Thinking counts against max_tokens on Anthropic: a low cap truncates the answer at high effort.
MAX_TOKENS = 32000
DEFAULT_TIMEOUT = 300.0  # seconds of wall-clock time per model call
TIMEOUT_ENV = "CPR_LLM_TIMEOUT"
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})")


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


def resolve_effort(effort: Optional[str] = None) -> str:
    """Reasoning effort. Precedence: --effort, then CPR_LLM_EFFORT, then medium."""
    value = effort or os.environ.get(EFFORT_ENV) or DEFAULT_EFFORT
    if value not in EFFORTS:
        raise ValueError(f"Unknown reasoning effort {value!r} (from {EFFORT_ENV} or --effort); "
                         f"use one of: {', '.join(EFFORTS)}.")
    return value


def resolve_timeout(timeout: Optional[float] = None) -> float:
    """Wall-clock seconds per model call. Precedence: --timeout, then CPR_LLM_TIMEOUT, then 300."""
    raw: Any = timeout if timeout is not None else os.environ.get(TIMEOUT_ENV)
    if raw is None or raw == "":
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Timeout must be a number of seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).")
    if value <= 0:
        raise ValueError(f"Timeout must be more than 0 seconds, got {raw!r}.")
    return value


class CallTimeout(TimeoutError):
    """The model call did not finish within the wall-clock limit."""


def _with_deadline(fn, seconds: float):
    """Run fn() and wait at most `seconds` of wall-clock time for it.

    litellm's own `timeout` bounds each network read, so a connection that stalls while
    still open can run far past it. This is a real limit: fn runs in a daemon thread and is
    abandoned when time is up. It works off the main thread too (Streamlit), so no signals.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # handed to the caller below
            box["error"] = exc

    worker = threading.Thread(target=run, name="cpr-model-call", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise CallTimeout(f"no reply within {seconds:g} s (the time limit; raise it with --timeout "
                          f"or {TIMEOUT_ENV})")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _reasoning_kwargs(model: str, effort: str) -> dict[str, str]:
    """Send reasoning_effort only to models litellm knows can reason; litellm maps it per provider
    (Anthropic output_config.effort, Gemini thinking_level, OpenAI reasoning_effort)."""
    try:
        import litellm

        # For an id litellm does not know, this prints a "Provider List" banner to stdout,
        # which would corrupt JSON output: silence it like every other litellm call.
        with _silenced():
            supported = bool(litellm.supports_reasoning(model=model))
    except Exception:
        supported = False
    return {"reasoning_effort": effort} if supported else {}


def _clean(text: object) -> str:
    """One line, at most 1000 characters, with anything key-like redacted."""
    line = " ".join(str(text).split())
    return _SECRET.sub("[redacted]", line)[:1000]


def failure_note(model: str, exc: BaseException) -> str:
    """The note a user sees when a model call fails. Never a bare "model unavailable"."""
    if isinstance(exc, ModelRefused):
        return f"model returned no content ({model}): {_clean(exc)}"
    return f"model call failed ({model}): {type(exc).__name__}: {_clean(exc)}"


class ModelRefused(RuntimeError):
    """The provider returned no content (a refusal or an empty reply)."""


_SILENCE_LOCK = threading.Lock()
_silence_depth = 0
_saved_streams: tuple = ()


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them.

    Safe across threads (the hosted-model comparison calls in parallel): the first caller in
    swaps the streams, the last caller out restores them. Nested redirect_stdout calls from
    several threads would exit out of order and could leave sys.stdout on a sink."""
    global _silence_depth, _saved_streams
    with _SILENCE_LOCK:
        if _silence_depth == 0:
            _saved_streams = (sys.stdout, sys.stderr)
            sink = io.StringIO()
            sys.stdout, sys.stderr = sink, sink
        _silence_depth += 1
    try:
        yield
    finally:
        with _SILENCE_LOCK:
            _silence_depth -= 1
            if _silence_depth == 0:
                sys.stdout, sys.stderr = _saved_streams
                _saved_streams = ()


def _get(obj, name):
    return obj.get(name) if hasattr(obj, "get") else getattr(obj, name, None)


def _usage(resp: Any) -> dict[str, int]:
    """Token totals for one call; reasoning tokens as the provider reports them (None -> 0)."""
    u = _get(resp, "usage")
    if u is None:
        return {"calls": 1, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    details = _get(u, "completion_tokens_details")
    reasoning = _get(details, "reasoning_tokens") if details is not None else None
    return {"calls": 1, "input_tokens": int(_get(u, "prompt_tokens") or 0),
            "output_tokens": int(_get(u, "completion_tokens") or 0), "reasoning_tokens": int(reasoning or 0)}


def add_usage(total: Optional[dict[str, int]], more: Optional[dict[str, int]]) -> Optional[dict[str, int]]:
    """Sum two usage records (either may be None)."""
    if not more:
        return total
    if not total:
        return dict(more)
    return {k: int(total.get(k) or 0) + int(more.get(k) or 0) for k in ("calls", "input_tokens", "output_tokens",
                                                                          "reasoning_tokens")}


def _call_model(prompt: str, model: str, effort: str,
                timeout: Optional[float] = None) -> tuple[str, dict[str, int], Optional[str]]:
    """One model call. Returns (content, usage, effort actually sent). Raises ModelRefused on no
    content and CallTimeout when the wall-clock limit passes."""
    import litellm  # lazy: --no-llm paths never import it

    extra = _reasoning_kwargs(model, effort)
    seconds = resolve_timeout(timeout)
    with _silenced():
        resp = _with_deadline(lambda: litellm.completion(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS, timeout=seconds, **extra), seconds)
    msg = resp["choices"][0]["message"]
    content = _get(msg, "content")
    if not content:
        # A refusal comes back as content None with the reason in message.refusal.
        raise ModelRefused(str(_get(msg, "refusal") or "empty reply"))
    return content, _usage(resp), extra.get("reasoning_effort")


def build_prompt(report: Report) -> str:
    """The note's prompt: the fired findings with their evidence, the guardrails and the caveat.
    Asks for an explanation as the deliverable, never for the model's own deliberation."""
    s = report.shadow
    lines = [f"- [{f.severity}] {f.rule_id} on {f.location or 'the task'}: {f.message}" for f in report.findings]
    guards = [f"- {g.id}: {g.text}" for g in report.items]
    return (
        "A UX researcher used an AI model to label research data (a closed-label task). To see what can drive "
        "such labels, the same prompts were run through an open-weights shadow model"
        + (f" ({s.model})" if s else "") + " and probed: the data blanked, the worked examples removed, the label "
        "order reversed, leading wording neutralised, names swapped, and sparse-autoencoder features ablated. "
        "Rules turned the measurements into the findings and guardrails below.\n\n"
        "Write a short note (at most 200 words) for the researcher that explains, in plain language, what these "
        "findings mean for how they run the AI step and which guardrail to look at first, and why. Rules:\n"
        "- Use only the findings and numbers given. Do not add, remove or re-rate findings; invent no numbers, "
        "features or citations.\n"
        "- The shadow model is not the researcher's model: say what the findings suggest about the prompt design, "
        "never what their own model did.\n"
        "- Do not say whether any label is correct, and do not judge the data or the participants.\n"
        "- Feature labels are proposed labels from automated interpretation, not verified descriptions.\n\n"
        "Findings:\n" + ("\n".join(lines) or "- none fired") + "\n\nGuardrails:\n" + ("\n".join(guards) or "- none")
    )


def enrich(report: Report, model: Optional[str] = None, effort: Optional[str] = None,
           timeout: Optional[float] = None) -> Report:
    """Return a copy of the report with the model's note, or with a `model_note` that names the
    error. The input report is never mutated; findings are never touched."""
    model = resolve_model(model)
    effort = resolve_effort(effort)
    timeout = resolve_timeout(timeout)
    base = copy.deepcopy(report)
    try:
        text, usage, sent = _call_model(build_prompt(base), model, effort, timeout)
    except Exception as exc:  # never swallowed: the note names the error; the rule-based result stands
        return replace(base, model_note=failure_note(model, exc))
    return replace(base, enrichment=text, model=model, effort=sent, usage=usage)
