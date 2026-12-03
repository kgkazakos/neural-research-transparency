"""AI layer for neural-research-transparency.

Strictly additive. If no backend is configured or a call fails, this module returns
None and the rule-based report stands unchanged. It never reads or mutates any value
the engine computed. TEMPLATE: describe what this tool's AI layer produces.
"""

from __future__ import annotations

import contextlib
import io
import os
from typing import Optional

from .models import Report

DEFAULT_MODEL = "anthropic/claude-sonnet-5-5"  # TEMPLATE: the default chosen by paradigm (see scope)
MODEL_ENV = "CPR_LLM_MODEL"
MAX_TOKENS = 4000


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


class ModelRefused(RuntimeError):
    """The provider returned no content (a refusal or an empty reply)."""


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _get(obj, name):
    return obj.get(name) if hasattr(obj, "get") else getattr(obj, name, None)


def _call_model(prompt: str, model: str) -> str:
    import litellm  # lazy: --no-llm paths never import it

    with _silenced():
        resp = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}],
                                  max_tokens=MAX_TOKENS)
    msg = resp["choices"][0]["message"]
    content = _get(msg, "content")
    if not content:
        # A refusal comes back as content None with the reason in message.refusal.
        raise ModelRefused(str(_get(msg, "refusal") or "empty reply"))
    return content


def enrich(report: Report, model: Optional[str] = None) -> Optional[str]:
    """Return an enrichment string, or None if no model is configured or anything fails.

    TEMPLATE: replace the prompt with the tool's enrichment (trace, narrative, etc.).
    Ask for a written rationale as part of the deliverable, never for the model's own
    deliberation: that wording is refused (see CLAUDE.md).
    """
    model = resolve_model(model)
    lines = [f"- [{f.severity}] {f.message}" for f in report.findings] or ["- no findings"]
    prompt = (
        "You are assisting a human researcher. Explain these rule-based findings in plain "
        "language. Do not add, remove or re-score findings.\n" + "\n".join(lines)
    )
    try:
        return _call_model(prompt, model)
    except Exception:  # graceful degradation: the rule-based result stands
        return None
