"""neural-research-transparency: CPR Phase II, Frame X (Frame Name), tool N.

Runs a closed-label AI research step (coding, rating, a persona's answer) through an
open-weights shadow model, probes what moves its label, and turns the measurements into
methodology guardrails. The rules run on a recorded trace with no model (--no-llm); the
optional hosted model adds a plain-language note and a probe comparison.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .engine import analyze
from .models import AI_PARADIGM, AI_PARADIGM_RATIONALE, EXPORT_SCHEMA, Finding, Report, Task, Trace

__all__ = [
    "__version__",
    "AI_PARADIGM",
    "AI_PARADIGM_RATIONALE",
    "EXPORT_SCHEMA",
    "Finding",
    "Report",
    "Task",
    "Trace",
    "analyze",
]
