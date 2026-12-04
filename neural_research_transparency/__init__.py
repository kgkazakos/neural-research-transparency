"""neural-research-transparency: CPR Phase II, Frame B (Glass-Box Methodology), tool 6.

Tests whether a closed-label AI research step (coding, rating, a persona's answer) is fragile
to its prompt design, on an open-weights shadow model whose internals it reads and, through
--compare-model, on the hosted model the researcher uses; turns the findings into
methodology guardrails. The rules run on a recorded trace with no model (--no-llm); the
optional hosted model adds a plain-language note and a probe comparison.
"""

from __future__ import annotations

__version__ = "0.2.0"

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
