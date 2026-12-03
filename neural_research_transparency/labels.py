"""Neuronpedia's proposed labels for SAE features, fetched at display time and cached locally.

The labels are machine-written descriptions (Neuronpedia's automated explanations), not verified
ones, and they are not redistributed with this tool: traces and the watchlist carry feature
indices only. A label is fetched the first time it is shown, from the Neuronpedia API, and kept
in a local cache. With fetching off, or offline, a feature shows its index and link alone.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

NEURONPEDIA_API = "https://www.neuronpedia.org/api/feature"
NEURONPEDIA_WEB = "https://www.neuronpedia.org"


def cache_dir() -> Path:
    return Path(os.environ.get("NRT_CACHE") or Path.home() / ".cache" / "neural-research-transparency")


def fetching_default() -> bool:
    """Labels are fetched unless NRT_NO_LABELS is set (or --no-labels is given)."""
    return os.environ.get("NRT_NO_LABELS", "").lower() not in ("1", "true", "yes")


def feature_url(neuronpedia_id: str, index: int) -> Optional[str]:
    return f"{NEURONPEDIA_WEB}/{neuronpedia_id}/{index}" if neuronpedia_id else None


class Labels:
    """Proposed labels for one Neuronpedia source (for example gemma-3-4b-it/17-gemmascope-2-res-16k)."""

    def __init__(self, neuronpedia_id: str, fetch: bool = True):
        self.id = neuronpedia_id
        self.fetch = fetch and bool(neuronpedia_id)
        self.path = cache_dir() / "neuronpedia" / (neuronpedia_id.replace("/", "__") + ".json")
        self.cache: dict[str, str] = {}
        if neuronpedia_id and self.path.exists():
            self.cache = json.loads(self.path.read_text("utf-8"))
        self.failed = 0

    def _fetch_one(self, index: int) -> Optional[str]:
        import urllib.request

        try:
            with urllib.request.urlopen(f"{NEURONPEDIA_API}/{self.id}/{index}", timeout=20) as r:
                d = json.load(r)
        except Exception:
            return None
        ex = d.get("explanations") or []
        return (ex[0].get("description") or "").strip() if ex else ""

    def prefetch(self, indices: Iterable[int]) -> None:
        """Fetch every label not yet cached, a few at a time, and save the cache."""
        todo = sorted({int(i) for i in indices if str(int(i)) not in self.cache})
        if not self.fetch or not todo:
            return
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i, label in zip(todo, pool.map(self._fetch_one, todo)):
                if label is None:
                    self.failed += 1
                else:
                    self.cache[str(i)] = label
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, indent=0, sort_keys=True), "utf-8")

    def get(self, index: int) -> str:
        """The cached label, or "" (not fetched, unavailable or none written)."""
        return self.cache.get(str(int(index)), "")
