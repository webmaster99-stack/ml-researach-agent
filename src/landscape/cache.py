"""Disk cache for external HTTP and LLM calls, keyed by request.

Every entry is a JSON file named by the sha256 of a namespace + a caller-supplied
key (e.g. the request URL+params, or the LLM prompt+model+params). Re-running the
same topic should therefore cost nothing and make no network calls.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from landscape.config import REPO_ROOT

# Anchored to the repo root, not the cwd, so every entry point shares one cache.
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache"


class DiskCache:
    def __init__(self, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    def _path(self, namespace: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / namespace / f"{digest}.json"

    def get(self, namespace: str, key: str) -> Any | None:
        path = self._path(namespace, key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, namespace: str, key: str, value: Any) -> None:
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def __contains__(self, item: tuple[str, str]) -> bool:
        namespace, key = item
        return self._path(namespace, key).exists()


def make_key(*parts: Any) -> str:
    """Build a stable cache key out of arbitrary JSON-serializable parts."""
    return json.dumps(parts, sort_keys=True, default=str)
