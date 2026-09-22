"""Minimal request-spacing rate limiter, shared by the source clients."""

from __future__ import annotations

import time


class RateLimiter:
    def __init__(self, min_seconds_between_calls: float) -> None:
        self.min_seconds_between_calls = min_seconds_between_calls
        self._last_call: float | None = None

    def wait(self) -> None:
        """Block, if needed, so at least `min_seconds_between_calls` has elapsed
        since the previous call. Only call this around an actual network request —
        never around a cache hit."""
        if self._last_call is not None:
            remaining = self.min_seconds_between_calls - (time.monotonic() - self._last_call)
            if remaining > 0:
                time.sleep(remaining)
        self._last_call = time.monotonic()
