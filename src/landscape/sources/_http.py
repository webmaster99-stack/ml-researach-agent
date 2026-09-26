"""Shared HTTP retry-with-backoff helper for the Semantic Scholar and
OpenAlex clients (spec §5.2). arXiv's client predates this and keeps its
own copy — not touched here, to avoid any risk to the working M1 pipeline.
"""

from __future__ import annotations

import time

import httpx


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """The server's `Retry-After` (delta-seconds form) if it sent a usable one."""
    try:
        return max(0.0, float(response.headers["Retry-After"]))
    except (KeyError, ValueError):
        return None


def get_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    **kwargs: object,
) -> httpx.Response:
    """Retry on transient failures only: network errors, 429 (rate limit —
    may well succeed after backing off) and 5xx. A non-429 4xx (bad
    request, not found, ...) is a request-shape problem retrying can't
    fix, so it's raised on the first attempt instead of wasting the
    backoff delay three times over.

    The wait doubles from `initial_delay` each retry, or follows the server's
    `Retry-After` when it sends one; either way it is capped at `max_delay`.
    """
    delay = initial_delay
    for attempt in range(attempts):
        wait = delay
        try:
            response = client.request(method, url, **kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status != 429 and 400 <= status < 500:
                raise
            if attempt == attempts - 1:
                raise
            retry_after = _retry_after_seconds(exc.response)
            if retry_after is not None:
                wait = retry_after
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
        time.sleep(min(wait, max_delay))
        delay *= 2
    raise AssertionError("unreachable")  # pragma: no cover
