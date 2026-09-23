"""Shared HTTP retry-with-backoff helper for the Semantic Scholar and
OpenAlex clients (spec §5.2). arXiv's client predates this and keeps its
own copy — not touched here, to avoid any risk to the working M1 pipeline.
"""

from __future__ import annotations

import time

import httpx


def get_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    attempts: int = 3,
    **kwargs: object,
) -> httpx.Response:
    """Retry on transient failures only: network errors, 429 (rate limit —
    may well succeed after backing off) and 5xx. A non-429 4xx (bad
    request, not found, ...) is a request-shape problem retrying can't
    fix, so it's raised on the first attempt instead of wasting the
    backoff delay three times over."""
    delay = 1.0
    for attempt in range(attempts):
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
            time.sleep(delay)
            delay *= 2
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")  # pragma: no cover
