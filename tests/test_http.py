from unittest.mock import patch

import httpx
import pytest

from landscape.sources._http import get_with_retry


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_retries_a_transport_error_with_backoff_then_succeeds():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            raise httpx.ConnectError("network down", request=request)
        return httpx.Response(200, json={"ok": True})

    with patch("landscape.sources._http.time.sleep") as sleep:
        response = get_with_retry(make_client(handler), "GET", "https://x/y")

    assert response.json() == {"ok": True}
    assert len(calls) == 3
    assert [c.args[0] for c in sleep.call_args_list] == [1.0, 2.0]  # exponential backoff


def test_gives_up_on_a_persistent_transport_error_after_the_attempt_limit():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectTimeout("timed out", request=request)

    with patch("landscape.sources._http.time.sleep"):
        with pytest.raises(httpx.ConnectTimeout):
            get_with_retry(make_client(handler), "GET", "https://x/y", attempts=3)

    assert len(calls) == 3


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retries_rate_limits_and_server_errors(status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status if len(calls) == 1 else 200, json={})

    with patch("landscape.sources._http.time.sleep"):
        response = get_with_retry(make_client(handler), "GET", "https://x/y")

    assert response.status_code == 200
    assert len(calls) == 2


@pytest.mark.parametrize("status", [400, 401, 404])
def test_does_not_retry_a_client_error_that_retrying_cannot_fix(status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status)

    with patch("landscape.sources._http.time.sleep") as sleep:
        with pytest.raises(httpx.HTTPStatusError):
            get_with_retry(make_client(handler), "GET", "https://x/y")

    assert len(calls) == 1
    sleep.assert_not_called()


def test_raises_the_last_status_error_when_a_server_error_never_clears():
    def handler(request):
        return httpx.Response(503)

    with patch("landscape.sources._http.time.sleep"):
        with pytest.raises(httpx.HTTPStatusError):
            get_with_retry(make_client(handler), "GET", "https://x/y", attempts=2)
