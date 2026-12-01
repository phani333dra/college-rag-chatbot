"""Tests for bounded and respectful Groq rate-limit retries."""

import httpx
import pytest

from backend.app.services.groq_retry import call_with_rate_limit_retry


def _rate_limit_error(retry_after: str | None = None) -> httpx.HTTPStatusError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request, headers=headers)
    return httpx.HTTPStatusError(
        "rate limited",
        request=request,
        response=response,
    )


def test_retries_429_with_exponential_backoff_then_returns_success() -> None:
    calls = []
    delays = []

    def operation():
        calls.append(None)
        if len(calls) < 3:
            raise _rate_limit_error()
        return "success"

    result = call_with_rate_limit_retry(
        operation,
        sleep=delays.append,
    )

    assert result == "success"
    assert len(calls) == 3
    assert delays == [1.0, 2.0]


def test_retry_after_header_is_respected() -> None:
    calls = []
    delays = []

    def operation():
        calls.append(None)
        if len(calls) == 1:
            raise _rate_limit_error("3")
        return "success"

    assert call_with_rate_limit_retry(operation, sleep=delays.append) == "success"
    assert delays == [3.0]


def test_stops_after_two_retries_if_provider_keeps_returning_429() -> None:
    calls = []
    delays = []

    def operation():
        calls.append(None)
        raise _rate_limit_error()

    with pytest.raises(httpx.HTTPStatusError):
        call_with_rate_limit_retry(operation, sleep=delays.append)

    assert len(calls) == 3
    assert delays == [1.0, 2.0]


def test_does_not_retry_non_429_or_unreasonable_retry_after() -> None:
    calls = []
    delays = []

    def unavailable():
        calls.append(None)
        request = httpx.Request("POST", "https://api.groq.com")
        response = httpx.Response(503, request=request)
        raise httpx.HTTPStatusError(
            "unavailable",
            request=request,
            response=response,
        )

    with pytest.raises(httpx.HTTPStatusError):
        call_with_rate_limit_retry(unavailable, sleep=delays.append)
    assert len(calls) == 1
    assert delays == []

    def too_long():
        calls.append(None)
        raise _rate_limit_error("60")

    with pytest.raises(httpx.HTTPStatusError):
        call_with_rate_limit_retry(too_long, sleep=delays.append)
    assert len(calls) == 2
    assert delays == []
