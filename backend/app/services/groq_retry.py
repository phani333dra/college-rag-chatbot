"""Bounded retry helpers for Groq 429 rate-limit responses."""

import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import TypeVar

T = TypeVar("T")
MAX_GROQ_RATE_LIMIT_RETRIES = 2
GROQ_RATE_LIMIT_BASE_DELAY_SECONDS = 1.0
MAX_RETRY_AFTER_SECONDS = 30.0


def call_with_rate_limit_retry(
    operation: Callable[[], T],
    *,
    on_retry: Callable[[int, float], None] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """Retry 429s with bounded exponential delay or the provider's Retry-After."""
    retries = 0
    sleeper = sleep or time.sleep
    while True:
        try:
            return operation()
        except Exception as error:
            if _http_status(error) != 429 or retries >= MAX_GROQ_RATE_LIMIT_RETRIES:
                raise

            retry_after = _retry_after_seconds(error)
            if retry_after is not None:
                if retry_after > MAX_RETRY_AFTER_SECONDS:
                    raise
                delay = retry_after
            else:
                delay = GROQ_RATE_LIMIT_BASE_DELAY_SECONDS * (2**retries)

            retries += 1
            if on_retry is not None:
                on_retry(retries, delay)
            sleeper(delay)


def _http_status(error: Exception) -> int | None:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code
    return None


def _retry_after_seconds(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    retry_after = headers.get("retry-after")
    if retry_after is None:
        return None
    try:
        seconds = float(retry_after)
        return max(0.0, seconds) if isfinite(seconds) else None
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(retry_after))
            if not isinstance(retry_at, datetime):
                return None
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
        except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
            return None
