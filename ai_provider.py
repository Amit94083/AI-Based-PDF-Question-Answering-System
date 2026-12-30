"""
AI Provider Client: Gemini (primary) and configurable OpenRouter fallback,
with explicit HTTP timeouts, bounded exponential-backoff retry, Retry-After support,
and secret-safe logging.
"""

from __future__ import annotations

import email.utils
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app_logging import get_logger, sanitize_error_message
from processing_cancellation import (
    CancellationSignal,
    ProcessingCancelledError,
    check_cancellation,
    wait_with_cancellation,
)

load_dotenv()

logger = get_logger("ai_provider")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"
# Safer default: leave fallback disabled unless an explicit vetted model is configured in .env
OPENROUTER_MODEL = (os.getenv("OPENROUTER_MODEL") or "").strip()

# Explicit finite timeouts
GEMINI_QA_TIMEOUT_MS = 60_000
GEMINI_OCR_TIMEOUT_MS = 90_000
OPENROUTER_TIMEOUT_SECONDS = 60

# Bounded retry defaults
DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY_SECONDS = 1.5
DEFAULT_MAX_DELAY_SECONDS = 20.0

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 422})

T = TypeVar("T")


class PermanentProviderError(RuntimeError):
    """Non-retryable provider failure (e.g., invalid auth, bad request, disabled fallback)."""


class ProviderRetryExhaustedError(RuntimeError):
    """Raised after bounded retries on transient errors are exhausted."""


_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENT: Any = None
_CACHED_CLIENT_KEY: tuple[str, int, Any] | None = None

_PERMANENT_ERROR_MARKERS = (
    "api key is missing",
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "unauthorized",
    "permission_denied",
    "permission denied",
    "forbidden",
    "invalid_argument",
    "invalid argument",
    "bad request",
    "not configured",
)

_TRANSIENT_ERROR_MARKERS = (
    "rate limit",
    "rate-limit",
    "too many requests",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "temporarily unavailable",
    "service unavailable",
    "overloaded",
    "high demand",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "connection error",
    "temporarily failed",
)


def extract_http_status(error: Exception | None) -> int | None:
    """Extract numeric HTTP status code from SDK/requests exceptions when present."""
    if error is None:
        return None
    for attr in ("code", "status_code"):
        val = getattr(error, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    resp = getattr(error, "response", None)
    if resp is not None:
        for attr in ("status_code", "code"):
            val = getattr(resp, attr, None)
            if isinstance(val, int) and 100 <= val <= 599:
                return val
    msg = str(error)
    m = re.search(r"\b(400|401|403|404|408|422|429|500|502|503|504)\b", msg)
    if m:
        return int(m.group(1))
    return None


def extract_retry_after_seconds(
    error: Exception | None,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
) -> float | None:
    """Parse numeric or HTTP-date Retry-After headers, clamped to [0, max_delay]."""
    if error is None:
        return None
    headers = getattr(error, "headers", None)
    if headers is None:
        resp = getattr(error, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None

    raw_val = None
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                raw_val = str(v).strip()
                break
    elif isinstance(headers, dict):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                raw_val = str(v).strip()
                break

    if not raw_val:
        return None

    try:
        secs = float(raw_val)
        return max(0.0, min(secs, max_delay))
    except ValueError:
        pass

    try:
        dt = email.utils.parsedate_to_datetime(raw_val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, min(delta, max_delay))
    except (TypeError, ValueError, OverflowError):
        return None


def is_retryable_error(error: Exception) -> bool:
    """Return True only for transient network/timeout/rate-limit/5xx errors."""
    if isinstance(error, (PermanentProviderError, ProviderRetryExhaustedError, ValueError)):
        return False

    status = extract_http_status(error)
    if status is not None:
        if status in PERMANENT_STATUS_CODES:
            return False
        if status in RETRYABLE_STATUS_CODES:
            return True

    lower = str(error).lower()
    if any(tok in lower for tok in _PERMANENT_ERROR_MARKERS):
        return False

    if isinstance(error, (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError)):
        return True

    # Catch httpx transport/timeout errors when google-genai raises them directly
    exc_type_name = type(error).__name__.lower()
    if any(tok in exc_type_name for tok in ("timeout", "connect", "network", "remoteprotocol", "transport")):
        return True

    if any(tok in lower for tok in _TRANSIENT_ERROR_MARKERS):
        return True

    return False


def run_with_retry(
    func: Callable[[], T],
    *,
    max_attempts: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    max_delay: float = DEFAULT_MAX_DELAY_SECONDS,
    operation: str = "AI provider request",
    cancellation_signal: CancellationSignal = None,
) -> T:
    """
    Execute `func` with bounded exponential backoff on transient failures,
    honoring Retry-After headers, failing immediately on permanent errors,
    and respecting cooperative cancellation signals without wrapping them.
    """
    attempts = max(1, int(max_attempts))
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        check_cancellation(cancellation_signal)
        try:
            return func()
        except ProcessingCancelledError:
            raise
        except Exception as exc:
            last_error = exc
            if not is_retryable_error(exc):
                logger.warning(
                    "%s failed with non-retryable %s: %s",
                    operation,
                    type(exc).__name__,
                    sanitize_error_message(exc),
                )
                if isinstance(exc, PermanentProviderError):
                    raise
                raise PermanentProviderError(sanitize_error_message(exc)) from exc

            if attempt >= attempts:
                break

            exp_delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            retry_after = extract_retry_after_seconds(exc, max_delay=max_delay)
            wait_seconds = max(exp_delay, retry_after) if retry_after is not None else exp_delay
            wait_seconds = max(0.0, min(wait_seconds, max_delay))

            logger.warning(
                "%s transient failure on attempt %d/%d (%s); retrying in %.2fs.",
                operation,
                attempt,
                attempts,
                sanitize_error_message(exc, max_len=140),
                wait_seconds,
            )
            if wait_seconds > 0:
                wait_with_cancellation(wait_seconds, cancellation_signal)

    summary = sanitize_error_message(last_error)
    logger.error("%s failed after %d attempt(s): %s", operation, attempts, summary)
    raise ProviderRetryExhaustedError(
        f"{operation} failed after {attempts} attempts: {summary}"
    ) from last_error


def build_gemini_http_options(timeout_ms: int = GEMINI_QA_TIMEOUT_MS) -> genai_types.HttpOptions:
    """Build HttpOptions with explicit finite timeout and single SDK attempt."""
    return genai_types.HttpOptions(
        timeout=int(timeout_ms),
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )


def get_gemini_client(
    api_key: str | None = None,
    timeout_ms: int = GEMINI_QA_TIMEOUT_MS,
) -> Any:
    """Return a thread-safe cached Gemini SDK client with finite HTTP timeout."""
    global _CACHED_CLIENT, _CACHED_CLIENT_KEY
    resolved_key = (api_key if api_key is not None else GEMINI_API_KEY) or ""
    if not resolved_key.strip():
        raise PermanentProviderError("Gemini API key is missing!")

    cache_sig = (resolved_key, int(timeout_ms), genai.Client)
    with _CLIENT_LOCK:
        if _CACHED_CLIENT is not None and _CACHED_CLIENT_KEY == cache_sig:
            return _CACHED_CLIENT
        client = genai.Client(
            api_key=resolved_key,
            http_options=build_gemini_http_options(timeout_ms),
        )
        _CACHED_CLIENT = client
        _CACHED_CLIENT_KEY = cache_sig
        return client


def is_openrouter_configured() -> bool:
    """Return True only when both an OpenRouter key and explicit model are configured."""
    return bool((OPENROUTER_API_KEY or "").strip() and (OPENROUTER_MODEL or "").strip())


def generate_with_gemini(
    prompt: str,
    cancellation_signal: CancellationSignal = None,
) -> str:
    """Generate text via primary Gemini model with explicit timeout and bounded retries."""
    check_cancellation(cancellation_signal)
    if not (GEMINI_API_KEY or "").strip():
        raise PermanentProviderError("Gemini API key is missing!")

    def _call() -> str:
        check_cancellation(cancellation_signal)
        client = get_gemini_client(
            api_key=GEMINI_API_KEY,
            timeout_ms=GEMINI_QA_TIMEOUT_MS,
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if not text:
            raise ValueError("Gemini returned an empty response.")
        return text

    return run_with_retry(
        _call,
        max_attempts=DEFAULT_MAX_RETRIES,
        operation="Gemini generate_content",
        cancellation_signal=cancellation_signal,
    )


def generate_with_openrouter(
    prompt: str,
    cancellation_signal: CancellationSignal = None,
) -> str:
    """Generate text via OpenRouter only when both key and vetted model are configured."""
    check_cancellation(cancellation_signal)
    api_key = (OPENROUTER_API_KEY or "").strip()
    model_name = (OPENROUTER_MODEL or "").strip()

    if not api_key:
        raise PermanentProviderError("OpenRouter fallback disabled: credentials not configured.")
    if not model_name:
        raise PermanentProviderError(
            "OpenRouter fallback disabled: OPENROUTER_MODEL is not configured."
        )

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
    }

    def _call() -> str:
        check_cancellation(cancellation_signal)
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=OPENROUTER_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        result = response.json()
        choices = result.get("choices") or []
        answer = choices[0]["message"]["content"] if choices else None
        if not answer:
            raise ValueError("OpenRouter returned an empty response.")
        return answer

    return run_with_retry(
        _call,
        max_attempts=DEFAULT_MAX_RETRIES,
        operation="OpenRouter chat completion",
        cancellation_signal=cancellation_signal,
    )


def generate_answer(
    prompt: str,
    cancellation_signal: CancellationSignal = None,
) -> tuple[str, str]:
    """Try Gemini first, then configured OpenRouter fallback without leaking secrets."""
    check_cancellation(cancellation_signal)
    try:
        answer = generate_with_gemini(
            prompt,
            cancellation_signal=cancellation_signal,
        )
        return answer, "Gemini"
    except ProcessingCancelledError:
        raise
    except Exception as gemini_err:
        check_cancellation(cancellation_signal)
        gemini_summary = sanitize_error_message(gemini_err)
        logger.warning("Primary Gemini request failed: %s", gemini_summary)

        try:
            answer = generate_with_openrouter(
                prompt,
                cancellation_signal=cancellation_signal,
            )
            return answer, "OpenRouter"
        except ProcessingCancelledError:
            raise
        except PermanentProviderError as fb_disabled:
            # Preserve sanitized Gemini error context (rate limit / timeout / auth) without
            # exposing false credential tokens when fallback is simply unconfigured.
            raise RuntimeError(
                f"Gemini failed ({gemini_summary}); {sanitize_error_message(fb_disabled)}"
            ) from gemini_err
        except Exception as fb_err:
            raise ProviderRetryExhaustedError(
                f"Both AI providers failed. Gemini: {gemini_summary}; "
                f"OpenRouter: {sanitize_error_message(fb_err)}"
            ) from fb_err


if __name__ == "__main__":
    sample_question = "Explain what Machine Learning is."
    ans, prov = generate_answer(sample_question)
    print("\nFINAL ANSWER")
    print("----------------------")
    print(ans)
    print("\nAI Provider:", prov)
