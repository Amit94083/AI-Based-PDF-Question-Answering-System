"""
Cooperative cancellation primitives for synchronous and background processing.

Pure standard-library module with zero Streamlit, database, or AI provider
dependencies so backend pipelines and future workers can share one contract.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Union


CancellationSignal = Union[threading.Event, Callable[[], bool], None]


class ProcessingCancelledError(RuntimeError):
    """Raised when active document processing or summarization is cancelled."""


def is_cancellation_requested(signal: CancellationSignal | Any = None) -> bool:
    """
    Inspect an optional cancellation signal without blocking or raising on `None`.
    Supports `threading.Event` (or any object with `.is_set()`) and callables.
    """
    if signal is None:
        return False
    is_set_fn = getattr(signal, "is_set", None)
    if callable(is_set_fn):
        return bool(is_set_fn())
    if callable(signal):
        return bool(signal())
    raise TypeError(
        "Unsupported cancellation signal: expected None, threading.Event, or Callable[[], bool]."
    )


def check_cancellation(
    signal: CancellationSignal | Any = None,
    *,
    message: str = "Processing was cancelled.",
) -> None:
    """Raise `ProcessingCancelledError` immediately if cancellation was requested."""
    if is_cancellation_requested(signal):
        raise ProcessingCancelledError(message)


def wait_with_cancellation(
    seconds: float,
    signal: CancellationSignal | Any = None,
    *,
    poll_interval: float = 0.1,
    message: str = "Processing was cancelled.",
) -> None:
    """
    Sleep for up to `seconds`, returning early with `ProcessingCancelledError`
    when `signal` becomes set/truthy. Preserves `time.sleep()` when `signal` is None.
    """
    check_cancellation(signal, message=message)

    delay = float(seconds)
    if delay <= 0.0:
        return

    if signal is None:
        time.sleep(delay)
        return

    wait_fn = getattr(signal, "wait", None)
    is_set_fn = getattr(signal, "is_set", None)
    if callable(wait_fn) and callable(is_set_fn):
        signalled = bool(wait_fn(timeout=delay))
        if signalled or bool(is_set_fn()):
            raise ProcessingCancelledError(message)
        return

    if not callable(signal):
        raise TypeError(
            "Unsupported cancellation signal: expected None, threading.Event, or Callable[[], bool]."
        )

    step_limit = max(0.01, float(poll_interval))
    deadline = time.monotonic() + delay
    while True:
        check_cancellation(signal, message=message)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(step_limit, remaining))

    check_cancellation(signal, message=message)
