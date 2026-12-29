"""
Centralized logging hierarchy and error/log secret sanitization for PDF AI Assistant.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

ROOT_LOGGER_NAME = "pdf_ai_assistant"

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+=/]+", flags=re.IGNORECASE),
    re.compile(r"([?&](?:api_)?key=)[^&\s'\"]+", flags=re.IGNORECASE),
    re.compile(r"(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^'\",\s}]+", flags=re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{16,}\b"),
]


def _known_env_secrets() -> list[str]:
    """Return non-empty secret env values (never exposed) solely for redaction."""
    secrets: list[str] = []
    for var in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        val = (os.getenv(var) or "").strip()
        if len(val) >= 8:
            secrets.append(val)
    return secrets


def redact_sensitive_text(text: str) -> str:
    """Redact API keys, Bearer tokens, and query-param credentials from a string."""
    cleaned = text
    for secret in _known_env_secrets():
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub(r"\1[REDACTED]" if pat.groups else "[REDACTED]", cleaned)
    return cleaned


def sanitize_error_message(error: Exception | str | None, max_len: int = 240) -> str:
    """
    Produce a secret-redacted diagnostic summary preserving exception class,
    category, and HTTP status without exposing keys, headers, or document text.
    """
    if error is None:
        return "Unknown error"

    raw = " ".join(str(error).split())
    exc_prefix = ""
    if isinstance(error, Exception):
        cls_name = type(error).__name__
        if not raw:
            return cls_name
        if not raw.startswith(f"{cls_name}:"):
            exc_prefix = f"{cls_name}: "

    redacted = redact_sensitive_text(f"{exc_prefix}{raw}")
    if len(redacted) > max_len:
        redacted = redacted[:max_len] + "..."
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips potential credentials from messages, args, and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_sensitive_text(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
            elif isinstance(record.msg, str):
                record.msg = redact_sensitive_text(record.msg)
            if record.exc_text:
                record.exc_text = redact_sensitive_text(record.exc_text)
        except Exception:
            pass
        return True


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the single centralized root logger for pdf_ai_assistant."""
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if not any(isinstance(f, SecretRedactingFilter) for f in root.filters):
        root.addFilter(SecretRedactingFilter())
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        handler.addFilter(SecretRedactingFilter())
        root.addHandler(handler)
    else:
        for h in root.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in h.filters):
                h.addFilter(SecretRedactingFilter())
    if root.level == logging.NOTSET:
        root.setLevel(level)
    return root


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger inside the centralized `pdf_ai_assistant` hierarchy."""
    configure_logging()
    if not name or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    clean_name = name.removeprefix(f"{ROOT_LOGGER_NAME}.")
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{clean_name}")
