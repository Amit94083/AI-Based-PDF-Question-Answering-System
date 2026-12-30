"""
Standalone CLI entry point for the PostgreSQL-backed background processing worker.

Usage:
    python worker.py [--once] [--poll-interval 5.0] [--lease-seconds 120] ...

Strict mode isolation:
- Refuses to start when `APP_STORAGE_MODE=local`.
- Requires `APP_STORAGE_MODE=postgres` and valid `DATABASE_URL`.
- Never imports Streamlit, `app.py`, UI views, or `ui.services`.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import uuid
from collections.abc import Sequence
from typing import Any

from app_logging import get_logger, sanitize_error_message
from db.config import (
    DatabaseConfigError,
    get_database_url,
    get_storage_mode,
    reset_db_engine,
)
from db.repositories import (
    MAX_JOB_LEASE_SECONDS,
    MIN_JOB_LEASE_SECONDS,
    VALID_JOB_TYPES,
    _validate_worker_id,
)
from jobs.queue import HeartbeatShutdownError, validate_heartbeat_schedule
from jobs.runner import WorkerConfig, run_worker_loop

logger = get_logger("worker")

DEFAULT_POLL_INTERVAL = 5.0
DEFAULT_LEASE_SECONDS = 120
DEFAULT_RECLAIM_INTERVAL = 30.0
MAX_POLL_INTERVAL = 3600.0


def default_worker_id() -> str:
    host = (socket.gethostname() or "worker").strip()[:32]
    safe_host = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in host) or "worker"
    return f"{safe_host}-pid{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _parse_job_types(raw_values: list[str] | None) -> tuple[str, ...] | None:
    if not raw_values:
        return None
    collected: list[str] = []
    for raw in raw_values:
        for part in str(raw).split(","):
            clean = part.strip()
            if not clean:
                continue
            if clean not in VALID_JOB_TYPES:
                raise ValueError(
                    f"Unsupported job type {clean!r}. Expected one of: {', '.join(sorted(VALID_JOB_TYPES))}."
                )
            if clean not in collected:
                collected.append(clean)
    return tuple(collected) if collected else None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone PostgreSQL background worker for PDF AI Assistant."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Claim and process at most one available job, then exit.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Maximum number of jobs to process before exiting.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=float(os.getenv("WORKER_POLL_INTERVAL_SECONDS") or DEFAULT_POLL_INTERVAL),
        help=f"Seconds to wait between empty-queue polls (default: {DEFAULT_POLL_INTERVAL}).",
    )
    parser.add_argument(
        "--lease-seconds",
        type=int,
        default=int(os.getenv("WORKER_LEASE_SECONDS") or DEFAULT_LEASE_SECONDS),
        help=f"Worker job lease duration in seconds ({MIN_JOB_LEASE_SECONDS}-{MAX_JOB_LEASE_SECONDS}).",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=None,
        help="Optional heartbeat renewal interval in seconds (<= 1/3 of --lease-seconds and within safety margin).",
    )
    parser.add_argument(
        "--reclaim-interval",
        type=float,
        default=DEFAULT_RECLAIM_INTERVAL,
        help=f"Seconds between stale-lease recovery sweeps (default: {DEFAULT_RECLAIM_INTERVAL}).",
    )
    parser.add_argument(
        "--worker-id",
        type=str,
        default=default_worker_id(),
        help="Unique worker identifier (1-128 non-control characters).",
    )
    parser.add_argument(
        "--job-type",
        dest="job_types",
        action="append",
        default=None,
        help="Restrict polling to specific job types (`ocr_index`, `summarize`). Repeatable or comma-separated.",
    )
    return parser


def parse_and_validate_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        worker_id = _validate_worker_id(args.worker_id)
    except ValueError as exc:
        parser.error(str(exc))

    if args.poll_interval <= 0 or args.poll_interval > MAX_POLL_INTERVAL:
        parser.error(f"--poll-interval must be > 0 and <= {MAX_POLL_INTERVAL}.")

    if args.lease_seconds < MIN_JOB_LEASE_SECONDS or args.lease_seconds > MAX_JOB_LEASE_SECONDS:
        parser.error(
            f"--lease-seconds must be between {MIN_JOB_LEASE_SECONDS} and {MAX_JOB_LEASE_SECONDS}."
        )

    try:
        _, validated_hb, _ = validate_heartbeat_schedule(
            args.lease_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval,
            min_lease_seconds=float(MIN_JOB_LEASE_SECONDS),
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.reclaim_interval < 1.0 or args.reclaim_interval > MAX_POLL_INTERVAL:
        parser.error(f"--reclaim-interval must be between 1.0 and {MAX_POLL_INTERVAL}.")

    if args.max_jobs is not None and args.max_jobs <= 0:
        parser.error("--max-jobs must be a positive integer.")

    try:
        parsed_types = _parse_job_types(args.job_types)
    except ValueError as exc:
        parser.error(str(exc))

    config = WorkerConfig(
        worker_id=worker_id,
        poll_interval_seconds=float(args.poll_interval),
        lease_seconds=int(args.lease_seconds),
        heartbeat_interval_seconds=(
            validated_hb if args.heartbeat_interval is not None else None
        ),
        reclaim_interval_seconds=float(args.reclaim_interval),
        job_types=parsed_types,
    )
    return argparse.Namespace(
        config=config,
        once=bool(args.once),
        max_jobs=args.max_jobs,
    )


def _install_signal_handlers(shutdown_event: threading.Event) -> list[tuple[int, Any]]:
    previous: list[tuple[int, Any]] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        logger.info("Received shutdown signal (%s); stopping worker loop gracefully.", signum)
        shutdown_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            prev = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
            previous.append((sig, prev))
        except (ValueError, OSError):
            # Signal registration is only allowed on main interpreter thread.
            pass
    return previous


def _restore_signal_handlers(previous: list[tuple[int, Any]]) -> None:
    for sig, handler in previous:
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def main(
    argv: Sequence[str] | None = None,
    *,
    shutdown_event: threading.Event | None = None,
) -> int:
    """Validate storage mode, configure graceful shutdown, and run the worker."""
    parsed = parse_and_validate_args(argv)
    config: WorkerConfig = parsed.config

    try:
        storage_mode = get_storage_mode()
    except DatabaseConfigError as exc:
        msg = sanitize_error_message(exc)
        logger.error("Worker configuration error: %s", msg)
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    if storage_mode != "postgres":
        msg = (
            "Background worker requires APP_STORAGE_MODE=postgres. "
            "Current mode is 'local', which runs document processing synchronously; exiting safely."
        )
        logger.error(msg)
        print(msg, file=sys.stderr)
        return 1

    try:
        get_database_url(required=True)
    except DatabaseConfigError as exc:
        msg = sanitize_error_message(exc)
        logger.error("Worker database configuration error: %s", msg)
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    stop_event = shutdown_event if shutdown_event is not None else threading.Event()
    previous_handlers = _install_signal_handlers(stop_event)

    logger.info(
        "Starting PostgreSQL background worker (worker_id=%s, once=%s, lease=%ss, poll=%.1fs).",
        config.worker_id,
        parsed.once,
        config.lease_seconds,
        config.poll_interval_seconds,
    )
    try:
        processed = run_worker_loop(
            config,
            shutdown_event=stop_event,
            once=parsed.once,
            max_jobs=parsed.max_jobs,
        )
        logger.info(
            "Background worker stopped cleanly (worker_id=%s, jobs_processed=%s).",
            config.worker_id,
            processed,
        )
        return 0
    except KeyboardInterrupt:
        logger.info("Worker interrupted cleanly (worker_id=%s).", config.worker_id)
        return 0
    except HeartbeatShutdownError as exc:
        logger.error("Worker stopped due to unsafe heartbeat shutdown: %s", sanitize_error_message(exc))
        return 1
    except Exception as exc:
        logger.error("Worker terminated due to error: %s", sanitize_error_message(exc))
        return 1
    finally:
        _restore_signal_handlers(previous_handlers)
        reset_db_engine()


if __name__ == "__main__":
    raise SystemExit(main())
