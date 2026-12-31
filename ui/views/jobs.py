"""
Background Jobs Dashboard View:
Displays tenant-scoped queued, running, retry-scheduled, completed, failed,
and cancelled background processing jobs with live progress, sanitized errors,
and cancel/retry actions.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from db.config import is_postgres_mode
from db.repositories import (
    DuplicateActiveJobError,
    InvalidJobStateError,
    OwnershipViolationError,
)
from ui.components.common import (
    has_streamlit_runtime,
    render_empty_state,
    render_page_header,
    render_worker_status_banner,
    run_live_section,
)
from ui.services import (
    cancel_job,
    format_timestamp,
    get_queue_overview_for_user,
    invalidate_documents_cache,
    list_document_jobs,
    log_and_format_error,
    retry_job,
)
from ui.state import open_document_workspace
from ui.theme import lucide_icon


_JOB_TYPE_LABELS = {
    "ocr_index": "OCR & FAISS Index",
    "summarize": "Document Summary",
}


def format_job_type_label(job_type: str | None) -> str:
    """Return a readable display label for a canonical job type."""
    key = str(job_type or "").strip().lower()
    return _JOB_TYPE_LABELS.get(key, key.replace("_", " ").title() or "Background Job")


def render_job_status_pill_html(job: dict[str, Any]) -> str:
    """Build an escaped HTML status pill representing a serialized ProcessingJob."""
    status = str(job.get("status") or "queued").lower()
    is_cancelling = bool(job.get("is_cancelling"))

    if is_cancelling:
        return (
            '<span class="status-pill status-pill-warn">'
            '<span style="width:6px;height:6px;border-radius:50%;background:#F59E0B;display:inline-block;"></span>'
            "Cancelling...</span>"
        )
    if status == "completed":
        return (
            '<span class="status-pill status-pill-success">'
            '<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
            "Completed</span>"
        )
    if status == "running":
        return (
            '<span class="status-pill status-pill-accent">'
            '<span style="width:6px;height:6px;border-radius:50%;background:#6366F1;display:inline-block;"></span>'
            "Running</span>"
        )
    if status == "retry_scheduled":
        return '<span class="status-pill status-pill-warn">Retry Scheduled</span>'
    if status == "queued":
        return '<span class="status-pill status-pill-accent">Queued</span>'
    if status == "failed":
        return '<span class="status-pill" style="background:rgba(239,68,68,0.12);color:#DC2626;">Failed</span>'
    if status == "cancelled":
        return '<span class="status-pill status-pill-muted">Cancelled</span>'
    return f'<span class="status-pill status-pill-muted">{html.escape(status.title())}</span>'


def format_job_progress_summary(job: dict[str, Any]) -> str:
    """Build concise, human-readable progress text for a serialized job."""
    job_type = str(job.get("job_type") or "")
    status = str(job.get("status") or "")
    stage = str(job.get("stage") or status or "queued")
    completed_u = int(job.get("completed_units") or 0)
    total_u = int(job.get("total_units") or 0)
    unit_name = "batches" if job_type == "summarize" else "pages"

    parts = [f"Stage: {stage}"]
    if total_u > 0:
        pct_int = int(round(float(job.get("progress_pct") or 0.0) * 100))
        parts.append(f"{completed_u}/{total_u} {unit_name} ({pct_int}%)")
    attempts = int(job.get("attempt_count") or 0)
    max_attempts = int(job.get("max_attempts") or 3)
    parts.append(f"Attempt {attempts}/{max_attempts}")
    return " · ".join(parts)


def render_jobs_page(documents: list[dict[str, Any]]) -> None:
    """Render the tenant-scoped Background Jobs monitor and control view."""
    if not is_postgres_mode():
        render_page_header(
            "Background Jobs",
            "Background job monitoring is available when running with PostgreSQL queue mode.",
            badge="Local Mode",
        )
        render_empty_state(
            "layers",
            "Synchronous Local Mode Active",
            "In APP_STORAGE_MODE=local, PDF indexing and document summarization run synchronously inside the app without a background job queue.",
        )
        return

    first_overview = get_queue_overview_for_user()
    first_jobs = list_document_jobs(limit=100)
    first_pass_data: tuple[dict[str, Any], list[dict[str, Any]]] | None = (
        first_overview,
        first_jobs,
    )
    ready_docs_by_id = {doc["document_id"]: doc for doc in documents}

    def _render_jobs_live() -> None:
        nonlocal first_pass_data
        if first_pass_data is not None:
            overview, all_jobs = first_pass_data
            first_pass_data = None
        else:
            overview = get_queue_overview_for_user()
            all_jobs = list_document_jobs(limit=100)

        active_pair_keys = {
            (item["document_id"], item["job_type"])
            for item in all_jobs
            if item.get("is_active")
        }

        active_count = int(overview.get("active_total", 0))
        prev_active = st.session_state.get("jobs_live_prev_active")
        st.session_state["jobs_live_prev_active"] = active_count
        if (
            prev_active is not None
            and prev_active > 0
            and active_count == 0
            and has_streamlit_runtime()
        ):
            invalidate_documents_cache()
            st.rerun()

        badge_text = (
            f"{active_count} active job(s)"
            if active_count > 0
            else f"{len(all_jobs)} job(s) recorded"
        )
        render_page_header(
            "Background Jobs",
            "Monitor queued, running, failed, and completed OCR, FAISS indexing, and summarization jobs.",
            badge=badge_text,
        )

        # Queue Summary KPI Cards
        queued_total = int(overview.get("queued", 0)) + int(overview.get("retry_scheduled", 0))
        running_total = int(overview.get("running", 0))
        completed_total = int(overview.get("completed", 0))
        attention_total = int(overview.get("failed", 0)) + int(overview.get("cancelled", 0))

        kpi_cards = [
            {
                "label": "Queued / Scheduled",
                "value": str(queued_total),
                "sub": f"{overview.get('retry_scheduled', 0)} retry scheduled",
                "icon": "layers",
                "color": "#6366F1",
                "bg": "rgba(99, 102, 241, 0.1)",
            },
            {
                "label": "Running Now",
                "value": str(running_total),
                "sub": "Active worker leases",
                "icon": "cpu",
                "color": "#0EA5E9",
                "bg": "rgba(14, 165, 233, 0.1)",
            },
            {
                "label": "Completed",
                "value": str(completed_total),
                "sub": "Finished background tasks",
                "icon": "check-circle",
                "color": "#10B981",
                "bg": "rgba(16, 185, 129, 0.12)",
            },
            {
                "label": "Failed / Cancelled",
                "value": str(attention_total),
                "sub": f"{overview.get('failed', 0)} failed · {overview.get('cancelled', 0)} cancelled",
                "icon": "shield",
                "color": "#F59E0B" if attention_total > 0 else "#64748B",
                "bg": "rgba(245, 158, 11, 0.12)" if attention_total > 0 else "rgba(100, 116, 139, 0.1)",
            },
        ]

        cols = st.columns(4, gap="medium")
        for col, card in zip(cols, kpi_cards):
            with col:
                icon_svg = lucide_icon(card["icon"], size=18, color=card["color"])
                st.html(
                    f"""
                    <div class="stat-card">
                        <div class="stat-card-top">
                            <span class="stat-card-label">{html.escape(card['label'])}</span>
                            <div class="stat-card-icon" style="background:{card['bg']};">
                                {icon_svg}
                            </div>
                        </div>
                        <div class="stat-card-value">{html.escape(card['value'])}</div>
                        <div class="stat-card-sub">{html.escape(card['sub'])}</div>
                    </div>
                    """
                )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        if active_count > 0:
            render_worker_status_banner(
                queued_count=queued_total,
                running_count=running_total,
                refresh_seconds=3,
            )

        # Filter and Refresh Bar
        f_col1, f_col2, f_col3 = st.columns([1.4, 1.4, 0.9], vertical_alignment="bottom")
        with f_col1:
            status_filter = st.selectbox(
                "Filter by status",
                options=["All", "Active", "Completed", "Failed", "Cancelled"],
                key="jobs_status_filter",
            )
        with f_col2:
            type_filter = st.selectbox(
                "Filter by job type",
                options=["All", "OCR & Index", "Summary"],
                key="jobs_type_filter",
            )
        with f_col3:
            if st.button(
                "Refresh Status",
                type="secondary",
                icon=":material/refresh:",
                width="stretch",
                key="jobs_refresh_btn",
            ):
                st.rerun()

        if not all_jobs:
            render_empty_state(
                "layers",
                "No background jobs yet",
                "Upload a PDF or start a full-document summary to see real-time job progress and history here.",
            )
            return

        filtered_jobs = []
        for job in all_jobs:
            st_name = str(job.get("status") or "")
            jt_name = str(job.get("job_type") or "")

            if status_filter == "Active" and not job.get("is_active"):
                continue
            elif status_filter == "Completed" and st_name != "completed":
                continue
            elif status_filter == "Failed" and st_name != "failed":
                continue
            elif status_filter == "Cancelled" and st_name != "cancelled":
                continue

            if type_filter == "OCR & Index" and jt_name != "ocr_index":
                continue
            elif type_filter == "Summary" and jt_name != "summarize":
                continue

            filtered_jobs.append(job)

        if not filtered_jobs:
            render_empty_state(
                "search",
                "No matching background jobs",
                "Try adjusting your status or job-type filters.",
            )
            return

        file_svg = lucide_icon("file-text", size=18, color="#6366F1")

        for job in filtered_jobs:
            job_id = job["job_id"]
            doc_id = job["document_id"]
            doc_name = job.get("document_name") or "Untitled Document"
            job_type = str(job.get("job_type") or "")
            type_label = format_job_type_label(job_type)
            status_pill = render_job_status_pill_html(job)
            progress_text = format_job_progress_summary(job)
            created_str = format_timestamp(job.get("created_at"))
            is_active = bool(job.get("is_active"))
            is_cancelling = bool(job.get("is_cancelling"))
            pct = max(0.0, min(1.0, float(job.get("progress_pct") or 0.0)))

            with st.container(border=True):
                top_left, top_right = st.columns([4.2, 1.8], vertical_alignment="center")
                with top_left:
                    st.html(
                        f"""
                        <div style="display:flex;align-items:center;gap:11px;min-width:0;">
                            <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.09);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                                {file_svg}
                            </div>
                            <div style="min-width:0;">
                                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                                    <span style="font-weight:600;font-size:0.94rem;color:#111827;">{html.escape(doc_name)}</span>
                                    <span class="status-pill status-pill-muted" style="font-size:0.7rem;padding:2px 8px;">{html.escape(type_label)}</span>
                                </div>
                                <div style="font-size:0.78rem;color:#64748B;">
                                    {html.escape(progress_text)} · Created {html.escape(created_str)} · Job #{html.escape(job_id[:8])}
                                </div>
                            </div>
                        </div>
                        """
                    )
                with top_right:
                    st.html(f'<div style="display:flex;justify-content:flex-end;">{status_pill}</div>')

                if is_active or int(job.get("total_units") or 0) > 0:
                    st.progress(pct)

                if job.get("status") == "retry_scheduled" and job.get("next_run_at"):
                    st.caption(f"Next automatic retry scheduled for {format_timestamp(job.get('next_run_at'))}.")

                err_msg = job.get("error_summary")
                if err_msg:
                    if job.get("status") == "failed":
                        st.error(err_msg)
                    elif job.get("status") in ("cancelled", "retry_scheduled"):
                        st.warning(err_msg)

                act_cols = st.columns([1.4, 1.4, 2.2])
                with act_cols[0]:
                    if is_active:
                        if st.button(
                            "Cancel Job",
                            type="secondary",
                            icon=":material/cancel:",
                            disabled=is_cancelling,
                            width="stretch",
                            key=f"jobs_cancel_{job_id}",
                        ):
                            try:
                                cancel_job(job_id)
                                st.toast("Cancellation requested.", icon=":material/cancel:")
                                st.rerun()
                            except (InvalidJobStateError, OwnershipViolationError):
                                invalidate_documents_cache()
                                st.toast("Job already finished or removed.", icon=":material/info:")
                                st.rerun()
                            except Exception as exc:
                                st.error(log_and_format_error("job cancellation", exc))
                    elif job.get("status") in ("failed", "cancelled"):
                        already_active = (doc_id, job_type) in active_pair_keys
                        if st.button(
                            "Retry Job",
                            type="primary",
                            icon=":material/replay:",
                            disabled=already_active,
                            help=(
                                "Another active job of this type is already queued or running."
                                if already_active
                                else "Re-queue this job for background processing"
                            ),
                            width="stretch",
                            key=f"jobs_retry_{job_id}",
                        ):
                            try:
                                retry_job(job_id)
                                st.toast("Re-queued background job.", icon=":material/schedule:")
                                st.rerun()
                            except DuplicateActiveJobError:
                                st.warning("An active job of this type is already queued or running.")
                            except InvalidJobStateError as exc:
                                st.warning(str(exc))
                            except OwnershipViolationError:
                                invalidate_documents_cache()
                                st.toast("Document or job no longer exists.", icon=":material/info:")
                                st.rerun()
                            except Exception as exc:
                                st.error(log_and_format_error("job retry", exc))

                with act_cols[1]:
                    if doc_id in ready_docs_by_id:
                        if st.button(
                            "Open Workspace",
                            type="secondary",
                            icon=":material/open_in_new:",
                            width="stretch",
                            key=f"jobs_open_{job_id}",
                        ):
                            open_document_workspace(ready_docs_by_id[doc_id])
                            st.rerun()

    run_live_section(
        _render_jobs_live,
        active=bool(first_overview.get("active_total", 0)),
        interval_seconds=3,
    )
