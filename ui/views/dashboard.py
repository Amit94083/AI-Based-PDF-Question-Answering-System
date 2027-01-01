"""
Main Dashboard View: Welcome Hero, PDF Upload Section, 4 Real Statistics Cards,
and Quick Access to Recent Documents.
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
    render_pdf_upload_widget,
    render_worker_status_banner,
    run_live_section,
)
from ui.services import (
    cancel_job,
    format_date_short,
    format_file_size,
    get_dashboard_stats,
    get_queue_overview_for_user,
    invalidate_documents_cache,
    list_user_documents_with_status,
    log_and_format_error,
    resolve_document_display_status,
    retry_job,
)
from ui.state import open_document_workspace
from ui.theme import lucide_icon
from ui.views.jobs import (
    format_job_progress_summary,
    format_job_type_label,
    render_job_status_pill_html,
)


def render_dashboard(documents: list[dict[str, Any]]) -> None:
    """Render the SaaS Dashboard landing view."""
    if st.session_state.pop("new_chat_notice", False):
        st.info("Upload and process a PDF below to start a new AI conversation.")
    queued_notice = st.session_state.pop("upload_queued_notice", None)
    if queued_notice:
        st.success(str(queued_notice))

    sparkle_svg = lucide_icon("sparkles", size=14, color="#6366F1")

    # Welcome Hero
    st.html(
        f"""
        <div class="saas-hero">
            <div class="saas-hero-badge">
                {sparkle_svg}
                <span>Semantic Retrieval · Grounded Citations</span>
            </div>
            <h1>Your Documents. Your Answers. Powered by AI.</h1>
            <p>Upload your PDFs and get accurate, context-aware answers in seconds.</p>
        </div>
        """
    )

    # Four Statistics Cards (Real Data Only)
    stats = get_dashboard_stats(documents, st.session_state.conversations)

    vdb_color = "#10B981" if stats["vdb_healthy"] else "#F59E0B"
    vdb_bg = "rgba(16, 185, 129, 0.12)" if stats["vdb_healthy"] else "rgba(245, 158, 11, 0.12)"

    cards = [
        {
            "label": "Total Documents",
            "value": str(stats["total_documents"]),
            "sub": f"{stats['total_pages']} total pages indexed" if stats["total_documents"] else "No PDFs uploaded yet",
            "icon": "file-text",
            "color": "#6366F1",
            "bg": "rgba(99, 102, 241, 0.1)",
        },
        {
            "label": "Total Questions Asked",
            "value": str(stats["total_questions"]),
            "sub": "Across all document chats",
            "icon": "help-circle",
            "color": "#8B5CF6",
            "bg": "rgba(139, 92, 246, 0.1)",
        },
        {
            "label": "Total Conversations",
            "value": str(stats["total_conversations"]),
            "sub": "Saved interactive threads",
            "icon": "message-square",
            "color": "#0EA5E9",
            "bg": "rgba(14, 165, 233, 0.1)",
        },
        {
            "label": "Vector Database Status",
            "value": stats["vdb_status"],
            "sub": stats["vdb_detail"],
            "icon": "database",
            "color": vdb_color,
            "bg": vdb_bg,
        },
    ]

    cols = st.columns(4, gap="medium")
    for col, card in zip(cols, cards):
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

    st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)

    # Document Upload Section
    with st.container(border=True):
        render_pdf_upload_widget("dashboard_pdf_uploader")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    pg_mode = is_postgres_mode()
    first_overview = get_queue_overview_for_user() if pg_mode else None
    first_recent_docs = list_user_documents_with_status() if pg_mode else documents
    first_pass_data: tuple[dict[str, Any] | None, list[dict[str, Any]]] | None = (
        first_overview,
        first_recent_docs,
    )
    ready_docs_by_id = {d["document_id"]: d for d in documents}

    def _render_dash_live() -> None:
        nonlocal first_pass_data
        if first_pass_data is not None:
            queue_overview, recent_docs = first_pass_data
            first_pass_data = None
        else:
            queue_overview = get_queue_overview_for_user() if pg_mode else None
            recent_docs = list_user_documents_with_status() if pg_mode else documents

        if pg_mode and queue_overview is not None:
            cur_active = int(queue_overview.get("active_total", 0))
            prev_active = st.session_state.get("dash_live_prev_active")
            st.session_state["dash_live_prev_active"] = cur_active
            if (
                prev_active is not None
                and prev_active > 0
                and cur_active == 0
                and has_streamlit_runtime()
            ):
                invalidate_documents_cache()
                st.rerun()

        if pg_mode and queue_overview and (
            queue_overview.get("has_active") or int(queue_overview.get("failed", 0)) > 0
        ):
            with st.container(border=True):
                q_hdr, q_btn1, q_btn2 = st.columns([3.4, 1.0, 1.2], vertical_alignment="center")
                with q_hdr:
                    active_cnt = int(queue_overview.get("active_total", 0))
                    failed_cnt = int(queue_overview.get("failed", 0))
                    running_cnt = int(queue_overview.get("running", 0))
                    queued_cnt = int(queue_overview.get("queued", 0)) + int(
                        queue_overview.get("retry_scheduled", 0)
                    )
                    st.html(
                        f"""
                        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                            <span style="font-weight:700;font-size:0.95rem;color:#111827;">Background Processing Queue</span>
                            <span class="status-pill status-pill-accent">{active_cnt} Active</span>
                            <span class="status-pill status-pill-muted">{running_cnt} Running · {queued_cnt} Queued</span>
                            {f'<span class="status-pill" style="background:rgba(239,68,68,0.12);color:#DC2626;">{failed_cnt} Failed</span>' if failed_cnt > 0 else ''}
                        </div>
                        """
                    )
                with q_btn1:
                    if st.button(
                        "Refresh",
                        type="secondary",
                        icon=":material/refresh:",
                        width="stretch",
                        key="dash_jobs_refresh",
                    ):
                        st.rerun()
                with q_btn2:
                    if st.button(
                        "Job Dashboard",
                        type="secondary",
                        icon=":material/work_history:",
                        width="stretch",
                        key="dash_open_jobs",
                    ):
                        st.session_state.current_page = "Background Jobs"
                        st.rerun()

                if queue_overview.get("has_active"):
                    render_worker_status_banner(
                        queued_count=queued_cnt,
                        running_count=running_cnt,
                        refresh_seconds=4,
                    )

                for job in list(queue_overview.get("active_jobs") or [])[:3]:
                    jid = job["job_id"]
                    j_name = job.get("document_name") or "Document"
                    j_type_lbl = format_job_type_label(job.get("job_type"))
                    j_prog = format_job_progress_summary(job)
                    j_pill = render_job_status_pill_html(job)
                    jc1, jc2, jc3 = st.columns([3.8, 1.1, 1.0], vertical_alignment="center")
                    with jc1:
                        st.html(
                            f'<div style="font-size:0.84rem;color:#111827;font-weight:600;">'
                            f'{html.escape(j_name)} <span style="color:#64748B;font-weight:500;">({html.escape(j_type_lbl)})</span>'
                            f'</div>'
                            f'<div style="font-size:0.75rem;color:#64748B;">{html.escape(j_prog)}</div>'
                        )
                        st.progress(max(0.0, min(1.0, float(job.get("progress_pct") or 0.0))))
                    with jc2:
                        st.html(j_pill)
                    with jc3:
                        if st.button(
                            "Cancel",
                            type="secondary",
                            icon=":material/cancel:",
                            disabled=bool(job.get("is_cancelling")),
                            width="stretch",
                            key=f"dash_cancel_job_{jid}",
                        ):
                            try:
                                cancel_job(jid)
                                st.toast("Cancellation requested.", icon=":material/cancel:")
                                st.rerun()
                            except (InvalidJobStateError, OwnershipViolationError):
                                invalidate_documents_cache()
                                st.toast("Job already completed or removed.", icon=":material/info:")
                                st.rerun()
                            except Exception as exc:
                                st.error(log_and_format_error("job cancellation", exc))

            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

        # Recent Documents Quick Access
        hdr_col, btn_col = st.columns([4, 1], vertical_alignment="center")
        with hdr_col:
            st.markdown(
                '<div style="font-size:1.05rem;font-weight:700;color:#111827;margin:0.25rem 0 0.65rem 0;">Recent Documents</div>',
                unsafe_allow_html=True,
            )
        with btn_col:
            if recent_docs:
                if st.button(
                    "View All",
                    type="tertiary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    key="dash_view_all_docs",
                ):
                    st.session_state.current_page = "My Documents"
                    st.rerun()

        if not recent_docs:
            render_empty_state(
                "book-open",
                "No documents in your workspace yet",
                "Upload your first PDF above to extract text & equations, build a FAISS semantic index, and start chatting with your document.",
            )
            return

        for doc in recent_docs[:4]:
            doc_id = doc["document_id"]
            ocr_job = doc.get("ocr_job") if pg_mode else None
            sum_job = doc.get("summary_job") if pg_mode else None
            effective_status, failed_ocr_pages = resolve_document_display_status(
                doc,
                ocr_job=ocr_job,
                pg_mode=pg_mode,
                check_ocr_failures=True,
            )
            doc_status = str(doc.get("status", "completed")).lower()
            is_ready = effective_status == "completed"
            is_partial = (not pg_mode) and (effective_status == "partial_extraction")
            can_open = (is_ready or is_partial) and (doc_id in ready_docs_by_id)
            try:
                file_size = format_file_size(doc.get("pdf_path", ""), document_id=doc_id)
            except OwnershipViolationError:
                invalidate_documents_cache()
                continue
            date_str = format_date_short(doc.get("created_at"))
            file_svg = lucide_icon("file-text", size=18, color="#6366F1")

            if is_ready:
                status_badge = (
                    '<span class="status-pill status-pill-success">'
                    '<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
                    "Ready</span>"
                )
                sub_detail = f"{doc.get('total_pages', 0)} pages · {doc.get('total_chunks', 0)} chunks · {file_size} · Uploaded {date_str}"
                if sum_job and sum_job.get("is_active"):
                    sub_detail = f"{sub_detail} · Summary: {sum_job.get('stage', sum_job.get('status'))}"
            elif is_partial:
                status_badge = '<span class="status-pill status-pill-warn">Partial extraction</span>'
                failed_cnt = max(int(doc.get("failed_pages") or 0), len(failed_ocr_pages))
                total_p = int(doc.get("total_pages") or 0)
                succ_p = int(doc.get("successful_pages", max(0, total_p - failed_cnt)))
                missing_note = f"{failed_cnt} page(s) failed" if failed_cnt > 0 else "some pages unavailable"
                sub_detail = f"{succ_p}/{total_p} pages extracted ({missing_note}) · {doc.get('total_chunks', 0)} chunks · {file_size} · Uploaded {date_str}"
            elif effective_status == "failed":
                status_badge = '<span class="status-pill" style="background:rgba(239,68,68,0.12);color:#DC2626;">Failed</span>'
                err_hint = (ocr_job or {}).get("error_summary") or "Processing failed"
                sub_detail = f"{doc.get('total_pages', 0)} pages · {err_hint} · Uploaded {date_str}"
            elif effective_status == "processing":
                status_badge = '<span class="status-pill status-pill-accent">Processing</span>'
                stage_info = format_job_progress_summary(ocr_job) if ocr_job else "Background indexing in progress"
                sub_detail = f"{doc.get('total_pages', 0)} pages · {stage_info} · Uploaded {date_str}"
            else:
                status_badge = '<span class="status-pill status-pill-accent">Queued</span>'
                stage_info = format_job_progress_summary(ocr_job) if ocr_job else "Queued for background processing"
                sub_detail = f"{doc.get('total_pages', 0)} pages · {stage_info} · Uploaded {date_str}"

            active_doc_job = (
                ocr_job
                if (ocr_job and ocr_job.get("is_active"))
                else (sum_job if (sum_job and sum_job.get("is_active")) else None)
            )

            with st.container(border=True):
                c1, c2, c3 = st.columns([4.5, 1.5, 1.3], vertical_alignment="center")
                with c1:
                    st.html(
                        f"""
                        <div style="display:flex;align-items:center;gap:12px;">
                            <div style="width:38px;height:38px;border-radius:10px;background:rgba(99,102,241,0.09);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                                {file_svg}
                            </div>
                            <div style="min-width:0;">
                                <div style="font-weight:600;font-size:0.94rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                    {html.escape(doc['original_filename'])}
                                </div>
                                <div style="font-size:0.79rem;color:#64748B;">
                                    {html.escape(sub_detail)}
                                </div>
                            </div>
                        </div>
                        """
                    )
                with c2:
                    st.html(status_badge)
                with c3:
                    if st.button(
                        "Open Workspace",
                        type="secondary",
                        icon=":material/open_in_new:",
                        disabled=not can_open,
                        width="stretch",
                        key=f"dash_open_{doc_id}",
                    ):
                        open_document_workspace(ready_docs_by_id[doc_id])
                        st.rerun()

                if active_doc_job is not None:
                    st.progress(max(0.0, min(1.0, float(active_doc_job.get("progress_pct") or 0.0))))
                elif doc_status == "failed" and ocr_job and ocr_job.get("status") in ("failed", "cancelled"):
                    if st.button(
                        "Retry Processing",
                        type="secondary",
                        icon=":material/replay:",
                        key=f"dash_doc_retry_{ocr_job['job_id']}",
                    ):
                        try:
                            retry_job(ocr_job["job_id"])
                            st.toast("Re-queued background OCR & indexing job.", icon=":material/schedule:")
                            st.rerun()
                        except (DuplicateActiveJobError, InvalidJobStateError) as exc:
                            st.warning(str(exc))
                        except OwnershipViolationError:
                            invalidate_documents_cache()
                            st.toast("Document or job no longer exists.", icon=":material/info:")
                            st.rerun()
                        except Exception as exc:
                            st.error(log_and_format_error("job retry", exc))

    run_live_section(
        _render_dash_live,
        active=bool(pg_mode and first_overview and first_overview.get("has_active")),
        interval_seconds=4,
    )
