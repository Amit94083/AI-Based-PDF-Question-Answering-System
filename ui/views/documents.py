"""
My Documents View: Upload new PDFs, search library, inspect metadata cards,
and open or delete documents.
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
    render_pdf_upload_widget,
    render_worker_status_banner,
    run_live_section,
)
from ui.services import (
    cancel_job,
    check_document_index_exists,
    format_date_short,
    format_file_size,
    invalidate_documents_cache,
    list_user_documents_with_status,
    log_and_format_error,
    remove_document,
    resolve_document_display_status,
    retry_job,
)
from ui.state import (
    clear_document_workspace_state,
    delete_conversations_for_document,
    open_document_workspace,
)
from ui.theme import lucide_icon
from ui.views.jobs import format_job_progress_summary, format_job_type_label


def render_documents_page(documents: list[dict[str, Any]]) -> None:
    """Render the My Documents management view."""
    queued_notice = st.session_state.pop("upload_queued_notice", None)
    if queued_notice:
        st.success(str(queued_notice))

    pg_mode = is_postgres_mode()
    first_library_docs = list_user_documents_with_status() if pg_mode else documents
    ready_docs_by_id = {d["document_id"]: d for d in documents}
    library_ids = {d["document_id"] for d in first_library_docs}
    pending_del_id = st.session_state.get("pending_delete_doc_id")
    if pending_del_id and pending_del_id not in library_ids:
        st.session_state.pending_delete_doc_id = None

    render_page_header(
        "My Documents",
        "Manage your uploaded PDFs, inspect indexing status, and launch AI workspaces.",
        badge=f"{len(first_library_docs)} document(s)",
    )

    with st.expander("Upload a new PDF document", expanded=(len(first_library_docs) == 0)):
        render_pdf_upload_widget("documents_page_uploader")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    if not first_library_docs:
        render_empty_state(
            "folder",
            "Your document library is empty",
            "Upload a PDF above to extract pages, generate Sentence Transformer embeddings, and store its FAISS vector index.",
        )
        return

    if pg_mode:
        sr_c1, sr_c2, sr_c3 = st.columns([3.4, 1.0, 1.1], vertical_alignment="center")
        with sr_c1:
            search_query = st.text_input(
                "Search documents",
                placeholder="Filter documents by filename...",
                label_visibility="collapsed",
                key="docs_filter_input",
            )
        with sr_c2:
            if st.button(
                "Refresh Status",
                type="secondary",
                icon=":material/refresh:",
                width="stretch",
                key="docs_refresh_status",
            ):
                st.rerun()
        with sr_c3:
            if st.button(
                "Job Queue",
                type="secondary",
                icon=":material/work_history:",
                width="stretch",
                key="docs_open_jobs",
            ):
                st.session_state.current_page = "Background Jobs"
                st.rerun()
    else:
        search_query = st.text_input(
            "Search documents",
            placeholder="Filter documents by filename...",
            label_visibility="collapsed",
            key="docs_filter_input",
        )

    def _active_counts(docs_list: list[dict[str, Any]]) -> tuple[int, int]:
        queued_cnt = 0
        running_cnt = 0
        for item in docs_list:
            for job_key in ("ocr_job", "summary_job"):
                job = item.get(job_key)
                if job and job.get("is_active"):
                    if job.get("status") == "running":
                        running_cnt += 1
                    else:
                        queued_cnt += 1
        return queued_cnt, running_cnt

    initial_q, initial_r = _active_counts(first_library_docs) if pg_mode else (0, 0)
    first_pass_docs: list[dict[str, Any]] | None = first_library_docs

    def _render_docs_live() -> None:
        nonlocal first_pass_docs
        if first_pass_docs is not None:
            library_docs = first_pass_docs
            first_pass_docs = None
        else:
            library_docs = list_user_documents_with_status() if pg_mode else documents

        if pg_mode:
            q_cnt, r_cnt = _active_counts(library_docs)
            cur_active = q_cnt + r_cnt
            prev_active = st.session_state.get("docs_live_prev_active")
            st.session_state["docs_live_prev_active"] = cur_active
            if (
                prev_active is not None
                and prev_active > 0
                and cur_active == 0
                and has_streamlit_runtime()
            ):
                invalidate_documents_cache()
                st.rerun()
            if cur_active > 0:
                render_worker_status_banner(
                    queued_count=q_cnt,
                    running_count=r_cnt,
                    refresh_seconds=4,
                )

        filtered = [
            doc
            for doc in library_docs
            if not search_query.strip()
            or search_query.strip().lower() in doc.get("original_filename", "").lower()
        ]

        if not filtered:
            render_empty_state(
                "search",
                "No matching documents",
                f"No PDFs match \"{search_query.strip()}\". Try clearing the filter.",
            )
            return

        file_svg = lucide_icon("file-text", size=20, color="#6366F1")

        cols = st.columns(2, gap="medium")
        rendered_idx = 0
        for doc in filtered:
            doc_id = doc["document_id"]
            doc_status = str(doc.get("status", "completed")).lower()
            ocr_job = doc.get("ocr_job") if pg_mode else None
            sum_job = doc.get("summary_job") if pg_mode else None
            effective_status, failed_ocr_pages = resolve_document_display_status(
                doc,
                ocr_job=ocr_job,
                pg_mode=pg_mode,
                check_ocr_failures=True,
            )

            try:
                file_size = format_file_size(doc.get("pdf_path", ""), document_id=doc_id)
                has_index = check_document_index_exists(
                    doc.get("storage_dir", ""),
                    document_id=doc_id,
                )
                index_ok = effective_status == "completed" and has_index
                is_partial = (not pg_mode) and (effective_status == "partial_extraction") and has_index
            except OwnershipViolationError:
                invalidate_documents_cache()
                continue

            upload_date = format_date_short(doc.get("created_at"))
            total_pages = doc.get("total_pages", 0)
            total_chunks = doc.get("total_chunks", 0)
            failed_pages_cnt = max(int(doc.get("failed_pages") or 0), len(failed_ocr_pages))

            if index_ok:
                status_pill = (
                    '<span class="status-pill status-pill-success">'
                    '<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
                    "Completed</span>"
                )
            elif is_partial or effective_status == "partial_extraction":
                status_pill = '<span class="status-pill status-pill-warn">Partial extraction</span>'
            elif effective_status == "pending":
                status_pill = '<span class="status-pill status-pill-accent">Queued</span>'
            elif effective_status == "processing":
                status_pill = '<span class="status-pill status-pill-accent">Processing</span>'
            elif effective_status == "failed":
                status_pill = '<span class="status-pill" style="background:rgba(239,68,68,0.12);color:#DC2626;">Failed</span>'
            else:
                status_pill = '<span class="status-pill status-pill-warn">Index Incomplete</span>'

            col_slot = cols[rendered_idx % 2]
            rendered_idx += 1
            with col_slot:
                with st.container(border=True):
                    st.html(
                        f"""
                        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:0.85rem;">
                            <div style="display:flex;align-items:center;gap:11px;min-width:0;">
                                <div style="width:40px;height:40px;border-radius:11px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                                    {file_svg}
                                </div>
                                <div style="min-width:0;">
                                    <div style="font-weight:600;font-size:0.96rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                        {html.escape(doc['original_filename'])}
                                    </div>
                                    <div style="font-size:0.78rem;color:#64748B;">
                                        Uploaded {html.escape(upload_date)}
                                    </div>
                                </div>
                            </div>
                            {status_pill}
                        </div>
                        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:0.65rem 0.75rem;background:#F8FAFC;border:1px solid #E5E7EB;border-radius:10px;margin-bottom:0.85rem;">
                            <div>
                                <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;font-weight:600;">Pages</div>
                                <div style="font-size:0.9rem;font-weight:600;color:#111827;">{total_pages}</div>
                            </div>
                            <div>
                                <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;font-weight:600;">File Size</div>
                                <div style="font-size:0.9rem;font-weight:600;color:#111827;">{html.escape(file_size)}</div>
                            </div>
                            <div>
                                <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;font-weight:600;">Vectors</div>
                                <div style="font-size:0.9rem;font-weight:600;color:#111827;">{total_chunks}</div>
                            </div>
                        </div>
                        """
                    )

                    pending_del = st.session_state.get("pending_delete_doc_id") == doc_id
                    active_card_job = (
                        ocr_job
                        if (ocr_job and ocr_job.get("is_active"))
                        else (sum_job if (sum_job and sum_job.get("is_active")) else None)
                    )

                    if pg_mode:
                        if active_card_job is not None:
                            st.caption(
                                f"{format_job_type_label(active_card_job.get('job_type'))}: "
                                f"{format_job_progress_summary(active_card_job)}"
                            )
                            st.progress(
                                max(0.0, min(1.0, float(active_card_job.get("progress_pct") or 0.0)))
                            )
                        elif doc_status == "failed" and ocr_job and ocr_job.get("error_summary"):
                            st.error(str(ocr_job["error_summary"]))
                        elif (
                            doc_status == "completed"
                            and sum_job
                            and sum_job.get("status") in ("failed", "cancelled")
                            and sum_job.get("error_summary")
                        ):
                            st.warning(f"Summary job: {sum_job['error_summary']}")
                    elif effective_status == "partial_extraction":
                        if failed_pages_cnt > 0:
                            st.warning(
                                f"Partial extraction: {failed_pages_cnt} page(s) failed OCR and may be missing."
                            )
                        else:
                            st.warning("Partial extraction: some pages may be missing from extracted text.")

                    if not pending_del:
                        btn_open, btn_del = st.columns([2.2, 1.0])
                        with btn_open:
                            if st.button(
                                "Open Workspace",
                                type="primary",
                                icon=":material/open_in_new:",
                                disabled=not ((index_ok or is_partial) and doc_id in ready_docs_by_id),
                                width="stretch",
                                key=f"doc_card_open_{doc_id}",
                            ):
                                open_document_workspace(ready_docs_by_id[doc_id])
                                st.rerun()
                        with btn_del:
                            if st.button(
                                "Delete",
                                type="secondary",
                                icon=":material/delete:",
                                width="stretch",
                                key=f"doc_card_del_{doc_id}",
                            ):
                                st.session_state.pending_delete_doc_id = doc_id
                                st.rerun()

                        if pg_mode:
                            if active_card_job is not None:
                                if st.button(
                                    "Cancel Background Job",
                                    type="secondary",
                                    icon=":material/cancel:",
                                    disabled=bool(active_card_job.get("is_cancelling")),
                                    width="stretch",
                                    key=f"doc_card_cancel_job_{active_card_job['job_id']}",
                                ):
                                    try:
                                        cancel_job(active_card_job["job_id"])
                                        st.toast("Cancellation requested.", icon=":material/cancel:")
                                        st.rerun()
                                    except (InvalidJobStateError, OwnershipViolationError):
                                        invalidate_documents_cache()
                                        st.toast("Job already completed or removed.", icon=":material/info:")
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(log_and_format_error("job cancellation", exc))
                            elif (
                                doc_status != "completed"
                                and ocr_job
                                and ocr_job.get("status") in ("failed", "cancelled")
                            ):
                                if st.button(
                                    "Retry Processing",
                                    type="secondary",
                                    icon=":material/replay:",
                                    width="stretch",
                                    key=f"doc_card_retry_ocr_{ocr_job['job_id']}",
                                ):
                                    try:
                                        retry_job(ocr_job["job_id"])
                                        st.toast("Re-queued OCR & indexing job.", icon=":material/schedule:")
                                        st.rerun()
                                    except (DuplicateActiveJobError, InvalidJobStateError) as exc:
                                        st.warning(str(exc))
                                    except OwnershipViolationError:
                                        invalidate_documents_cache()
                                        st.toast("Document or job no longer exists.", icon=":material/info:")
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(log_and_format_error("job retry", exc))
                            elif (
                                doc_status == "completed"
                                and sum_job
                                and sum_job.get("status") in ("failed", "cancelled")
                            ):
                                if st.button(
                                    "Retry Summary Job",
                                    type="secondary",
                                    icon=":material/replay:",
                                    width="stretch",
                                    key=f"doc_card_retry_sum_{sum_job['job_id']}",
                                ):
                                    try:
                                        retry_job(sum_job["job_id"])
                                        st.toast("Re-queued summarization job.", icon=":material/schedule:")
                                        st.rerun()
                                    except (DuplicateActiveJobError, InvalidJobStateError) as exc:
                                        st.warning(str(exc))
                                    except OwnershipViolationError:
                                        invalidate_documents_cache()
                                        st.toast("Document or job no longer exists.", icon=":material/info:")
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(log_and_format_error("summary job retry", exc))
                    else:
                        if active_card_job is not None:
                            st.warning(
                                "This document has an active background job. Deleting it will cancel the job and remove all files."
                            )
                        else:
                            st.caption("Confirm permanent deletion of this PDF and its FAISS index?")
                        c_confirm, c_cancel = st.columns(2)
                        with c_confirm:
                            if st.button(
                                "Confirm Delete",
                                type="primary",
                                icon=":material/delete_forever:",
                                width="stretch",
                                key=f"doc_card_confirm_del_{doc_id}",
                            ):
                                try:
                                    removed_physically = remove_document(doc_id)
                                    delete_conversations_for_document(doc_id)
                                    clear_document_workspace_state(doc_id)
                                    if st.session_state.get("selected_document_id") == doc_id:
                                        st.session_state.selected_document_id = None
                                    st.session_state.pending_delete_doc_id = None
                                    if removed_physically:
                                        st.toast(
                                            f"Deleted {doc['original_filename']}.",
                                            icon=":material/delete:",
                                        )
                                    else:
                                        st.toast(
                                            f"Removed {doc['original_filename']} from your library; physical cleanup was queued for recovery.",
                                            icon=":material/warning:",
                                        )
                                    st.rerun()
                                except OwnershipViolationError:
                                    delete_conversations_for_document(doc_id)
                                    clear_document_workspace_state(doc_id)
                                    invalidate_documents_cache()
                                    st.session_state.pending_delete_doc_id = None
                                    st.toast(
                                        "Document was already removed from your library.",
                                        icon=":material/info:",
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(log_and_format_error("document deletion", exc))
                        with c_cancel:
                            if st.button(
                                "Cancel",
                                type="secondary",
                                width="stretch",
                                key=f"doc_card_cancel_del_{doc_id}",
                            ):
                                st.session_state.pending_delete_doc_id = None
                                st.rerun()

    run_live_section(
        _render_docs_live,
        active=bool(pg_mode and (initial_q + initial_r) > 0),
        interval_seconds=4,
    )
