"""
Document Workspace View:
Left Column  - Interactive PyMuPDF PDF Viewer (navigation, zoom, status, text view)
Right Column - Grounded AI Chat Assistant (welcome, suggestions, source refs, copy)
"""

from __future__ import annotations

import html
import uuid
from typing import Any

import streamlit as st

from db.config import is_postgres_mode
from db.repositories import InvalidJobStateError, OwnershipViolationError
from ui.components.common import render_empty_state
from ui.services import (
    ask_document_question,
    cancel_job,
    check_document_index_exists,
    enqueue_summary_job,
    extract_cited_pages,
    format_file_size,
    format_friendly_error,
    get_active_job_for_document,
    get_cached_document_summary,
    get_extracted_page_text,
    get_failed_ocr_pages,
    get_latest_job_for_document,
    get_page_chunk_excerpts,
    inspect_document_coverage,
    invalidate_documents_cache,
    log_and_format_error,
    normalize_source_references,
    render_pdf_page,
    resolve_document_display_status,
    retry_job,
    run_full_document_summary,
    safe_page_number,
)
from ui.state import (
    SUGGESTED_QUESTIONS,
    WELCOME_MESSAGE,
    _normalize_pg_uuid,
    append_message,
    create_conversation,
    get_active_conversation,
    get_conversations_sorted,
    navigate_to_citation_page,
    open_conversation,
    open_document_workspace,
    reconcile_workspace_state,
    remove_error_message,
    set_viewer_page,
    sync_conversation_from_db,
)
from ui.theme import lucide_icon

ZOOM_LEVELS = [0.75, 1.0, 1.25, 1.5, 2.0]

SUGGESTION_PROMPTS = {
    "Summarize this document.": "Summarize this document clearly, highlighting its main purpose and key sections.",
    "What are the key points?": "What are the key points and main takeaways from this document?",
    "Explain the important concepts.": "Explain the important concepts, terminology, and methods covered in this document.",
    "Find specific information.": "Find and list the most important specific facts, definitions, formulas, and figures in this document.",
    "Generate questions from this document.": "Generate 5 insightful study or review questions based on this document along with brief answers.",
}


def _render_copy_button(text: str, unique_key: str) -> None:
    """Render a sleek inline Copy Answer button with clipboard fallback."""
    uid = f"cp_{unique_key}_{uuid.uuid4().hex[:6]}"
    copy_svg = lucide_icon("copy", size=13, color="#64748B")
    check_svg = lucide_icon("check-circle", size=13, color="#10B981")

    st.html(
        f"""
        <div style="display:flex;justify-content:flex-end;margin-top:0.25rem;">
            <textarea id="src_{uid}" style="position:fixed;left:-9999px;top:-9999px;opacity:0;" readonly>{html.escape(text)}</textarea>
            <button id="btn_{uid}" type="button" style="
                display:inline-flex;align-items:center;gap:6px;
                background:#FFFFFF;border:1px solid #E5E7EB;border-radius:8px;
                padding:4px 10px;font-size:0.74rem;font-weight:500;color:#64748B;
                cursor:pointer;transition:all 0.15s ease;font-family:inherit;
            ">
                {copy_svg}
                <span>Copy answer</span>
            </button>
        </div>
        <script>
        (function() {{
            const btn = document.getElementById("btn_{uid}");
            const src = document.getElementById("src_{uid}");
            if (!btn || !src) return;
            const origHTML = btn.innerHTML;
            btn.addEventListener("click", async function() {{
                let ok = false;
                try {{
                    if (navigator.clipboard && window.isSecureContext) {{
                        await navigator.clipboard.writeText(src.value);
                        ok = true;
                    }}
                }} catch (e) {{}}
                if (!ok) {{
                    src.select();
                    src.setSelectionRange(0, src.value.length);
                    try {{ ok = document.execCommand("copy"); }} catch (e) {{}}
                }}
                if (ok) {{
                    btn.style.borderColor = "#10B981";
                    btn.style.color = "#059669";
                    btn.style.background = "rgba(16, 185, 129, 0.08)";
                    btn.innerHTML = `{check_svg}<span>Copied</span>`;
                    setTimeout(function() {{
                        btn.style.borderColor = "#E5E7EB";
                        btn.style.color = "#64748B";
                        btn.style.background = "#FFFFFF";
                        btn.innerHTML = origHTML;
                    }}, 1800);
                }}
            }});
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _render_pdf_viewer_column(doc: dict[str, Any]) -> None:
    """Left column: PDF header, navigation/zoom toolbar, and rendered page viewport."""
    doc_id = doc["document_id"]
    total_pages = max(1, int(doc.get("total_pages", 1)))
    current_page = int(st.session_state.viewer_page.get(doc_id, 1))
    current_page = max(1, min(current_page, total_pages))
    st.session_state.viewer_page[doc_id] = current_page

    zoom = float(st.session_state.get("viewer_zoom", 1.0))
    if zoom not in ZOOM_LEVELS:
        zoom = 1.0
        st.session_state.viewer_zoom = zoom

    index_ok = check_document_index_exists(doc.get("storage_dir", ""), document_id=doc_id)
    file_size = format_file_size(doc.get("pdf_path", ""), document_id=doc_id)
    file_svg = lucide_icon("file-text", size=17, color="#6366F1")
    effective_status, failed_ocr_pages = resolve_document_display_status(
        doc,
        pg_mode=is_postgres_mode(),
        check_ocr_failures=True,
    )
    is_partial_doc = effective_status == "partial_extraction"

    if not index_ok:
        status_pill = '<span class="status-pill status-pill-warn">Index Missing</span>'
    elif is_partial_doc:
        status_pill = '<span class="status-pill status-pill-warn">Partial extraction</span>'
    else:
        status_pill = (
            '<span class="status-pill status-pill-success">'
            '<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
            "Indexed & Ready</span>"
        )

    st.html(
        f"""
        <div class="workspace-panel-header">
            <div style="display:flex;align-items:center;gap:10px;min-width:0;">
                <div style="width:34px;height:34px;border-radius:9px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                    {file_svg}
                </div>
                <div style="min-width:0;">
                    <div style="font-weight:600;font-size:0.92rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                        {html.escape(doc['original_filename'])}
                    </div>
                    <div style="font-size:0.76rem;color:#64748B;">
                        {total_pages} pages · {doc.get('total_chunks', 0)} chunks · {file_size}
                    </div>
                </div>
            </div>
            <div>{status_pill}</div>
        </div>
        """
    )

    if is_partial_doc:
        if failed_ocr_pages:
            missing_list = ", ".join(str(p) for p in sorted(failed_ocr_pages))
            st.warning(
                f"Partial extraction: PDF page(s) {missing_list} failed OCR and may be missing from answers."
            )
        else:
            st.warning(
                "Partial extraction: some pages failed extraction and may be missing from answers."
            )

    # Responsive Toolbar: Navigation group + Zoom group
    with st.container(key="ws_pdf_toolbar"):
        nav_group, zoom_group = st.columns([1.45, 1.0], gap="small", vertical_alignment="center")
        with nav_group:
            t1, t2, t3 = st.columns([0.9, 1.2, 0.9], vertical_alignment="center")
            with t1:
                st.button(
                    "Prev",
                    icon=":material/chevron_left:",
                    disabled=(current_page <= 1),
                    width="stretch",
                    key=f"pdf_prev_{doc_id}",
                    on_click=set_viewer_page,
                    args=(doc_id, current_page - 1, total_pages),
                )

            with t2:
                page_input_key = f"pdf_page_num_{doc_id}"
                if st.session_state.get(page_input_key) != current_page:
                    st.session_state[page_input_key] = current_page

                def _on_page_input_change() -> None:
                    val = int(st.session_state.get(page_input_key, current_page))
                    set_viewer_page(doc_id, val, total_pages)

                st.number_input(
                    "Page",
                    min_value=1,
                    max_value=total_pages,
                    step=1,
                    label_visibility="collapsed",
                    key=page_input_key,
                    on_change=_on_page_input_change,
                    help=f"Page {current_page} of {total_pages}",
                )

            with t3:
                st.button(
                    "Next",
                    icon=":material/chevron_right:",
                    icon_position="right",
                    disabled=(current_page >= total_pages),
                    width="stretch",
                    key=f"pdf_next_{doc_id}",
                    on_click=set_viewer_page,
                    args=(doc_id, current_page + 1, total_pages),
                )

        zoom_idx = ZOOM_LEVELS.index(zoom)

        with zoom_group:
            t4, t5, t6 = st.columns([0.85, 0.9, 0.85], vertical_alignment="center")
            with t4:
                if st.button(
                    "",
                    icon=":material/zoom_out:",
                    disabled=(zoom_idx <= 0),
                    width="stretch",
                    key=f"pdf_zout_{doc_id}",
                    help="Zoom out",
                ):
                    st.session_state.viewer_zoom = ZOOM_LEVELS[zoom_idx - 1]
                    st.rerun()

            with t5:
                st.html(
                    f'<div style="text-align:center;font-size:0.79rem;font-weight:600;color:#475569;">'
                    f"{int(zoom * 100)}%</div>"
                )

            with t6:
                if st.button(
                    "",
                    icon=":material/zoom_in:",
                    disabled=(zoom_idx >= len(ZOOM_LEVELS) - 1),
                    width="stretch",
                    key=f"pdf_zin_{doc_id}",
                    help="Zoom in",
                ):
                    st.session_state.viewer_zoom = ZOOM_LEVELS[zoom_idx + 1]
                    st.rerun()

    mode_col1, mode_col2 = st.columns([2.0, 1.4], vertical_alignment="center")
    with mode_col1:
        st.caption(f"Viewing Page {current_page} of {total_pages}")
    with mode_col2:
        view_mode = st.segmented_control(
            "Viewer Mode",
            options=["PDF", "OCR Text"],
            default="PDF" if st.session_state.get("viewer_mode", "pdf") == "pdf" else "OCR Text",
            label_visibility="collapsed",
            key=f"pdf_view_mode_{doc_id}",
            width="stretch",
        )
        if view_mode:
            st.session_state.viewer_mode = "pdf" if view_mode == "PDF" else "text"

    # Scrollable PDF Viewport (adaptive height via .st-key-ws_pdf_viewport)
    with st.container(key="ws_pdf_viewport", height=560, border=True):
        if st.session_state.get("viewer_mode", "pdf") == "pdf":
            png_bytes = render_pdf_page(
                doc.get("pdf_path", ""),
                current_page,
                zoom=zoom,
                document_id=doc_id,
            )
            if png_bytes:
                img_width: str | int = "stretch" if zoom == 1.0 else int(560 * zoom)
                st.image(png_bytes, width=img_width)
            else:
                st.warning("PDF file could not be loaded from disk.")
        else:
            storage_dir = doc.get("storage_dir", "")
            failed_map = get_failed_ocr_pages(storage_dir, document_id=doc_id)
            extracted = get_extracted_page_text(storage_dir, current_page, document_id=doc_id)
            if current_page in failed_map:
                st.warning(
                    f"Page {current_page} failed OCR extraction and is unavailable in OCR Text view."
                )
            elif extracted:
                st.markdown(f"**Extracted Content — Page {current_page}**")
                st.text(extracted)
            else:
                st.info(f"No extracted text recorded for page {current_page}.")


def _process_user_question(
    question_text: str,
    doc: dict[str, Any],
    conv: dict[str, Any],
    append_user: bool = True,
    request_id: str | None = None,
) -> None:
    """Optionally append user question, invoke qa_engine, and store assistant reply or error."""
    conv_id = conv["id"]
    if append_user:
        append_message(conv_id, "user", question_text, request_id=request_id)
    top_k = int(st.session_state.get("retrieval_top_k", 4))

    try:
        qa_kwargs: dict[str, Any] = {
            "question": question_text,
            "storage_dir": doc["storage_dir"],
            "top_k": top_k,
        }
        if is_postgres_mode():
            qa_kwargs["document_id"] = doc.get("document_id")
        result = ask_document_question(**qa_kwargs)
        provider_used = result.get("provider")
        if provider_used:
            live_map = st.session_state.setdefault("provider_live_status", {})
            live_map[provider_used.lower()] = "Verified"

        append_message(
            conv_id,
            role="assistant",
            content=result.get("answer", ""),
            sources=result.get("sources", []),
            provider=provider_used,
            is_error=False,
            request_id=request_id,
        )
    except Exception as exc:
        friendly_msg = log_and_format_error("question answering", exc)
        append_message(
            conv_id,
            role="assistant",
            content=friendly_msg,
            sources=[],
            provider=None,
            is_error=True,
            request_id=request_id,
        )


def _render_full_summary_panel(doc: dict[str, Any]) -> None:
    """Render the dedicated Map-Reduce Full-Document Summary view inside the Right Panel."""
    doc_id = doc["document_id"]
    storage_dir = doc.get("storage_dir", "")
    pdf_path = doc.get("pdf_path")
    total_pages = max(1, int(doc.get("total_pages", 1)))

    try:
        coverage = inspect_document_coverage(
            storage_dir,
            pdf_path=pdf_path,
            document_id=doc_id,
        )
    except Exception as exc:
        st.error(log_and_format_error("document coverage check", exc))
        return

    actual_total = coverage["actual_total_pages"]
    covered_count = len(coverage["covered_page_numbers"])
    failed_ocr = coverage["failed_pages"]
    empty_pages = coverage["empty_pages"]

    cached = get_cached_document_summary(storage_dir, document_id=doc_id)
    cache_status = cached.get("status") if cached else None
    is_partial = bool(cached and cache_status == "partial")
    is_reduce_failed = bool(cached and cache_status == "reduce_failed")
    is_mapping_done = bool(cached and cache_status in ("mapping_done", "mapping_completed"))
    is_completed = bool(cached and cache_status == "completed" and cached.get("final_summary"))

    pg_mode = is_postgres_mode()
    active_sum_job = get_active_job_for_document(doc_id, "summarize") if pg_mode else None
    latest_sum_job = (
        active_sum_job
        if active_sum_job is not None
        else (get_latest_job_for_document(doc_id, "summarize") if pg_mode else None)
    )

    # Coverage Banner
    cov_pill_cls = "status-pill-success" if coverage["coverage_complete"] else "status-pill-warn"
    cov_pill_txt = (
        f"{covered_count}/{actual_total} pages ready"
        if coverage["coverage_complete"]
        else f"{covered_count}/{actual_total} pages available"
    )

    st.html(
        f"""
        <div class="saas-card" style="padding:0.85rem 1rem;margin-bottom:0.65rem;">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <div>
                    <div style="font-weight:600;font-size:0.9rem;color:#111827;">
                        Map-Reduce Full-Document Summarization
                    </div>
                    <div style="font-size:0.76rem;color:#64748B;">
                        Source: {html.escape(coverage['source_mode'])} · {coverage['total_words']:,} extracted words · No OCR re-run
                    </div>
                </div>
                <span class="status-pill {cov_pill_cls}">{html.escape(cov_pill_txt)}</span>
            </div>
        </div>
        """
    )

    if failed_ocr or empty_pages:
        parts = []
        if failed_ocr:
            failed_nums = ", ".join(str(item["page"]) for item in failed_ocr)
            parts.append(f"OCR failed on {len(failed_ocr)} page(s): Page(s) {failed_nums}")
        if empty_pages:
            empty_nums = ", ".join(str(p) for p in empty_pages)
            parts.append(f"Empty extracted text on Page(s) {empty_pages if not empty_pages else empty_nums}")
        st.warning(
            "Incomplete page text detected: "
            + "; ".join(parts)
            + ". These missing pages are excluded rather than fabricated."
        )

    # Run or enqueue Map-Reduce Pipeline when triggered
    should_run_summary = bool(st.session_state.get("trigger_full_summary", False))
    st.session_state.trigger_full_summary = False
    force_refresh_requested = bool(st.session_state.get("force_refresh_summary", False))
    st.session_state.force_refresh_summary = False

    if pg_mode and should_run_summary:
            try:
                enqueued = enqueue_summary_job(
                    doc_id,
                    force_refresh=force_refresh_requested,
                    return_existing_active=True,
                )
                st.toast(
                    "Summarization queued for background worker."
                    if enqueued.get("status") == "queued"
                    else "A summarization job is already active for this document.",
                    icon=":material/schedule:",
                )
                st.rerun()
            except OwnershipViolationError:
                invalidate_documents_cache()
                st.toast("This document is no longer available.", icon=":material/info:")
                st.rerun()
            except InvalidJobStateError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(log_and_format_error("background summarization", exc))

    # Active PostgreSQL worker job status / progress / cancel controls
    if pg_mode and active_sum_job is not None:
        job_id_str = active_sum_job["job_id"]
        job_status = active_sum_job["status"]
        job_stage = active_sum_job.get("stage", job_status)
        is_cancelling = bool(active_sum_job.get("is_cancelling"))
        done_u = int(active_sum_job.get("completed_units", 0))
        tot_u = int(active_sum_job.get("total_units", 0))
        pct = float(active_sum_job.get("progress_pct", 0.0))

        if is_cancelling:
            st.warning("Cancellation requested — waiting for the background worker to stop safely...")
        elif job_status == "running":
            unit_txt = f" ({done_u}/{tot_u} batches)" if tot_u > 0 else ""
            st.info(f"Background summarization is running (stage: {job_stage}){unit_txt}.")
        elif job_status == "retry_scheduled":
            st.warning(
                f"Background summarization paused for automatic retry "
                f"(attempt {active_sum_job.get('attempt_count', 1)}/{active_sum_job.get('max_attempts', 3)})."
            )
        else:
            st.info("Background summarization job is queued and waiting for an available worker.")

        st.progress(max(0.0, min(1.0, pct)))
        jc1, jc2 = st.columns(2)
        with jc1:
            if st.button(
                "Cancel Summary Job",
                type="secondary",
                icon=":material/cancel:",
                disabled=is_cancelling,
                width="stretch",
                key=f"sum_cancel_{doc_id}_{job_id_str}",
            ):
                try:
                    cancel_job(job_id_str)
                    st.toast("Cancellation requested for summarization job.", icon=":material/cancel:")
                    st.rerun()
                except (InvalidJobStateError, OwnershipViolationError):
                    st.toast("Summary job has already finished or been removed.", icon=":material/info:")
                    st.rerun()
                except Exception as exc:
                    st.error(log_and_format_error("summary job cancellation", exc))
        with jc2:
            if st.button(
                "Refresh Status",
                type="secondary",
                icon=":material/refresh:",
                width="stretch",
                key=f"sum_refresh_{doc_id}_{job_id_str}",
            ):
                st.rerun()
    else:
        if pg_mode and latest_sum_job is not None and latest_sum_job.get("status") in ("failed", "cancelled"):
            err_text = latest_sum_job.get("error_summary") or f"Last summarization job {latest_sum_job['status']}."
            if latest_sum_job["status"] == "cancelled":
                st.info(f"Previous summarization job was cancelled. {err_text}")
            else:
                st.warning(f"Previous background summarization attempt failed: {err_text}")

        # Action bar (disabled/superseded cleanly while an active PostgreSQL job runs)
        act_c1, act_c2 = st.columns([2.2, 1.4], vertical_alignment="center")
        with act_c1:
            if is_reduce_failed or is_mapping_done:
                tot_b = cached.get("total_batches", 0)
                btn_label = (
                    f"Retry Final Reduction ({tot_b}/{tot_b} batches saved)"
                    if is_reduce_failed
                    else f"Run Final Reduction ({tot_b}/{tot_b} batches saved)"
                )
                if st.button(
                    btn_label,
                    type="primary",
                    icon=":material/replay:",
                    width="stretch",
                    key=f"retry_reduce_sum_{doc_id}",
                    help="All Map batches are saved. Run only the hierarchical reduction stage.",
                ):
                    st.session_state.trigger_full_summary = True
                    st.session_state.force_refresh_summary = False
                    if pg_mode:
                        st.rerun()
            elif is_partial:
                done_b = cached.get("completed_batches", 0)
                tot_b = cached.get("total_batches", 0)
                if st.button(
                    f"Resume Summarization ({done_b}/{tot_b} batches)",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                    key=f"resume_sum_{doc_id}",
                ):
                    st.session_state.trigger_full_summary = True
                    st.session_state.force_refresh_summary = False
                    if pg_mode:
                        st.rerun()
            elif not is_completed:
                if pg_mode and latest_sum_job is not None and latest_sum_job.get("status") in ("failed", "cancelled"):
                    if st.button(
                        "Retry Background Summary",
                        type="primary",
                        icon=":material/replay:",
                        width="stretch",
                        key=f"sum_retry_{doc_id}_{latest_sum_job['job_id']}",
                    ):
                        try:
                            retry_job(latest_sum_job["job_id"])
                            st.toast("Re-queued background summarization job.", icon=":material/schedule:")
                            st.rerun()
                        except InvalidJobStateError as exc:
                            st.warning(str(exc))
                        except OwnershipViolationError:
                            invalidate_documents_cache()
                            st.toast("This document or job is no longer available.", icon=":material/info:")
                            st.rerun()
                        except Exception as exc:
                            st.error(log_and_format_error("summary job retry", exc))
                elif st.button(
                    "Summarize Entire Document",
                    type="primary",
                    icon=":material/summarize:",
                    width="stretch",
                    key=f"start_sum_{doc_id}",
                ):
                    st.session_state.trigger_full_summary = True
                    st.session_state.force_refresh_summary = False
                    if pg_mode:
                        st.rerun()
            else:
                st.caption(
                    f"Cached summary ready ({cached.get('summarized_pages_count', covered_count)}/{actual_total} pages across {cached.get('total_batches', 0)} batches)."
                )

        with act_c2:
            if is_completed or is_partial or is_reduce_failed or is_mapping_done:
                if st.button(
                    "Regenerate",
                    type="secondary",
                    icon=":material/refresh:",
                    width="stretch",
                    key=f"regen_sum_{doc_id}",
                    help="Re-run Map-Reduce summarization from scratch",
                ):
                    st.session_state.trigger_full_summary = True
                    st.session_state.force_refresh_summary = True
                    if pg_mode:
                        st.rerun()

    # Local synchronous execution path (unchanged in local mode)
    if (not pg_mode) and (should_run_summary or bool(st.session_state.get("trigger_full_summary", False))):
        st.session_state.trigger_full_summary = False
        force_refresh = force_refresh_requested or bool(st.session_state.get("force_refresh_summary", False))
        st.session_state.force_refresh_summary = False
        progress_bar = st.progress(0.0)
        status_slot = st.empty()
        metrics_slot = st.empty()

        def on_sum_progress(info: dict[str, Any]) -> None:
            stage = info.get("stage", "map")
            tot_b = max(1, int(info.get("total_batches", 1)))
            done_b = int(info.get("completed_batches", 0))
            pages_done = int(info.get("pages_processed", 0))
            pages_tot = int(info.get("total_pages", actual_total))

            if stage == "map":
                ratio = min(0.78, (done_b / tot_b) * 0.78)
                stage_prefix = "Mapping"
            elif stage == "mapping_completed":
                ratio = 0.80
                stage_prefix = "Mapping Completed"
            elif stage == "reduce_intermediate":
                ratio = 0.88
                stage_prefix = "Reduction In Progress"
            else:
                ratio = 0.95
                stage_prefix = "Reduction In Progress"

            progress_bar.progress(ratio)
            status_slot.info(info.get("message", f"{stage_prefix}..."))
            metrics_slot.caption(
                f"Stage: {stage_prefix} · Pages processed: {pages_done}/{pages_tot} · Batches summarized: {done_b}/{tot_b}"
            )

        try:
            with st.spinner("Running hierarchical Map-Reduce summarization..."):
                result = run_full_document_summary(
                    storage_dir=storage_dir,
                    pdf_path=pdf_path,
                    force_refresh=force_refresh,
                    progress_callback=on_sum_progress,
                    document_id=doc_id,
                )
            res_status = result.get("status")
            tot_b = max(1, int(result.get("total_batches", 1)))
            done_b = int(result.get("completed_batches", 0))
            pages_done = int(result.get("summarized_pages_count", 0))
            pages_tot = int(result.get("actual_total_pages", actual_total))

            provider_used = result.get("final_provider")
            if provider_used:
                live_map = st.session_state.setdefault("provider_live_status", {})
                live_map[provider_used.lower()] = "Verified"

            cached = result
            if res_status == "completed" and result.get("final_summary"):
                progress_bar.progress(1.0)
                status_slot.empty()
                metrics_slot.empty()
                st.toast("Final summary completed and saved.", icon=":material/check_circle:")
            elif res_status == "reduce_failed":
                progress_bar.progress(0.85)
                friendly_reduce = log_and_format_error(
                    "summary reduction",
                    result.get("reduce_error"),
                )
                status_slot.error(
                    f"{friendly_reduce} Completed batch summaries are preserved so you can retry reduction."
                )
                metrics_slot.caption(
                    f"Pages mapped: {pages_done}/{pages_tot} · Batches saved: {done_b}/{tot_b} · Reduction failed"
                )
            elif res_status == "partial":
                partial_ratio = min(0.85, max(0.0, (done_b / tot_b) * 0.85))
                progress_bar.progress(partial_ratio)
                failed_cnt = len(result.get("failed_batches") or [])
                status_slot.warning(
                    f"Partial completion: {done_b}/{tot_b} batches completed ({failed_cnt} failed). "
                    "Progress has been saved so you can resume."
                )
                metrics_slot.caption(
                    f"Pages processed: {pages_done}/{pages_tot} · Batches summarized: {done_b}/{tot_b}"
                )
            else:
                partial_ratio = min(0.85, max(0.0, (done_b / tot_b) * 0.85))
                progress_bar.progress(partial_ratio)
                status_slot.warning(f"Summarization finished with status: {res_status or 'unknown'}.")
                metrics_slot.caption(
                    f"Pages processed: {pages_done}/{pages_tot} · Batches summarized: {done_b}/{tot_b}"
                )
        except Exception as exc:
            progress_bar.empty()
            status_slot.empty()
            metrics_slot.empty()
            st.error(log_and_format_error("document summarization", exc))
            cached = get_cached_document_summary(storage_dir, document_id=doc_id)

    # Display summary results (completed or partial)
    with st.container(key="ws_summary_stream", height=510, border=True):
        if not cached:
            st.html(
                """
                <div class="empty-state" style="padding:2rem 1.2rem;">
                    <div class="empty-state-icon" style="margin-bottom:0.65rem;">
                        <span style="font-weight:700;font-size:1rem;">AI</span>
                    </div>
                    <h3>Full-Document Map-Reduce Summary</h3>
                    <p>Click <strong>Summarize Entire Document</strong> above to process every extracted page in word-bounded batches and synthesize a structured 9-section summary with page references.</p>
                </div>
                """
            )
            return

        # Summary Metrics Strip
        sum_pages = cached.get("summarized_pages_count", 0)
        tot_pages_doc = cached.get("actual_total_pages", actual_total)
        done_batches = cached.get("completed_batches", 0)
        tot_batches = cached.get("total_batches", 0)
        status_raw = str(cached.get("status", "unknown"))
        if status_raw == "completed" and cached.get("final_summary"):
            status_label = "Final Summary Completed"
            status_pill_html = '<span class="status-pill status-pill-success">Final Summary Completed</span>'
        elif status_raw in ("mapping_done", "mapping_completed"):
            status_label = "Mapping Completed"
            status_pill_html = '<span class="status-pill status-pill-accent">Mapping Completed (Pending Reduction)</span>'
        elif status_raw == "partial":
            status_label = "Partial"
            status_pill_html = '<span class="status-pill status-pill-warn">Partial (Batch Failures)</span>'
        elif status_raw == "reduce_failed":
            status_label = "Reduction Failed"
            status_pill_html = (
                '<span class="status-pill" style="background:rgba(239,68,68,0.12);color:#DC2626;">'
                "Reduction Failed</span>"
            )
        else:
            status_label = status_raw.capitalize()
            status_pill_html = f'<span class="status-pill status-pill-muted">{html.escape(status_label)}</span>'

        cache_tag = "Cached" if cached.get("from_cache") else (cached.get("final_provider") or "Checkpoint Saved")

        st.html(
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.5rem;">'
            f'{status_pill_html}'
            f'<span style="font-size:0.75rem;color:#64748B;">{html.escape(cache_tag)}</span>'
            f'</div>'
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Pages Processed", f"{sum_pages} / {tot_pages_doc}")
        with m2:
            st.metric("Batches Summarized", f"{done_batches} / {tot_batches}")
        with m3:
            st.metric("Pipeline State", status_label)

        # Report reduction-stage failure explicitly while preserving batch summaries
        if status_raw == "reduce_failed":
            friendly_reduce = format_friendly_error(
                cached.get("reduce_error"),
                operation="summary reduction",
            )
            st.error(
                f"Reduction Stage Failed: {friendly_reduce} "
                f"All {done_batches}/{tot_batches} completed batch summaries remain safely cached below."
            )

        # Report any failed batches explicitly (without exposing raw provider payloads/paths)
        failed_batches = cached.get("failed_batches") or []
        if failed_batches:
            st.error("Failed Batches (resumable):")
            for fb in failed_batches:
                friendly_batch_err = format_friendly_error(
                    fb.get("error"),
                    operation="batch summarization",
                )
                st.caption(
                    f"Batch {fb['batch_index']} (Pages {fb['page_start']}–{fb['page_end']}): {friendly_batch_err}"
                )

        # Final Comprehensive Summary
        final_summary = cached.get("final_summary")
        if final_summary:
            st.markdown(final_summary)
            _render_copy_button(final_summary, f"full_sum_{doc_id}")

            # Clickable Page References (excluding failed OCR & empty pages)
            excluded_sum_pages = {int(item["page"]) for item in failed_ocr} | {int(p) for p in empty_pages}
            cited_pages = extract_cited_pages(
                final_summary,
                total_pages,
                failed_pages=excluded_sum_pages,
            )
            if cited_pages:
                st.markdown(
                    '<div style="font-size:0.73rem;font-weight:600;color:#64748B;margin:0.55rem 0 0.3rem 0;">PAGE REFERENCES (CLICK TO JUMP TO PAGE)</div>',
                    unsafe_allow_html=True,
                )
                shown_pages = cited_pages[:16]
                ref_cols = st.columns(4)
                for r_idx, p_num in enumerate(shown_pages):
                    with ref_cols[r_idx % 4]:
                        st.button(
                            f"Page {p_num}",
                            type="secondary",
                            icon=":material/bookmark:",
                            width="stretch",
                            key=f"sum_ref_jump_{doc_id}_{p_num}_{r_idx}",
                            on_click=navigate_to_citation_page,
                            args=(doc_id, p_num, total_pages),
                        )

        # Expandable Section / Batch-Wise Summaries
        batches = cached.get("batches") or []
        if batches:
            st.markdown(
                '<div style="font-size:0.76rem;font-weight:600;color:#64748B;margin:0.85rem 0 0.35rem 0;">SECTION & BATCH-WISE SUMMARIES</div>',
                unsafe_allow_html=True,
            )
            for batch in batches:
                b_idx = batch.get("batch_index")
                p_start = batch.get("page_start")
                p_end = batch.get("page_end")
                b_status = batch.get("status", "unknown")
                words = batch.get("word_count", 0)
                page_label = f"Page {p_start}" if p_start == p_end else f"Pages {p_start}–{p_end}"
                exp_title = f"Batch {b_idx} · {page_label} ({words:,} words) — {b_status.capitalize()}"

                with st.expander(exp_title, expanded=False):
                    if b_status == "completed" and batch.get("summary"):
                        safe_p_start = safe_page_number(p_start, total_pages)
                        if safe_p_start is not None:
                            st.button(
                                f"Open Page {safe_p_start} in PDF Viewer",
                                type="secondary",
                                icon=":material/open_in_new:",
                                key=f"batch_jump_{doc_id}_{b_idx}_{safe_p_start}",
                                on_click=navigate_to_citation_page,
                                args=(doc_id, safe_p_start, total_pages),
                            )
                        st.markdown(batch["summary"])
                    else:
                        friendly_batch_err = format_friendly_error(
                            batch.get("error"),
                            operation="batch summarization",
                        )
                        st.error(f"This batch could not be summarized: {friendly_batch_err}")


def _render_chat_assistant_column(doc: dict[str, Any]) -> None:
    """Right column: AI Chat (RAG) and Full-Document Map-Reduce Summary."""
    doc_id = doc["document_id"]
    total_pages = max(1, int(doc.get("total_pages", 1)))

    conv = get_active_conversation()
    if is_postgres_mode():
        doc_cmp = _normalize_pg_uuid(doc_id) or doc_id
        conv_doc_cmp = (_normalize_pg_uuid(conv.get("document_id")) or conv.get("document_id")) if conv else None
        doc_matches = bool(conv and conv_doc_cmp == doc_cmp)
    else:
        doc_matches = bool(conv and conv.get("document_id") == doc_id)

    if not doc_matches:
        open_document_workspace(doc)
        conv = get_active_conversation()

    if conv is None:
        conv = create_conversation(doc)
    elif is_postgres_mode():
        synced_conv = sync_conversation_from_db(conv["id"])
        if synced_conv is not None:
            conv = synced_conv

    conv_id = conv["id"]
    messages = list(conv.get("messages", []))

    sparkle_svg = lucide_icon("sparkles", size=16, color="#6366F1")
    with st.container(key="ws_ai_header"):
        hdr_left, hdr_sum, hdr_new = st.columns([2.5, 1.55, 0.95], vertical_alignment="center")
        with hdr_left:
            st.html(
                f"""
                <div class="workspace-panel-header" style="margin-bottom:0;">
                    <div style="display:flex;align-items:center;gap:9px;min-width:0;">
                        <div style="width:32px;height:32px;border-radius:9px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                            {sparkle_svg}
                        </div>
                        <div style="min-width:0;">
                            <div style="font-weight:600;font-size:0.9rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                {html.escape(conv.get('title', 'AI Document Assistant'))}
                            </div>
                            <div style="font-size:0.74rem;color:#64748B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                Context: {html.escape(doc['original_filename'])} · Top-{st.session_state.get('retrieval_top_k', 4)} FAISS chunks
                            </div>
                        </div>
                    </div>
                </div>
                """
            )
        with hdr_sum:
            pg_header_active = get_active_job_for_document(doc_id, "summarize") if is_postgres_mode() else None
            sum_hdr_label = (
                "Summary In Progress"
                if pg_header_active is not None
                else "Summarize Entire Document"
            )
            if st.button(
                sum_hdr_label,
                type="primary",
                icon=":material/summarize:",
                width="stretch",
                key=f"ws_summarize_entire_doc_{doc_id}",
                help=(
                    "View active background summarization progress"
                    if pg_header_active is not None
                    else "Run hierarchical Map-Reduce summarization across all extracted pages"
                ),
            ):
                st.session_state.workspace_right_tab = "summary"
                st.session_state[f"ws_mode_seg_{doc_id}"] = "Full Summary"
                if pg_header_active is None:
                    st.session_state.trigger_full_summary = True
                    st.session_state.force_refresh_summary = False
                st.rerun()
        with hdr_new:
            if st.button(
                "New Chat",
                type="secondary",
                icon=":material/add_comment:",
                width="stretch",
                key=f"ws_new_chat_{doc_id}",
            ):
                create_conversation(doc)
                st.session_state.workspace_right_tab = "chat"
                st.session_state[f"ws_mode_seg_{doc_id}"] = "AI Chat (RAG)"
                st.rerun()

    tab_key = f"ws_mode_seg_{doc_id}"
    default_tab_label = (
        "Full Summary"
        if st.session_state.get("workspace_right_tab") == "summary"
        else "AI Chat (RAG)"
    )
    if st.session_state.pop("_sync_right_mode_doc", None) == doc_id or tab_key not in st.session_state:
        st.session_state[tab_key] = default_tab_label

    chosen_tab = st.segmented_control(
        "Assistant Mode",
        options=["AI Chat (RAG)", "Full Summary"],
        label_visibility="collapsed",
        key=tab_key,
        width="stretch",
    )
    if chosen_tab == "Full Summary":
        st.session_state.workspace_right_tab = "summary"
        _render_full_summary_panel(doc)
        return

    st.session_state.workspace_right_tab = "chat"

    pending_q = st.session_state.get("pending_question")
    pending_retry = st.session_state.get("pending_retry_question")

    if messages:
        user_turn_total = sum(1 for m in messages if m.get("role") == "user")
        turn_label = (
            f"{user_turn_total} question{'s' if user_turn_total != 1 else ''}"
            if user_turn_total > 0
            else "Conversation"
        )
        hint_label = (
            "Chronological thread · Scroll up for earlier Q&A"
            if user_turn_total > 1
            else "Chronological thread"
        )
        st.html(
            f"""
            <div class="ws-chat-history-bar" data-qa-count="{user_turn_total}" data-msg-count="{len(messages)}">
                <span><strong>{html.escape(turn_label)}</strong> · {len(messages)} messages</span>
                <span style="color:#64748B;">{html.escape(hint_label)}</span>
            </div>
            """
        )

    # Chat message stream (adaptive height + autoscroll via .st-key-ws_chat_stream)
    chat_container = st.container(
        key="ws_chat_stream",
        height=555,
        border=True,
        autoscroll=True,
    )
    with chat_container:
        bot_icon = lucide_icon("sparkles", size=14, color="#6366F1")

        # Show Welcome Message + Suggested Questions only before the first message is sent
        if not messages and not pending_q and not pending_retry:
            st.html(
                f"""
                <div class="chat-role-label">{bot_icon}<span>PDF AI Assistant</span></div>
                <div class="chat-bubble-assistant" style="background:linear-gradient(135deg,#FFFFFF 0%,#F5F3FF 100%);">
                    <div style="font-size:0.93rem;line-height:1.55;color:#111827;">
                        {html.escape(WELCOME_MESSAGE)}
                    </div>
                </div>
                """
            )

            st.markdown(
                '<div style="font-size:0.78rem;font-weight:600;color:#64748B;margin:0.85rem 0 0.45rem 0;">SUGGESTED QUESTIONS</div>',
                unsafe_allow_html=True,
            )
            s_cols = st.columns(2)
            for idx, label in enumerate(SUGGESTED_QUESTIONS):
                with s_cols[idx % 2]:
                    if st.button(
                        label,
                        type="secondary",
                        icon=":material/auto_awesome:",
                        width="stretch",
                        key=f"suggest_{conv_id}_{idx}",
                    ):
                        st.session_state.pending_question = SUGGESTION_PROMPTS.get(label, label)
                        st.session_state.pending_question_id = uuid.uuid4().hex
                        st.rerun()

        # Compute failed OCR page set once per rerun instead of inside each assistant bubble
        failed_ocr_set = set(
            get_failed_ocr_pages(doc.get("storage_dir", ""), document_id=doc_id).keys()
        )

        # Conversation Messages (render every persisted message in strict chronological order)
        question_turn = 0
        for msg_idx, msg in enumerate(messages):
            role = msg.get("role", "assistant")
            content = msg.get("content", "")

            if role == "user":
                question_turn += 1
                if msg_idx > 0:
                    st.html('<div class="chat-turn-divider"></div>')
                st.html(
                    f'<div class="chat-role-label-user"><span>Question {question_turn}</span></div>'
                    f'<div class="chat-bubble-user">{html.escape(content)}</div>'
                )
            elif msg.get("is_error"):
                st.html(
                    f'<div class="chat-role-label" style="justify-content:space-between;">'
                    f'<span style="display:inline-flex;align-items:center;gap:6px;">{bot_icon}<span>PDF AI Assistant</span></span>'
                    f'<span class="status-pill" style="background:rgba(239,68,68,0.12);color:#DC2626;font-size:0.68rem;padding:2px 8px;">Error</span>'
                    f"</div>"
                )
                with st.container(border=True):
                    st.error(content)
                    # Offer a clean retry when preceded by a user prompt
                    if msg_idx > 0 and messages[msg_idx - 1].get("role") == "user":
                        prev_question = messages[msg_idx - 1].get("content", "")
                        if prev_question and st.button(
                            "Retry Question",
                            type="secondary",
                            icon=":material/refresh:",
                            key=f"retry_qa_{conv_id}_{msg_idx}",
                        ):
                            remove_error_message(
                                conv_id,
                                message_id=msg.get("id"),
                                msg_idx=msg_idx,
                            )
                            st.session_state.pending_retry_question = prev_question
                            st.session_state.pending_retry_id = uuid.uuid4().hex
                            st.rerun()
            else:
                provider = msg.get("provider")
                provider_badge = (
                    f'<span class="status-pill status-pill-muted" style="font-size:0.68rem;padding:2px 8px;">{html.escape(provider)}</span>'
                    if provider
                    else ""
                )
                st.html(
                    f'<div class="chat-role-label" style="justify-content:space-between;">'
                    f'<span style="display:inline-flex;align-items:center;gap:6px;">{bot_icon}<span>PDF AI Assistant</span></span>'
                    f"{provider_badge}</div>"
                )
                with st.container(border=True):
                    st.markdown(content)

                    sources = normalize_source_references(
                        msg.get("sources"),
                        total_pages,
                        current_document_id=doc_id,
                        conversation_document_id=conv.get("document_id"),
                        failed_pages=failed_ocr_set,
                    )
                    if sources:
                        retrieved_sources = [
                            s for s in sources if s.get("source_type", "retrieved") != "summary"
                        ]
                        summary_sources = [
                            s for s in sources if s.get("source_type") == "summary"
                        ]

                        if retrieved_sources:
                            st.markdown(
                                '<div style="font-size:0.73rem;font-weight:600;color:#64748B;margin:0.4rem 0 0.3rem 0;">SOURCE REFERENCES (CLICK TO JUMP TO PAGE)</div>',
                                unsafe_allow_html=True,
                            )
                            src_cols = st.columns(min(4, len(retrieved_sources)))
                            for s_idx, source in enumerate(retrieved_sources):
                                page_num = source["page"]
                                score_pct = source["score_pct"]
                                is_legacy = "document_id" not in source
                                label = (
                                    f"Page {page_num} · {score_pct}%"
                                    if score_pct is not None
                                    else f"Page {page_num}"
                                )
                                help_txt = (
                                    f"Jump PDF viewer to page {page_num} (relevance {score_pct}%)"
                                    if score_pct is not None
                                    else f"Jump PDF viewer to page {page_num}"
                                )
                                if is_legacy:
                                    help_txt += " · Legacy saved citation"
                                with src_cols[s_idx % min(4, len(retrieved_sources))]:
                                    st.button(
                                        label,
                                        type="secondary",
                                        icon=":material/bookmark:",
                                        width="stretch",
                                        key=f"src_jump_{conv_id}_{msg_idx}_{s_idx}_{page_num}",
                                        help=help_txt,
                                        on_click=navigate_to_citation_page,
                                        args=(doc_id, page_num, total_pages),
                                    )

                        if summary_sources:
                            st.markdown(
                                '<div style="font-size:0.73rem;font-weight:600;color:#64748B;margin:0.5rem 0 0.3rem 0;">SUMMARY & SECTION REFERENCES (CLICK TO JUMP TO PAGE)</div>',
                                unsafe_allow_html=True,
                            )
                            shown_sum = summary_sources[:24]
                            sum_cols = st.columns(min(4, len(shown_sum)))
                            for r_idx, source in enumerate(shown_sum):
                                page_num = source["page"]
                                with sum_cols[r_idx % min(4, len(shown_sum))]:
                                    st.button(
                                        f"Page {page_num}",
                                        type="secondary",
                                        icon=":material/menu_book:",
                                        width="stretch",
                                        key=f"sum_src_jump_{conv_id}_{msg_idx}_{r_idx}_{page_num}",
                                        help=f"Jump PDF viewer to page {page_num} (referenced in verified summary; no similarity score)",
                                        on_click=navigate_to_citation_page,
                                        args=(doc_id, page_num, total_pages),
                                    )

                        query_for_msg = None
                        for prev_idx in range(msg_idx - 1, -1, -1):
                            if messages[prev_idx].get("role") == "user":
                                query_for_msg = messages[prev_idx].get("content")
                                break

                        page_nums = [s["page"] for s in retrieved_sources]
                        excerpts = get_page_chunk_excerpts(
                            doc.get("storage_dir", ""),
                            page_nums,
                            query=query_for_msg,
                            sources=retrieved_sources,
                            document_id=doc_id,
                        )
                        if excerpts:
                            with st.expander("View referenced excerpts"):
                                for p_num, excerpt in excerpts.items():
                                    st.markdown(f"**Page {p_num}**")
                                    st.caption(excerpt)

                    _render_copy_button(content, f"{conv_id}_{msg_idx}")

        # Handle pending question (new question or retry)
        active_query = st.session_state.get("pending_question")
        active_request_id = st.session_state.get("pending_question_id")
        st.session_state.pending_question = None
        st.session_state.pending_question_id = None
        is_retry_run = False
        if not active_query:
            active_query = st.session_state.get("pending_retry_question")
            active_request_id = st.session_state.get("pending_retry_id")
            st.session_state.pending_retry_question = None
            st.session_state.pending_retry_id = None
            is_retry_run = bool(active_query)

        if active_query:
            if not is_retry_run:
                st.html(f'<div class="chat-bubble-user">{html.escape(active_query)}</div>')
            thinking_placeholder = st.empty()
            thinking_placeholder.html(
                """
                <div class="thinking-box">
                    <div class="thinking-dots"><span></span><span></span><span></span></div>
                    <span>Searching document index and generating grounded answer...</span>
                </div>
                """
            )
            with st.spinner("Generating answer..."):
                _process_user_question(
                    active_query,
                    doc,
                    conv,
                    append_user=not is_retry_run,
                    request_id=active_request_id,
                )
            thinking_placeholder.empty()
            st.rerun()

    # Bottom Chat Input + Send Button (scoped cleanly to the Right Column)
    with st.form(key=f"chat_input_form_{conv_id}", clear_on_submit=True, border=False):
        in_col, send_col = st.columns([4.2, 1.0], vertical_alignment="center")
        with in_col:
            user_query = st.text_input(
                "Ask a question",
                placeholder="Ask a question about this PDF...",
                label_visibility="collapsed",
                key=f"chat_text_input_{conv_id}",
            )
        with send_col:
            submitted = st.form_submit_button(
                "Send",
                type="primary",
                icon=":material/send:",
                width="stretch",
            )

    if submitted:
        if user_query and user_query.strip():
            st.session_state.pending_question = user_query.strip()
            st.session_state.pending_question_id = uuid.uuid4().hex
            st.rerun()
        else:
            st.warning("Please enter a question before sending.")


def render_workspace(documents: list[dict[str, Any]]) -> None:
    """Render the two-column Document Workspace."""
    if not documents:
        reconcile_workspace_state([])
        render_empty_state(
            "file-text",
            "No PDF selected",
            "Upload a PDF document from the Dashboard or My Documents to open the interactive viewer and AI chat workspace.",
        )
        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        _, btn_col, _ = st.columns([1.5, 1.2, 1.5])
        with btn_col:
            if st.button(
                "Go to Dashboard",
                type="primary",
                icon=":material/upload_file:",
                width="stretch",
            ):
                st.session_state.current_page = "Dashboard"
                st.rerun()
        return

    docs_by_id = {d["document_id"]: d for d in documents}
    active_doc = reconcile_workspace_state(documents)
    assert active_doc is not None
    selected_id = active_doc["document_id"]

    # Top Workspace Switcher Bar (wraps cleanly on smaller screens)
    with st.container(key="ws_top_bar"):
        bar_left, bar_mid, bar_layout, bar_right = st.columns(
            [2.6, 1.7, 1.35, 0.95],
            vertical_alignment="center",
        )
        with bar_left:
            doc_ids = [d["document_id"] for d in documents]
            current_idx = doc_ids.index(selected_id)
            picked_id = st.selectbox(
                "Active Document",
                options=doc_ids,
                index=current_idx,
                format_func=lambda did: f"{docs_by_id[did]['original_filename']} ({docs_by_id[did].get('total_pages', 0)} pages)",
                label_visibility="collapsed",
                key="workspace_doc_switcher",
            )
            if picked_id != selected_id:
                open_document_workspace(docs_by_id[picked_id])
                st.rerun()

        with bar_mid:
            selected_cmp = (
                (_normalize_pg_uuid(selected_id) or selected_id)
                if is_postgres_mode()
                else selected_id
            )
            doc_convs = [
                c for c in get_conversations_sorted()
                if (
                    (_normalize_pg_uuid(c.get("document_id")) == selected_cmp)
                    if is_postgres_mode()
                    else (c.get("document_id") == selected_cmp)
                )
            ]
            if doc_convs:
                conv_ids = [c["id"] for c in doc_convs]
                raw_titles = [c.get("title", c["id"]) for c in doc_convs]
                title_counts: dict[str, int] = {}
                for t in raw_titles:
                    title_counts[t] = title_counts.get(t, 0) + 1
                conv_titles = {
                    c["id"]: (
                        f"{c.get('title', c['id'])} · {c['id'][:4]}"
                        if title_counts.get(c.get("title", c["id"]), 0) > 1
                        else c.get("title", c["id"])
                    )
                    for c in doc_convs
                }
                active_cid = st.session_state.get("active_conversation_id")
                canonical_active_cid = (
                    (_normalize_pg_uuid(active_cid) or active_cid)
                    if is_postgres_mode() and active_cid
                    else active_cid
                )
                conv_idx = conv_ids.index(canonical_active_cid) if canonical_active_cid in conv_ids else 0
                conv_switch_key = f"workspace_conv_switcher_{selected_id}"
                if (
                    st.session_state.pop("_sync_conv_switcher", False)
                    or conv_switch_key not in st.session_state
                    or st.session_state[conv_switch_key] not in conv_ids
                ):
                    st.session_state[conv_switch_key] = conv_ids[conv_idx]

                def _on_conv_switch_change(
                    key_name: str = conv_switch_key,
                    curr_cid: str | None = canonical_active_cid,
                ) -> None:
                    picked = st.session_state.get(key_name)
                    if picked and picked != curr_cid:
                        open_conversation(picked)

                st.selectbox(
                    "Conversation Thread",
                    options=conv_ids,
                    format_func=lambda cid, titles=conv_titles: titles.get(cid, cid),
                    label_visibility="collapsed",
                    key=conv_switch_key,
                    on_change=_on_conv_switch_change,
                )

        with bar_layout:
            layout_mode = st.segmented_control(
                "Workspace Layout",
                options=["Split", "PDF", "Chat"],
                label_visibility="collapsed",
                key="workspace_layout_mode",
                width="stretch",
            )
            if not layout_mode:
                layout_mode = "Split"

        with bar_right:
            if st.button(
                "Dashboard",
                type="secondary",
                icon=":material/arrow_back:",
                width="stretch",
                key="ws_back_dashboard",
            ):
                st.session_state.current_page = "Dashboard"
                st.rerun()

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # Responsive Workspace Panels (Split stacks automatically <=1024px via .st-key-ws_split_pane)
    if layout_mode == "PDF":
        _render_pdf_viewer_column(active_doc)
    elif layout_mode == "Chat":
        _render_chat_assistant_column(active_doc)
    else:
        with st.container(key="ws_split_pane"):
            left_col, right_col = st.columns([1.0, 1.08], gap="large")
            with left_col:
                _render_pdf_viewer_column(active_doc)
            with right_col:
                _render_chat_assistant_column(active_doc)
