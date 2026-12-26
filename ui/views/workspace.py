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

from ui.components.common import render_empty_state
from ui.services import (
    ask_document_question,
    check_document_index_exists,
    format_file_size,
    get_extracted_page_text,
    get_page_chunk_excerpts,
    render_pdf_page,
)
from ui.state import (
    SUGGESTED_QUESTIONS,
    WELCOME_MESSAGE,
    append_message,
    create_conversation,
    get_active_conversation,
    get_conversations_sorted,
    open_document_workspace,
    set_viewer_page,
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

    index_ok = check_document_index_exists(doc.get("storage_dir", ""))
    file_size = format_file_size(doc.get("pdf_path", ""))
    file_svg = lucide_icon("file-text", size=17, color="#6366F1")

    status_pill = (
        '<span class="status-pill status-pill-success">'
        '<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
        "Indexed & Ready</span>"
        if index_ok
        else '<span class="status-pill status-pill-warn">Index Missing</span>'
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

    # Toolbar: Page navigation + Zoom controls + View mode
    t1, t2, t3, t4, t5, t6 = st.columns([0.9, 1.3, 0.9, 0.75, 0.85, 0.75], vertical_alignment="center")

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
        if page_input_key not in st.session_state:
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

    mode_col1, mode_col2 = st.columns([2.2, 1.3], vertical_alignment="center")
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

    # Scrollable PDF Viewport
    with st.container(height=580, border=True):
        if st.session_state.get("viewer_mode", "pdf") == "pdf":
            png_bytes = render_pdf_page(doc.get("pdf_path", ""), current_page, zoom=zoom)
            if png_bytes:
                img_width: str | int = "stretch" if zoom == 1.0 else int(560 * zoom)
                st.image(png_bytes, width=img_width)
            else:
                st.warning("PDF file could not be loaded from disk.")
        else:
            extracted = get_extracted_page_text(doc.get("storage_dir", ""), current_page)
            if extracted:
                st.markdown(f"**Extracted Content — Page {current_page}**")
                st.text(extracted)
            else:
                st.info(f"No extracted text recorded for page {current_page}.")


def _process_user_question(
    question_text: str,
    doc: dict[str, Any],
    conv: dict[str, Any],
) -> None:
    """Append user question, invoke qa_engine, and store assistant reply."""
    conv_id = conv["id"]
    append_message(conv_id, "user", question_text)
    top_k = int(st.session_state.get("retrieval_top_k", 4))

    try:
        result = ask_document_question(
            question=question_text,
            storage_dir=doc["storage_dir"],
            top_k=top_k,
        )
        append_message(
            conv_id,
            role="assistant",
            content=result.get("answer", ""),
            sources=result.get("sources", []),
            provider=result.get("provider"),
        )
    except Exception as exc:
        append_message(
            conv_id,
            role="assistant",
            content=f"I encountered an error while generating an answer: {exc}",
            sources=[],
            provider=None,
        )


def _render_chat_assistant_column(doc: dict[str, Any]) -> None:
    """Right column: AI Chat conversation, suggested questions, citations & input."""
    doc_id = doc["document_id"]
    total_pages = max(1, int(doc.get("total_pages", 1)))

    conv = get_active_conversation()
    if not conv or conv.get("document_id") != doc_id:
        open_document_workspace(doc)
        conv = get_active_conversation()

    if conv is None:
        conv = create_conversation(doc)

    conv_id = conv["id"]
    messages = conv.get("messages", [])

    sparkle_svg = lucide_icon("sparkles", size=16, color="#6366F1")
    hdr_left, hdr_right = st.columns([3.2, 1.1], vertical_alignment="center")
    with hdr_left:
        st.html(
            f"""
            <div class="workspace-panel-header" style="margin-bottom:0;">
                <div style="display:flex;align-items:center;gap:9px;min-width:0;">
                    <div style="width:32px;height:32px;border-radius:9px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                        {sparkle_svg}
                    </div>
                    <div style="min-width:0;">
                        <div style="font-weight:600;font-size:0.92rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                            {html.escape(conv.get('title', 'AI Document Assistant'))}
                        </div>
                        <div style="font-size:0.75rem;color:#64748B;">
                            Grounded Q&A · Top-{st.session_state.get('retrieval_top_k', 4)} FAISS retrieval
                        </div>
                    </div>
                </div>
                <span class="status-pill status-pill-accent">AI Assistant</span>
            </div>
            """
        )
    with hdr_right:
        if st.button(
            "New Chat",
            type="secondary",
            icon=":material/add_comment:",
            width="stretch",
            key=f"ws_new_chat_{doc_id}",
        ):
            create_conversation(doc)
            st.rerun()

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Chat message stream
    chat_container = st.container(height=535, border=True)
    with chat_container:
        # AI Welcome Bubble
        bot_icon = lucide_icon("sparkles", size=14, color="#6366F1")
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

        # Suggested Questions (shown cleanly when conversation has no messages yet)
        if not messages:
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
                        st.rerun()

        # Conversation Messages
        for msg_idx, msg in enumerate(messages):
            role = msg.get("role", "assistant")
            content = msg.get("content", "")

            if role == "user":
                st.html(
                    f'<div class="chat-bubble-user">{html.escape(content)}</div>'
                )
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

                    sources = msg.get("sources") or []
                    if sources:
                        st.markdown(
                            '<div style="font-size:0.73rem;font-weight:600;color:#64748B;margin:0.4rem 0 0.3rem 0;">SOURCE REFERENCES (CLICK TO JUMP TO PAGE)</div>',
                            unsafe_allow_html=True,
                        )
                        src_cols = st.columns(min(4, len(sources)))
                        for s_idx, source in enumerate(sources):
                            page_num = int(source.get("page", 1))
                            score_pct = int(round(float(source.get("score", 0.0)) * 100))
                            with src_cols[s_idx % min(4, len(sources))]:
                                st.button(
                                    f"Page {page_num} · {score_pct}%",
                                    type="secondary",
                                    icon=":material/bookmark:",
                                    width="stretch",
                                    key=f"src_jump_{conv_id}_{msg_idx}_{s_idx}_{page_num}",
                                    help=f"Jump PDF viewer to page {page_num} (similarity {source.get('score')})",
                                    on_click=set_viewer_page,
                                    args=(doc_id, page_num, total_pages),
                                )

                        page_nums = [int(s["page"]) for s in sources if "page" in s]
                        excerpts = get_page_chunk_excerpts(doc.get("storage_dir", ""), page_nums)
                        if excerpts:
                            with st.expander("View referenced excerpts"):
                                for p_num, excerpt in excerpts.items():
                                    st.markdown(f"**Page {p_num}**")
                                    st.caption(excerpt)

                    _render_copy_button(content, f"{conv_id}_{msg_idx}")

        # Handle pending question (from suggestion chip or form submit)
        pending_q = st.session_state.pop("pending_question", None)
        if pending_q:
            st.html(f'<div class="chat-bubble-user">{html.escape(pending_q)}</div>')
            thinking_placeholder = st.empty()
            thinking_placeholder.html(
                """
                <div class="thinking-box">
                    <div class="thinking-dots"><span></span><span></span><span></span></div>
                    <span>Searching FAISS index and generating grounded answer...</span>
                </div>
                """
            )
            _process_user_question(pending_q, doc, conv)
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
            st.rerun()
        else:
            st.warning("Please enter a question before sending.")


def render_workspace(documents: list[dict[str, Any]]) -> None:
    """Render the two-column Document Workspace."""
    if not documents:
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
    selected_id = st.session_state.get("selected_document_id")
    if selected_id not in docs_by_id:
        selected_id = documents[0]["document_id"]
        st.session_state.selected_document_id = selected_id

    active_doc = docs_by_id[selected_id]

    # Top Workspace Switcher Bar
    bar_left, bar_mid, bar_right = st.columns([3.2, 1.8, 1.0], vertical_alignment="center")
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
        doc_convs = [
            c for c in get_conversations_sorted()
            if c.get("document_id") == selected_id
        ]
        if doc_convs:
            conv_ids = [c["id"] for c in doc_convs]
            active_cid = st.session_state.get("active_conversation_id")
            conv_idx = conv_ids.index(active_cid) if active_cid in conv_ids else 0
            picked_cid = st.selectbox(
                "Conversation Thread",
                options=conv_ids,
                index=conv_idx,
                format_func=lambda cid: next(
                    (c["title"] for c in doc_convs if c["id"] == cid), cid
                ),
                label_visibility="collapsed",
                key=f"workspace_conv_switcher_{selected_id}",
            )
            if picked_cid != active_cid:
                st.session_state.active_conversation_id = picked_cid
                st.rerun()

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

    # Two-Column Workspace: Left = PDF Viewer, Right = AI Chat Assistant
    left_col, right_col = st.columns([1.02, 1.13], gap="large")
    with left_col:
        _render_pdf_viewer_column(active_doc)
    with right_col:
        _render_chat_assistant_column(active_doc)
