"""
About Project View: Architecture pipeline and core technology stack.
"""

from __future__ import annotations

import html

import streamlit as st

from ui.components.common import render_page_header
from ui.theme import lucide_icon


def render_about_page() -> None:
    """Render the About Project architecture & stack view."""
    render_page_header(
        "About Project",
        "AI-Based PDF Question Answering System — Architecture & Technology Stack.",
        badge="RAG Pipeline",
    )

    # Architecture Flow Card
    layers_svg = lucide_icon("layers", size=18, color="#6366F1")
    steps = [
        ("1. PDF Ingestion", "Upload PDFs into isolated per-document workspace storage."),
        ("2. Page Rendering & OCR", "PyMuPDF converts pages at 250 DPI; Gemini OCR extracts text & LaTeX."),
        ("3. Chunking & Embeddings", "Page-aware word chunking + all-MiniLM-L6-v2 384-d vectors."),
        ("4. FAISS Vector Index", "L2-normalized IndexFlatIP stored per document for cosine search."),
        ("5. Grounded Answer", "Top-K semantic chunks + strict anti-hallucination prompt via LLM."),
    ]
    step_cards = "".join(
        f"""
        <div style="background:#F8FAFC;border:1px solid #E5E7EB;border-radius:11px;padding:0.85rem 0.9rem;">
            <div style="font-size:0.78rem;font-weight:700;color:#6366F1;margin-bottom:0.25rem;">{html.escape(title)}</div>
            <div style="font-size:0.8rem;color:#475569;line-height:1.45;">{html.escape(desc)}</div>
        </div>
        """
        for title, desc in steps
    )

    st.html(
        f"""
        <div class="saas-card" style="margin-bottom:1.25rem;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.9rem;">
                <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                    {layers_svg}
                </div>
                <div>
                    <div style="font-weight:600;font-size:1rem;color:#111827;">End-to-End Retrieval-Augmented Generation Architecture</div>
                    <div style="font-size:0.8rem;color:#64748B;">Every answer is grounded strictly in extracted PDF chunks with page-level provenance</div>
                </div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;">
                {step_cards}
            </div>
        </div>
        """
    )

    # Technology Stack Cards
    st.markdown(
        '<div style="font-size:1.05rem;font-weight:700;color:#111827;margin:0.35rem 0 0.75rem 0;">Core Technologies</div>',
        unsafe_allow_html=True,
    )

    technologies = [
        (
            "cpu",
            "Python",
            "Core Runtime",
            "Powers document ingestion, preprocessing, vector indexing, and modular orchestration across the application.",
        ),
        (
            "dashboard",
            "Streamlit",
            "Interactive SaaS UI",
            "Delivers a responsive two-column PDF workspace, live progress indicators, and stateful multi-turn chat.",
        ),
        (
            "file-text",
            "PyMuPDF",
            "PDF Rendering & Parsing",
            "Renders high-DPI PDF pages for interactive viewing, zoom controls, and OCR image generation.",
        ),
        (
            "layers",
            "Sentence Transformers",
            "Dense Embeddings",
            "Encodes page-aware document chunks and user queries into 384-dimensional semantic vectors via all-MiniLM-L6-v2.",
        ),
        (
            "database",
            "FAISS",
            "Vector Similarity Search",
            "Per-document IndexFlatIP index with L2 normalization for fast, accurate cosine similarity retrieval.",
        ),
        (
            "sparkles",
            "LLM Integration",
            "Gemini & OpenRouter",
            "Combines Gemini OCR & reasoning with automatic OpenRouter fallback for grounded, page-cited answers.",
        ),
    ]

    cols = st.columns(3, gap="medium")
    for idx, (icon_name, name, role, desc) in enumerate(technologies):
        icon_svg = lucide_icon(icon_name, size=18, color="#6366F1")
        with cols[idx % 3]:
            st.html(
                f"""
                <div class="saas-card" style="margin-bottom:0.85rem;min-height:155px;">
                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.65rem;">
                        <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                            {icon_svg}
                        </div>
                        <div>
                            <div style="font-weight:600;font-size:0.95rem;color:#111827;">{html.escape(name)}</div>
                            <div style="font-size:0.75rem;color:#6366F1;font-weight:600;">{html.escape(role)}</div>
                        </div>
                    </div>
                    <div style="font-size:0.83rem;color:#64748B;line-height:1.5;">
                        {html.escape(desc)}
                    </div>
                </div>
                """
            )
