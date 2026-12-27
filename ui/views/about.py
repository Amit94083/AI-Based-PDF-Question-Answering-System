"""
About Project View: 9-stage RAG Q&A architecture, complementary Map-Reduce
Full-Document Summarization capability, and 8 core technologies.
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
        badge="RAG + Map-Reduce",
    )

    # 9-Step RAG Pipeline Card
    layers_svg = lucide_icon("layers", size=18, color="#6366F1")
    steps = [
        ("1. PDF Upload", "Accepts PDF uploads with unique IDs and isolated document storage."),
        ("2. PDF Rendering & OCR", "PyMuPDF converts pages at 250 DPI; Gemini Vision extracts printed, handwritten, and math content."),
        ("3. Text Extraction & Preprocessing", "Normalizes spacing, preserves page boundaries, and retains LaTeX math notation."),
        ("4. Chunking", "Splits extracted pages into overlapping 180-word chunks while preserving page metadata."),
        ("5. Sentence Transformer Embeddings", "Encodes chunks into 384-dimensional semantic vectors with all-MiniLM-L6-v2."),
        ("6. FAISS Vector Database", "Normalizes vectors (L2) and builds a per-document IndexFlatIP cosine index."),
        ("7. Semantic Retrieval", "Encodes user queries and retrieves the top-K highest-scoring PDF chunks."),
        ("8. LLM Answer Generation", "Generates answers strictly from retrieved context via Gemini API with OpenRouter fallback."),
        ("9. Grounded Source Citations", "Returns clickable page citations and similarity scores linked back to the PDF viewer."),
    ]
    step_cards = "".join(
        f"""
        <div style="background:#F8FAFC;border:1px solid #E5E7EB;border-radius:11px;padding:0.85rem 0.95rem;">
            <div style="font-size:0.79rem;font-weight:700;color:#6366F1;margin-bottom:0.28rem;">{html.escape(title)}</div>
            <div style="font-size:0.8rem;color:#475569;line-height:1.45;">{html.escape(desc)}</div>
        </div>
        """
        for title, desc in steps
    )

    st.html(
        f"""
        <div class="saas-card" style="margin-bottom:1rem;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.9rem;">
                <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                    {layers_svg}
                </div>
                <div>
                    <div style="font-weight:600;font-size:1rem;color:#111827;">End-to-End Retrieval-Augmented Generation (RAG) Pipeline</div>
                    <div style="font-size:0.8rem;color:#64748B;">9 modular stages for targeted, page-cited PDF question answering</div>
                </div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;">
                {step_cards}
            </div>
        </div>
        """
    )

    # Complementary Capability: Full-Document Map-Reduce Summarization
    book_svg = lucide_icon("book-open", size=18, color="#8B5CF6")
    mr_stages = [
        ("Coverage Validation", "Reuses stored extracted_text.txt without re-running OCR and flags any failed or empty PDF pages."),
        ("Word-Bounded Batching (Map)", "Groups all extracted pages into context-safe batches with original page numbers and per-batch disk checkpoints."),
        ("Hierarchical Synthesis (Reduce)", "Condenses oversized summaries and merges batches across levels into a 9-section summary with page references and caching."),
    ]
    mr_cards = "".join(
        f"""
        <div style="background:#F8FAFC;border:1px solid #E5E7EB;border-radius:11px;padding:0.85rem 0.95rem;">
            <div style="font-size:0.79rem;font-weight:700;color:#7C3AED;margin-bottom:0.28rem;">{html.escape(title)}</div>
            <div style="font-size:0.8rem;color:#475569;line-height:1.45;">{html.escape(desc)}</div>
        </div>
        """
        for title, desc in mr_stages
    )

    st.html(
        f"""
        <div class="saas-card" style="margin-bottom:1.25rem;">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:0.9rem;">
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:36px;height:36px;border-radius:10px;background:rgba(139,92,246,0.1);display:flex;align-items:center;justify-content:center;">
                        {book_svg}
                    </div>
                    <div>
                        <div style="font-weight:600;font-size:1rem;color:#111827;">Complementary Capability: Hierarchical Map-Reduce Summarization</div>
                        <div style="font-size:0.8rem;color:#64748B;">Dedicated full-document pipeline for 100–500+ page PDFs alongside RAG Q&A</div>
                    </div>
                </div>
                <span class="status-pill status-pill-accent">Separate From Top-K RAG</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;">
                {mr_cards}
            </div>
        </div>
        """
    )

    # 8 Core Technologies
    st.markdown(
        '<div style="font-size:1.05rem;font-weight:700;color:#111827;margin:0.35rem 0 0.75rem 0;">Core Technologies</div>',
        unsafe_allow_html=True,
    )

    technologies = [
        (
            "cpu",
            "Python",
            "Core Runtime",
            "Orchestrates PDF ingestion, preprocessing, vector indexing, and modular backend services.",
        ),
        (
            "dashboard",
            "Streamlit",
            "SaaS Web Interface",
            "Powers the responsive split-pane workspace, stateful chat sessions, and interactive controls.",
        ),
        (
            "file-text",
            "PyMuPDF",
            "PDF Rendering & Parsing",
            "Renders crisp high-DPI PDF page images for both interactive viewing and Vision OCR.",
        ),
        (
            "eye",
            "Gemini Vision",
            "Multimodal Page OCR",
            "Extracts printed text, handwritten notes, and LaTeX mathematical expressions page by page.",
        ),
        (
            "layers",
            "Sentence Transformers",
            "Dense Embeddings",
            "Maps document chunks and queries into 384-d semantic vectors via all-MiniLM-L6-v2.",
        ),
        (
            "database",
            "FAISS",
            "Vector Similarity Search",
            "Per-document IndexFlatIP index with L2 normalization for fast cosine similarity search.",
        ),
        (
            "sparkles",
            "Gemini API",
            "Primary LLM Engine",
            "Synthesizes concise, grounded answers directly from retrieved PDF chunks and page context.",
        ),
        (
            "zap",
            "OpenRouter",
            "Fallback LLM Provider",
            "Provides automatic resilience if the primary Gemini provider is unavailable or rate-limited.",
        ),
    ]

    cols = st.columns(4, gap="medium")
    for idx, (icon_name, name, role, desc) in enumerate(technologies):
        icon_svg = lucide_icon(icon_name, size=18, color="#6366F1")
        with cols[idx % 4]:
            st.html(
                f"""
                <div class="saas-card" style="margin-bottom:0.85rem;min-height:165px;">
                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.65rem;">
                        <div style="width:35px;height:35px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                            {icon_svg}
                        </div>
                        <div>
                            <div style="font-weight:600;font-size:0.93rem;color:#111827;">{html.escape(name)}</div>
                            <div style="font-size:0.73rem;color:#6366F1;font-weight:600;">{html.escape(role)}</div>
                        </div>
                    </div>
                    <div style="font-size:0.81rem;color:#64748B;line-height:1.48;">
                        {html.escape(desc)}
                    </div>
                </div>
                """
            )
