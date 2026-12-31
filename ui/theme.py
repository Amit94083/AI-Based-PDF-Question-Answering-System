"""
UI Theme, Design Tokens, Custom CSS, and Lucide-style SVG Icon Library.
"""

from __future__ import annotations

import base64
import html
import streamlit as st

PALETTE = {
    "bg_primary": "#F8FAFC",
    "bg_sidebar": "#111827",
    "accent_primary": "#6366F1",
    "accent_secondary": "#8B5CF6",
    "text_main": "#111827",
    "text_secondary": "#64748B",
    "card_bg": "#FFFFFF",
    "border": "#E5E7EB",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}

_SVG_PATHS: dict[str, str] = {
    "logo": (
        '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<path d="M9 13h6"/><path d="M9 17h4"/>'
    ),
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
    "dashboard": (
        '<rect width="7" height="9" x="3" y="3" rx="1"/>'
        '<rect width="7" height="5" x="14" y="3" rx="1"/>'
        '<rect width="7" height="9" x="14" y="12" rx="1"/>'
        '<rect width="7" height="5" x="3" y="16" rx="1"/>'
    ),
    "folder": (
        '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>'
    ),
    "file-text": (
        '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
        '<path d="M14 2v4a2 2 0 0 0 2 2h4"/>'
        '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>'
    ),
    "message-square": (
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    ),
    "history": (
        '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/>'
        '<path d="M12 7v5l4 2"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 16v-4"/><path d="M12 8h.01"/>'
    ),
    "upload-cloud": (
        '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>'
        '<path d="M12 12v9"/><path d="m16 16-4-4-4 4"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5V19A9 3 0 0 0 21 19V5"/>'
        '<path d="M3 12A9 3 0 0 0 21 12"/>'
    ),
    "sparkles": (
        '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>'
        '<path d="M5 3v4"/><path d="M19 17v4"/><path d="M3 5h4"/><path d="M17 19h4"/>'
    ),
    "help-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
        '<path d="M12 17h.01"/>'
    ),
    "layers": (
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    ),
    "cpu": (
        '<rect width="16" height="16" x="4" y="4" rx="2"/>'
        '<rect width="6" height="6" x="9" y="9" rx="1"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
    "check-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "user": (
        '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/>'
    ),
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "book-open": (
        '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
        '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>'
    ),
    "shield": (
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "arrow-right": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "trash": (
        '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/>'
        '<path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>'
    ),
    "sliders": (
        '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
        '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
        '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
        '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
        '<line x1="18" x2="22" y1="16" y2="16"/>'
    ),
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "eye": (
        '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
}


def lucide_icon(
    name: str,
    size: int = 18,
    color: str = "currentColor",
    stroke_width: float = 1.85,
) -> str:
    """Return a DOMPurify-safe Lucide-style SVG icon data URI image."""
    paths = _SVG_PATHS.get(name, _SVG_PATHS["file-text"])
    resolved_color = "#111827" if str(color).strip().lower() == "currentcolor" else str(color)
    svg_markup = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{html.escape(resolved_color)}" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round">'
        f"{paths}</svg>"
    )
    encoded_svg = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded_svg}" '
        f'width="{size}" height="{size}" alt="" '
        f'style="display:inline-block;vertical-align:middle;flex-shrink:0;" />'
    )


def inject_global_css() -> None:
    """Inject the complete SaaS design system CSS into the Streamlit app."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-primary: #F8FAFC;
    --bg-sidebar: #111827;
    --accent-primary: #6366F1;
    --accent-secondary: #8B5CF6;
    --text-main: #111827;
    --text-secondary: #64748B;
    --card-bg: #FFFFFF;
    --border-color: #E5E7EB;
    --success: #10B981;
    --warning: #F59E0B;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #111827;
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background-color: #F8FAFC;
}

/* Clean Streamlit chrome while keeping sidebar collapse/expand toggles accessible */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stDeployButton"] { display: none; }

[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.75rem !important;
    min-height: 2.75rem !important;
    pointer-events: none !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
    pointer-events: none !important;
}

[data-testid="stHeader"] button,
[data-testid="stHeader"] a,
[data-testid="stHeader"] [role="button"],
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] a,
[data-testid="stToolbar"] [role="button"],
[data-testid="stExpandSidebarButton"] {
    pointer-events: auto !important;
}

[data-testid="stExpandSidebarButton"] {
    background-color: #FFFFFF !important;
    color: #475569 !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08) !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}

[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stExpandSidebarButton"]:focus-visible {
    background-color: #EEF2FF !important;
    border-color: #6366F1 !important;
    color: #4F46E5 !important;
}

[data-testid="stMain"] {
    min-width: 0;
    flex: 1 1 auto;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding-top: 3.1rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Subtle custom scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

/* ================= SIDEBAR ================= */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #1F2937;
    overflow-x: hidden;
}

[data-testid="stSidebar"][data-collapsed="true"] {
    border-right: none !important;
    pointer-events: none !important;
    overflow: hidden !important;
}

[data-testid="stSidebar"][data-collapsed="true"] [data-testid="stSidebarResizeHandle"] {
    display: none !important;
    pointer-events: none !important;
}

[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapseButton"] button {
    color: #9CA3AF !important;
    border-radius: 8px !important;
}

[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapseButton"] button:focus-visible {
    color: #F9FAFB !important;
    background-color: rgba(255, 255, 255, 0.08) !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    display: flex;
    flex-direction: column;
    height: 100vh;
    height: 100dvh;
    padding: 0 0.85rem 0.65rem 0.85rem !important;
    overflow-y: auto;
    overflow-x: hidden;
    scrollbar-gutter: auto !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    height: 1.7rem !important;
    min-height: 0 !important;
    padding: 0.2rem 0 0 0 !important;
    margin-bottom: 0 !important;
    flex: 0 0 auto;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    padding: 0 !important;
    overflow: hidden !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"],
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 0.42rem !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_recent_section),
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > .st-key-sidebar_recent_section,
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_recent_section),
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > .st-key-sidebar_recent_section {
    flex: 1 1 0% !important;
    min-height: 76px !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}

[data-testid="stSidebar"] .st-key-sidebar_recent_section {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 0.25rem !important;
    padding-top: 0.4rem;
    border-top: 1px solid #1F2937;
    overflow: hidden !important;
}

[data-testid="stSidebar"] .st-key-sidebar_recent_section > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_recent_list),
[data-testid="stSidebar"] .st-key-sidebar_recent_section > .st-key-sidebar_recent_list {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}

[data-testid="stSidebar"] .st-key-sidebar_recent_list {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 3px !important;
    padding-right: 3px;
}

[data-testid="stSidebar"] .st-key-sidebar_recent_list::-webkit-scrollbar {
    width: 4px;
}

[data-testid="stSidebar"] .st-key-sidebar_recent_list::-webkit-scrollbar-thumb {
    background: rgba(148, 163, 184, 0.28);
    border-radius: 999px;
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_footer_section),
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > .st-key-sidebar_footer_section,
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_footer_section),
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > .st-key-sidebar_footer_section {
    margin-top: auto !important;
    flex: 0 0 auto !important;
}

[data-testid="stSidebar"] .st-key-sidebar_brand_section {
    flex: 0 0 auto;
    gap: 0.5rem !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section {
    flex: 0 0 auto;
    gap: 3px !important;
    padding-top: 0.1rem;
}

[data-testid="stSidebar"] .st-key-sidebar_footer_section {
    flex: 0 0 auto;
    gap: 0.42rem !important;
    padding-top: 0.45rem;
    border-top: 1px solid #1F2937;
}

[data-testid="stSidebar"] .st-key-sidebar_active_nav,
[data-testid="stSidebar"] .st-key-sidebar_active_conv {
    gap: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stElementContainer"] {
    margin: 0 !important;
    width: 100%;
    max-width: 100%;
    min-width: 0;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #D1D5DB;
}

/* Brand Section */
[data-testid="stSidebar"] .sb-brand-row {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 0.1rem 0.15rem;
    min-width: 0;
}

[data-testid="stSidebar"] .sb-brand-badge {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 3px 12px rgba(99, 102, 241, 0.36);
}

[data-testid="stSidebar"] .sb-brand-meta {
    min-width: 0;
    flex: 1;
}

[data-testid="stSidebar"] .sb-brand-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #F9FAFB;
    line-height: 1.2;
    letter-spacing: -0.015em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

[data-testid="stSidebar"] .sb-brand-subtitle {
    font-size: 0.7rem;
    color: #9CA3AF;
    font-weight: 500;
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Sidebar primary CTA (+ New Chat) */
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.87rem !important;
    min-height: 38px !important;
    height: 38px !important;
    padding: 0 0.9rem !important;
    width: 100% !important;
    justify-content: center !important;
    box-shadow: 0 2px 10px rgba(99, 102, 241, 0.3) !important;
    transition: transform 0.14s ease, box-shadow 0.14s ease, opacity 0.14s ease;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] > div,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] > div > span {
    justify-content: center !important;
    align-items: center !important;
    gap: 7px !important;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover,
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    opacity: 0.95;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.42) !important;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 2px #111827, 0 0 0 4px rgba(99, 102, 241, 0.75) !important;
}

/* Section Labels */
[data-testid="stSidebar"] .sidebar-section-label {
    display: block;
    font-size: 0.67rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    padding: 0.15rem 0.65rem 0.2rem 0.65rem;
    margin: 0;
    line-height: 1.25;
}

/* Sidebar Navigation & Recent Conversation Buttons */
[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent !important;
    color: #CBD5E1 !important;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    font-weight: 500 !important;
    font-size: 0.855rem !important;
    min-height: 34px !important;
    height: 34px !important;
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0 0.65rem !important;
    box-shadow: none !important;
    transition: background-color 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"] > div,
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"] > div {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    width: 100% !important;
    min-width: 0 !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"] > div > span,
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"] > div > span {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 10px !important;
    width: 100% !important;
    min-width: 0 !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"],
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"] {
    flex: 0 0 20px !important;
    width: 20px !important;
    min-width: 20px !important;
    height: 20px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.08rem !important;
    line-height: 1 !important;
    margin: 0 !important;
    color: #94A3B8 !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] {
    min-width: 0 !important;
    flex: 1 1 auto !important;
    text-align: left !important;
    overflow: hidden !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
    text-align: left !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    color: inherit !important;
    line-height: 1.35 !important;
    font-size: 0.855rem !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: rgba(255, 255, 255, 0.06) !important;
    color: #F9FAFB !important;
    border-color: rgba(255, 255, 255, 0.08) !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"],
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"] {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] .st-key-sidebar_nav_section [data-testid="stBaseButton-secondary"]:focus-visible,
[data-testid="stSidebar"] .st-key-sidebar_recent_list [data-testid="stBaseButton-secondary"]:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.55) !important;
    border-color: rgba(99, 102, 241, 0.65) !important;
}

/* Active Sidebar Navigation & Active Recent Conversation */
[data-testid="stSidebar"] .st-key-sidebar_active_nav [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .st-key-sidebar_active_conv [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .st-key-sidebar_active_nav button[kind="secondary"],
[data-testid="stSidebar"] .st-key-sidebar_active_conv button[kind="secondary"] {
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.24) 0%, rgba(139, 92, 246, 0.14) 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(99, 102, 241, 0.45) !important;
    font-weight: 600 !important;
    box-shadow: inset 3px 0 0 #6366F1 !important;
}

[data-testid="stSidebar"] .st-key-sidebar_active_nav [data-testid="stIconMaterial"],
[data-testid="stSidebar"] .st-key-sidebar_active_conv [data-testid="stIconMaterial"] {
    color: #A5B4FC !important;
}

/* Background Queue Status Pill */
[data-testid="stSidebar"] .sb-queue-pill {
    margin: 0.3rem 0 0 0;
    padding: 0.44rem 0.65rem;
    border-radius: 9px;
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(99, 102, 241, 0.35);
    font-size: 0.74rem;
    color: #E0E7FF;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}

[data-testid="stSidebar"] .sb-queue-count {
    font-weight: 700;
    color: #C7D2FE;
    white-space: nowrap;
}

/* Recent Conversations Empty State */
[data-testid="stSidebar"] .sb-recent-empty {
    font-size: 0.76rem;
    color: #6B7280;
    padding: 0.25rem 0.65rem;
    line-height: 1.45;
}

/* Bottom Profile Card */
[data-testid="stSidebar"] .sb-profile-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 0.58rem 0.72rem;
    width: 100%;
    box-sizing: border-box;
    overflow: hidden;
}

[data-testid="stSidebar"] .sb-profile-top {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 0.44rem;
    min-width: 0;
}

[data-testid="stSidebar"] .sb-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: rgba(99, 102, 241, 0.22);
    border: 1px solid rgba(99, 102, 241, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

[data-testid="stSidebar"] .sb-profile-text {
    min-width: 0;
    flex: 1;
}

[data-testid="stSidebar"] .sb-profile-name-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    min-width: 0;
}

[data-testid="stSidebar"] .sb-profile-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: #F9FAFB;
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
    flex: 1;
}

[data-testid="stSidebar"] .sb-role-badge {
    font-size: 0.6rem;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.22);
    color: #C7D2FE;
    letter-spacing: 0.04em;
    flex-shrink: 0;
}

[data-testid="stSidebar"] .sb-profile-email {
    font-size: 0.71rem;
    color: #9CA3AF;
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 100%;
    display: block;
}

[data-testid="stSidebar"] .sb-profile-status {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-top: 0.48rem;
    border-top: 1px solid #1F2937;
    font-size: 0.71rem;
}

[data-testid="stSidebar"] .sb-status-indicator {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #D1D5DB;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

[data-testid="stSidebar"] .sb-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

[data-testid="stSidebar"] .sb-version-tag {
    color: #6B7280;
    font-weight: 600;
    flex-shrink: 0;
}

/* Sign Out Button */
[data-testid="stSidebar"] .st-key-sidebar_sign_out [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .st-key-sidebar_sign_out button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid #1F2937 !important;
    border-radius: 9px !important;
    color: #CBD5E1 !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    min-height: 34px !important;
    height: 34px !important;
    width: 100% !important;
    justify-content: center !important;
    padding: 0 0.75rem !important;
    transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}

[data-testid="stSidebar"] .st-key-sidebar_sign_out [data-testid="stBaseButton-secondary"] > div,
[data-testid="stSidebar"] .st-key-sidebar_sign_out [data-testid="stBaseButton-secondary"] > div > span {
    justify-content: center !important;
    align-items: center !important;
    gap: 8px !important;
    width: auto !important;
}

[data-testid="stSidebar"] .st-key-sidebar_sign_out [data-testid="stIconMaterial"] {
    color: #9CA3AF !important;
    font-size: 1rem !important;
}

[data-testid="stSidebar"] .st-key-sidebar_sign_out [data-testid="stBaseButton-secondary"]:hover {
    background: rgba(239, 68, 68, 0.12) !important;
    border-color: rgba(239, 68, 68, 0.35) !important;
    color: #FCA5A5 !important;
}

[data-testid="stSidebar"] .st-key-sidebar_sign_out [data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"] {
    color: #FCA5A5 !important;
}

/* Short viewport safety: prevent footer/nav clipping on very short screens or high zoom */
@media (max-height: 670px) {
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div,
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"],
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] {
        overflow: visible !important;
        height: auto !important;
        flex: 0 0 auto !important;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_recent_section),
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > .st-key-sidebar_recent_section,
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_recent_section),
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > .st-key-sidebar_recent_section {
        flex: 0 0 auto !important;
        min-height: 110px !important;
        max-height: 160px !important;
    }
}

/* ================= MAIN BUTTONS ================= */
[data-testid="stMain"] .stButton > button {
    border-radius: 9px;
    font-weight: 500;
    font-size: 0.855rem;
    min-height: 37px;
    transition: all 0.15s ease;
}

[data-testid="stMain"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
    border: none;
    color: #FFFFFF;
    box-shadow: 0 1px 4px rgba(99, 102, 241, 0.24);
}

[data-testid="stMain"] .stButton > button[kind="primary"]:hover {
    opacity: 0.94;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.32);
}

[data-testid="stMain"] .stButton > button[kind="secondary"] {
    background-color: #FFFFFF;
    color: #111827;
    border: 1px solid #E5E7EB;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
}

[data-testid="stMain"] .stButton > button[kind="secondary"]:hover:not(:disabled) {
    border-color: #6366F1;
    color: #4F46E5;
    background-color: #EEF2FF;
}

[data-testid="stMain"] .stButton > button[kind="tertiary"] {
    color: #6366F1;
    font-weight: 600;
}

/* ================= HERO & HEADERS ================= */
.saas-hero {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 1.55rem 1.85rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    background-image: radial-gradient(circle at 92% 18%, rgba(99, 102, 241, 0.09) 0%, rgba(139, 92, 246, 0.04) 36%, transparent 65%);
}

.saas-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.09);
    color: #4F46E5;
    font-size: 0.74rem;
    font-weight: 600;
    margin-bottom: 0.65rem;
}

.saas-hero h1 {
    font-size: 1.75rem;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0 0 0.4rem 0;
}

.saas-hero p {
    font-size: 0.94rem;
    color: #64748B;
    margin: 0;
    max-width: 680px;
    line-height: 1.5;
}

.page-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.15rem;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid #E5E7EB;
}

.page-header-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.02em;
    margin: 0;
}

.page-header-sub {
    font-size: 0.86rem;
    color: #64748B;
    margin: 0.2rem 0 0 0;
}

/* ================= CARDS ================= */
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}

.stat-card:hover {
    border-color: #CBD5E1;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
}

.stat-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}

.stat-card-label {
    font-size: 0.73rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.stat-card-icon {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.stat-card-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.stat-card-sub {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.3rem;
}

[data-testid="stFileUploader"] section {
    background-color: #F8FAFC;
    border: 1.5px dashed #CBD5E1;
    border-radius: 12px;
    padding: 1.15rem 1.15rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}

[data-testid="stFileUploader"] section:hover {
    border-color: #6366F1;
    background-color: #EEF2FF;
}

.saas-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
}

.status-pill-success {
    background: rgba(16, 185, 129, 0.12);
    color: #059669;
}

.status-pill-accent {
    background: rgba(99, 102, 241, 0.11);
    color: #4F46E5;
}

.status-pill-warn {
    background: rgba(245, 158, 11, 0.13);
    color: #B45309;
}

.status-pill-muted {
    background: #F1F5F9;
    color: #64748B;
}

/* ================= WORKSPACE & CHAT ================= */
.workspace-panel-header {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
}

.chat-bubble-user {
    background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%);
    color: #FFFFFF;
    padding: 0.78rem 1rem;
    border-radius: 14px 14px 4px 14px;
    margin: 0.35rem 0 0.65rem auto;
    max-width: 86%;
    font-size: 0.9rem;
    line-height: 1.5;
    box-shadow: 0 2px 8px rgba(99, 102, 241, 0.18);
    word-wrap: break-word;
}

.chat-bubble-assistant {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    color: #111827;
    padding: 0.95rem 1.05rem;
    border-radius: 14px 14px 14px 4px;
    margin: 0.25rem 0 0.4rem 0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
}

.chat-role-label {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 0.74rem;
    font-weight: 600;
    color: #64748B;
    margin: 0.2rem 0 0.3rem 0;
}

.chat-role-label-user {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 6px;
    font-size: 0.71rem;
    font-weight: 600;
    color: #64748B;
    margin: 0.15rem 0 0.1rem 0;
}

.chat-turn-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent 0%, #E2E8F0 18%, #E2E8F0 82%, transparent 100%);
    margin: 0.65rem 0 0.45rem 0;
}

.ws-chat-history-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.35rem 0.65rem;
    margin: 0.1rem 0 0.45rem 0;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    font-size: 0.75rem;
    color: #475569;
}

/* Clearer chat stream scrollbar & smooth scrolling */
.st-key-ws_chat_stream {
    scroll-behavior: smooth;
    scrollbar-width: thin;
    scrollbar-color: rgba(99, 102, 241, 0.38) #F1F5F9;
}

.st-key-ws_chat_stream::-webkit-scrollbar {
    width: 8px;
}

.st-key-ws_chat_stream::-webkit-scrollbar-track {
    background: #F1F5F9;
    border-radius: 999px;
}

.st-key-ws_chat_stream::-webkit-scrollbar-thumb {
    background: rgba(99, 102, 241, 0.35);
    border-radius: 999px;
}

.st-key-ws_chat_stream::-webkit-scrollbar-thumb:hover {
    background: rgba(99, 102, 241, 0.55);
}

/* Thinking animation */
@keyframes pulseDot {
    0%, 80%, 100% { transform: scale(0.75); opacity: 0.4; }
    40% { transform: scale(1.1); opacity: 1; }
}

.thinking-box {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    color: #64748B;
    font-size: 0.86rem;
    margin-top: 0.35rem;
}

.thinking-dots span {
    display: inline-block;
    width: 6px;
    height: 6px;
    margin: 0 2px;
    background: #6366F1;
    border-radius: 50%;
    animation: pulseDot 1.3s infinite ease-in-out;
}

.thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.thinking-dots span:nth-child(3) { animation-delay: 0.4s; }

/* Empty State */
.empty-state {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 14px;
    padding: 2rem 1.5rem;
    text-align: center;
}

.empty-state-icon {
    width: 44px;
    height: 44px;
    border-radius: 11px;
    background: rgba(99, 102, 241, 0.1);
    color: #6366F1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.75rem;
}

.empty-state h3 {
    font-size: 1rem;
    font-weight: 600;
    color: #111827;
    margin: 0 0 0.3rem 0;
}

.empty-state p {
    font-size: 0.86rem;
    color: #64748B;
    margin: 0 auto;
    max-width: 440px;
    line-height: 1.5;
}

/* Inputs */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 9px;
    color: #111827;
}

[data-testid="stTextInput"] input:focus {
    border-color: #6366F1;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12);
}

/* Adaptive desktop/mobile heights for workspace viewports */
.st-key-ws_pdf_viewport,
.st-key-ws_chat_stream,
.st-key-ws_summary_stream {
    height: clamp(420px, 65vh, 620px) !important;
}

@media (max-width: 1024px) {
    .st-key-ws_split_pane > [data-testid="stHorizontalBlock"],
    .st-key-ws_split_pane > div > [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 1.15rem !important;
    }
    .st-key-ws_split_pane > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-ws_split_pane > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    .st-key-ws_pdf_viewport,
    .st-key-ws_chat_stream,
    .st-key-ws_summary_stream {
        height: clamp(320px, 52vh, 480px) !important;
    }
}

@media (max-width: 900px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.1rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .saas-hero {
        padding: 1.25rem;
    }
    .saas-hero h1 {
        font-size: 1.4rem;
    }
}

@media (max-width: 640px) {
    .st-key-ws_pdf_toolbar > [data-testid="stHorizontalBlock"],
    .st-key-ws_pdf_toolbar > div > [data-testid="stHorizontalBlock"],
    .st-key-ws_ai_header > [data-testid="stHorizontalBlock"],
    .st-key-ws_ai_header > div > [data-testid="stHorizontalBlock"],
    .st-key-ws_top_bar > [data-testid="stHorizontalBlock"],
    .st-key-ws_top_bar > div > [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    .st-key-ws_pdf_toolbar > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-ws_pdf_toolbar > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .st-key-ws_pdf_viewport,
    .st-key-ws_chat_stream,
    .st-key-ws_summary_stream {
        height: clamp(270px, 46vh, 400px) !important;
    }
    .chat-bubble-user {
        max-width: 94%;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )
