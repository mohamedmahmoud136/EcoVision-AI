"""Reusable horizontal navigation and SaaS UI components."""

from __future__ import annotations

import streamlit as st

NAV_ITEMS: tuple[str, ...] = (
    "Overview",
    "Classification",
    "Batch Analysis",
    "Object Detection",
    "Video Analysis",
    "Model Intelligence",
)

NAV_LABELS = {
    "Classification": "Image Classification",
    "Batch Analysis": "Batch Classification",
}


def render_top_nav(active_page: str) -> str:
    """Render persistent horizontal navigation bar with active-page indicator."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = active_page

    cols = st.columns([1.7, 0.8, 1.45, 1.45, 1.25, 1.2, 1.5])
    with cols[0]:
        st.markdown(
            '<div class="sw-nav-brand"><span class="sw-nav-dot"></span>'
            '<span class="sw-nav-title">EcoVision AI</span></div>',
            unsafe_allow_html=True,
        )

    for idx, label in enumerate(NAV_ITEMS, start=1):
        is_active = st.session_state["active_page"] == label
        with cols[idx]:
            if st.button(
                NAV_LABELS.get(label, label),
                key=f"nav_{label}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = label
                st.rerun()

    st.markdown('<div class="sw-nav-divider"></div>', unsafe_allow_html=True)
    return st.session_state["active_page"]


def render_section_header(eyebrow: str, title: str, subtitle: str | None = None) -> None:
    """Render a consistent section header with eyebrow, title, and muted subtitle."""
    sub_html = f'<p class="sw-muted" style="margin-top:4px;">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div style="margin-bottom: 14px;">'
        f'<div class="sw-eyebrow">{eyebrow}</div>'
        f'<h2 style="margin:0; font-size:1.45rem;">{title}</h2>'
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def status_pill_html(status: str) -> str:
    """Return an HTML status badge without exposing internal paths."""
    normalized = status.lower()
    if normalized in {"loaded", "ready", "available", "active"}:
        cls = "sw-pill"
    elif normalized in {"cpu", "standby"}:
        cls = "sw-pill sw-pill-warn"
    else:
        cls = "sw-pill sw-pill-muted"
    return f'<span class="{cls}">{status.title()}</span>'
