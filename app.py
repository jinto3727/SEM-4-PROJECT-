"""Knowly AI — Intelligent Knowledge Assistant (Streamlit entry point).

Run with:
    streamlit run app.py

The script only wires the interface together; all retrieval and generation
logic lives in the ``core`` package.
"""

from __future__ import annotations

import streamlit as st

from core.errors import KnowlyError
from ui.pages import (
    PAGES,
    render_about,
    render_chat,
    render_compare,
    render_documents,
    render_sidebar,
    render_summary,
    render_upload,
)
from ui.services import get_services
from ui.theme import inject_theme

st.set_page_config(
    page_title="Knowly AI — Intelligent Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

_RENDERERS = {
    "Upload & Index": render_upload,
    "Chat": render_chat,
    "Documents": render_documents,
    "Summarise": render_summary,
    "Compare": render_compare,
    "About": render_about,
}

_DEFAULTS = {
    "messages": [],
    "doc_filter": [],
    "nav_option": PAGES[0],
    "last_summary": None,
    "last_comparison": None,
}


def _init_state() -> None:
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    inject_theme()
    _init_state()

    try:
        services = get_services()
    except KnowlyError as exc:
        st.error(exc.user_message)
        st.stop()

    page = render_sidebar(services)
    renderer = _RENDERERS.get(page, render_upload)
    try:
        renderer(services)
    except KnowlyError as exc:
        st.error(exc.user_message)


main()
