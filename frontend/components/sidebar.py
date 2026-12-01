"""Sidebar navigation and explicit source-collection selection."""

import streamlit as st

from frontend.components.chat_interface import (
    SOURCE_LABELS,
    source_category_from_label,
)


def render_sidebar() -> tuple[str, str]:
    """Return the selected page and API source category."""
    with st.sidebar:
        st.title("🎓 College RAG Assistant")
        st.caption("Answers grounded in your selected documents")
        page = st.radio(
            "Navigation",
            options=["Chat", "Upload documents", "Evaluation Dashboard"],
            label_visibility="collapsed",
        )
        st.divider()
        source_label = st.radio(
            "Search collection",
            options=list(SOURCE_LABELS),
            help="Each chat request searches only the selected collection.",
        )
        st.divider()
        st.caption(
            "The assistant uses retrieved document evidence and provides source references."
        )
        st.caption(
            "Supplementary/testing data is separate and is not official SRM AP policy evidence."
        )

    source_category = source_category_from_label(source_label)
    return page, source_category
