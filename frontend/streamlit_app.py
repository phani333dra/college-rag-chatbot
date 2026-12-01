"""Streamlit entry point for the SRM AP College AI Assistant."""

import streamlit as st

from frontend.components.chat_interface import render_chat_interface
from frontend.components.document_upload import render_document_upload
from frontend.components.evaluation_dashboard import render_evaluation_dashboard
from frontend.components.sidebar import render_sidebar


def main() -> None:
    """Render the chatbot application."""
    st.set_page_config(
        page_title="SRM AP College AI Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root {
            --sidebar: #344C42;
            --sidebar-secondary: #DCE5DC;
            --page: #F5F4EF;
            --surface: #FFFFFF;
            --ink: #303832;
            --green: #344C42;
            --user-surface: #E4EDE5;
            --user-ink: #344C42;
            --accent: #A8B9A5;
            --border: #DFE4DC;
            --muted: #777F78;
            --error-surface: #FCEAEA;
            --error-ink: #922F35;
            --success-ink: #386641;
            --general-label-surface: #EEE9F2;
            --general-label-ink: #594968;
        }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: var(--page);
            color: var(--ink);
        }
        [data-testid="stAppViewContainer"] .main .block-container {
            width: 100%;
            max-width: 1120px;
            padding: 2rem clamp(1rem, 4vw, 2.5rem) 5rem;
        }
        .stApp,
        .stApp p,
        .stApp label,
        .stApp li,
        [data-testid="stMarkdownContainer"] {
            color: var(--ink);
        }
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4 {
            color: var(--green);
            letter-spacing: -0.02em;
        }
        .stApp p,
        .stApp li {
            line-height: 1.65;
        }
        .stApp [data-testid="stMarkdownContainer"] p:last-child {
            margin-bottom: 0;
        }
        .stApp [data-testid="stMarkdownContainer"] ul,
        .stApp [data-testid="stMarkdownContainer"] ol {
            padding-left: 1.5rem;
            margin-bottom: 0.9rem;
        }
        [data-testid="stHeader"] {
            background: rgba(245, 244, 239, 0.96);
        }
        [data-testid="stToolbar"] {
            background: transparent;
        }
        [data-testid="stBottom"] {
            background: var(--page);
            border-top: 1px solid var(--border);
        }
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {
            background: var(--sidebar);
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
        [data-testid="stSidebar"] [data-testid="stHelp"] {
            color: var(--sidebar-secondary);
        }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: var(--sidebar-secondary);
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"] {
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] {
            display: flex;
            align-items: center;
            width: 100%;
            min-height: 2.7rem;
            padding: 0.45rem 0.65rem;
            border: 1px solid transparent;
            border-radius: 8px;
            color: #FFFFFF;
            background: transparent;
            transition: background-color 140ms ease, border-color 140ms ease,
                box-shadow 140ms ease, color 140ms ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] * {
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
            background: #526B5C;
            border-color: var(--accent);
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:focus-within {
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"] input[type="radio"] {
            accent-color: var(--accent);
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Navigation"]
        [data-testid="stRadioOption"] {
            background: #526B5C;
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Navigation"]
        [data-testid="stRadioOption"]:hover {
            background: #526B5C;
            border-color: var(--accent);
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Navigation"]
        [data-testid="stRadioOption"]:has([aria-checked="true"]),
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Navigation"]
        [data-testid="stRadioOption"]:has(input:checked) {
            color: #26372D;
            background: #E1EAE1;
            border-color: var(--accent);
            box-shadow: inset 3px 0 0 var(--accent);
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Navigation"]
        [data-testid="stRadioOption"]:has([aria-checked="true"]) *,
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Navigation"]
        [data-testid="stRadioOption"]:has(input:checked) * {
            color: #26372D;
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Search collection"]
        [data-testid="stRadioOption"]:has([aria-checked="true"]),
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Search collection"]
        [data-testid="stRadioOption"]:has(input:checked) {
            background: #526B5C;
            border-color: var(--accent);
            box-shadow: inset 3px 0 0 var(--accent);
        }
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Search collection"]
        [data-testid="stRadioOption"]:has([aria-checked="true"]) *,
        [data-testid="stSidebar"] [data-testid="stRadioGroup"][aria-label="Search collection"]
        [data-testid="stRadioOption"]:has(input:checked) * {
            color: #FFFFFF;
        }
        [data-testid="stSidebar"] a {
            color: var(--sidebar-secondary);
        }
        [data-testid="stSidebar"] a:hover {
            color: #FFFFFF;
            text-decoration-color: var(--accent);
        }
        .hero-card {
            padding: clamp(1.25rem, 3vw, 1.8rem) clamp(1.25rem, 4vw, 2rem);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent);
            border-radius: 16px;
            color: #FFFFFF;
            background: linear-gradient(120deg, #344C42, #496255);
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(52, 76, 66, 0.1);
        }
        .hero-card h1 {
            color: #FFFFFF;
            margin-bottom: 0.35rem;
            font-size: clamp(1.45rem, 3vw, 1.8rem);
        }
        .hero-card div {
            color: var(--sidebar-secondary);
            line-height: 1.55;
        }
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stWidgetLabel"] p,
        .muted {
            color: var(--muted);
        }
        [data-testid="stChatMessage"] {
            padding: 1rem 1.15rem;
            border-radius: 14px;
            margin: 0.75rem 0;
            border: 1px solid var(--border);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background: var(--surface);
            color: var(--ink);
            box-shadow: 0 2px 8px rgba(52, 76, 66, 0.04);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: var(--user-surface);
            border-color: var(--border);
            color: var(--user-ink);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) * {
            color: var(--user-ink);
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
            font-size: clamp(16px, 1.1vw, 18px);
            line-height: 1.75;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
        [data-testid="stMarkdownContainer"],
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
        [data-testid="stMarkdownContainer"] * {
            color: var(--ink);
        }
        [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] {
            color: var(--muted);
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        [data-testid="chatAvatarIcon-assistant"] {
            color: var(--accent) !important;
        }
        [data-testid="chatAvatarIcon-user"] {
            color: var(--green) !important;
        }
        .response-label {
            display: inline-flex;
            align-items: center;
            max-width: 100%;
            padding: 0.2rem 0.6rem;
            border: 1px solid transparent;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            line-height: 1.4;
        }
        .response-label--general {
            color: var(--general-label-ink);
            background: var(--general-label-surface);
        }
        .response-label--document {
            color: var(--green);
            background: var(--user-surface);
        }
        .response-label--conversation {
            color: var(--ink);
            background: #F0F1ED;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
        [data-testid="stMarkdownContainer"] .response-label--general {
            color: var(--general-label-ink) !important;
            background: var(--general-label-surface);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
        [data-testid="stMarkdownContainer"] .response-label--document {
            color: var(--green) !important;
            background: var(--user-surface);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
        [data-testid="stMarkdownContainer"] .response-label--conversation {
            color: var(--ink) !important;
            background: #F0F1ED;
        }
        .stButton > button,
        [data-testid="stFormSubmitButton"] button {
            border-radius: 9px;
            font-weight: 600;
            min-height: 2.65rem;
            border-color: var(--border);
            color: var(--green);
            transition: background-color 140ms ease, border-color 140ms ease,
                color 140ms ease;
        }
        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            border-color: var(--green);
            color: var(--green);
            background: var(--user-surface);
        }
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] button[kind="primary"] {
            background: var(--green);
            border-color: var(--green);
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
            background: #496255;
            border-color: var(--accent);
            color: #FFFFFF;
        }
        .stButton > button:focus-visible,
        [data-testid="stFormSubmitButton"] button:focus-visible,
        [data-testid="stChatInput"] button:focus-visible,
        [data-testid="stSidebar"] input[type="radio"]:focus-visible {
            outline: 2px solid var(--accent);
            outline-offset: 2px;
            box-shadow: 0 0 0 3px rgba(168, 185, 165, 0.25);
        }
        .stApp a {
            color: var(--green);
            text-decoration-color: var(--accent);
        }
        .stApp a:hover {
            color: #496255;
        }
        .stApp input,
        .stApp textarea,
        .stApp [data-baseweb="select"] > div {
            color: var(--ink);
        }
        .stApp input::placeholder,
        .stApp textarea::placeholder {
            color: var(--muted);
            opacity: 1;
        }
        .stApp input:focus,
        .stApp textarea:focus,
        .stApp [data-baseweb="select"]:focus-within {
            border-color: var(--green);
            box-shadow: 0 0 0 2px rgba(168, 185, 165, 0.3);
        }
        [data-testid="stChatInput"] textarea {
            background: var(--surface);
            color: var(--ink);
            border: 1px solid var(--border);
            border-radius: 10px;
            line-height: 1.5;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: var(--muted);
            opacity: 1;
        }
        [data-testid="stChatInput"] button {
            color: var(--green);
            background: var(--surface);
            border-radius: 8px;
            transition: background-color 140ms ease, color 140ms ease;
        }
        [data-testid="stChatInput"] button:hover {
            color: #FFFFFF;
            background: var(--green);
        }
        [data-testid="stExpander"] {
            border-radius: 10px;
            border-color: var(--border);
            background: var(--surface);
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {
            color: var(--green);
        }
        [data-testid="stExpander"] summary:hover {
            background: var(--user-surface);
        }
        [role="tooltip"],
        [data-testid="stTooltipContent"] {
            color: #FFFFFF;
            background: var(--green);
            border: 1px solid var(--accent);
            border-radius: 8px;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
            background: var(--error-surface);
            border: 1px solid #EAC9C8;
            border-radius: 10px;
            color: var(--error-ink);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) * {
            color: var(--error-ink);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
            background: #EFF5EF;
            border: 1px solid var(--border);
            border-radius: 10px;
            color: var(--success-ink);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) * {
            color: var(--success-ink);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
            background: #F0F1ED;
            border: 1px solid var(--border);
            border-radius: 10px;
            color: var(--green);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) * {
            color: var(--green);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
            background: var(--user-surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            color: var(--user-ink);
        }
        [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
        [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] * {
            color: var(--ink);
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) * {
            color: var(--user-ink);
        }
        @media (max-width: 640px) {
            [data-testid="stAppViewContainer"] .main .block-container {
                padding: 1rem 0.85rem 5rem;
            }
            [data-testid="stChatMessage"] {
                padding: 0.85rem;
            }
            .hero-card {
                margin-bottom: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    page, source_category = render_sidebar()
    if page == "Upload documents":
        render_document_upload(source_category)
    elif page == "Evaluation Dashboard":
        render_evaluation_dashboard()
    else:
        render_chat_interface(source_category)


if __name__ == "__main__":
    main()
