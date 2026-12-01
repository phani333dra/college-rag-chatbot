"""Chat UI and HTTP client helpers for the FastAPI chat endpoint."""

import html
import os
from collections.abc import Callable
from typing import Any

import httpx
import streamlit as st

DEFAULT_BACKEND_URL = "http://127.0.0.1:8001"
CHAT_QUERY_PATH = "/chat/query"
REQUEST_TIMEOUT_SECONDS = 60.0
SOURCE_LABELS = {
    "Official SRM AP documents": "official_srm_ap",
    "Official VIT AP documents": "official_vit_ap",
    "Supplementary testing documents": "supplementary_testing",
}
CHAT_RESPONSE_TYPES = {
    "General conversation",
    "General AI answer",
    "Official SRM AP document answer",
    "Official VIT AP document answer",
    "Supplementary document answer",
}
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CONTENT_LENGTH = 4000


class FrontendAPIError(Exception):
    """Raised when a backend request fails or returns an invalid response."""


def get_backend_url() -> str:
    """Return the configured backend base URL without a trailing slash."""
    return os.getenv("RAG_BACKEND_URL", DEFAULT_BACKEND_URL).strip().rstrip("/")


def source_category_from_label(label: str) -> str:
    """Map a visible source choice to the backend's category value."""
    try:
        return SOURCE_LABELS[label]
    except KeyError as error:
        raise ValueError("Choose one of the available document sources.") from error


def build_chat_payload(
    question: str,
    source_category: str,
    conversation_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the exact request body expected by POST /chat/query."""
    if source_category not in {
        "official_srm_ap",
        "official_vit_ap",
        "supplementary_testing",
    }:
        raise ValueError("Invalid source category.")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
    payload: dict[str, Any] = {
        "question": question.strip(),
        "source_category": source_category,
    }
    if conversation_history:
        history = []
        for turn in conversation_history[-MAX_HISTORY_MESSAGES:]:
            role = turn.get("role")
            content = turn.get("content")
            response_type = turn.get("response_type")
            if not isinstance(role, str) or role not in {"user", "assistant"}:
                raise ValueError("Invalid conversation history role.")
            if not isinstance(content, str) or not content:
                raise ValueError("Conversation history content must not be empty.")
            if response_type is not None and (
                not isinstance(response_type, str)
                or response_type not in CHAT_RESPONSE_TYPES
            ):
                raise ValueError("Invalid conversation history response type.")
            history_turn = {
                "role": role,
                "content": content[:MAX_HISTORY_CONTENT_LENGTH],
            }
            if "response_type" in turn:
                history_turn["response_type"] = response_type
            history.append(history_turn)
        payload["conversation_history"] = history
    return payload


def post_backend_request(
    endpoint: str,
    *,
    json_payload: dict[str, Any] | None = None,
    files: dict[str, tuple[str, bytes, str]] | None = None,
    data: dict[str, str] | None = None,
    backend_url: str | None = None,
    post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Send a bounded-time HTTP request and validate its JSON object response."""
    request_post = post or httpx.post
    try:
        response = request_post(
            f"{(backend_url or get_backend_url()).rstrip('/')}{endpoint}",
            json=json_payload,
            files=files,
            data=data,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise FrontendAPIError(
            "The chatbot backend request timed out after "
            f"{REQUEST_TIMEOUT_SECONDS:g} seconds."
        ) from error
    except httpx.ConnectError as error:
        raise FrontendAPIError(
            "Could not connect to the chatbot backend. Check its address and "
            "that it is running."
        ) from error
    except httpx.RequestError as error:
        raise FrontendAPIError(
            "The request to the chatbot backend failed before it returned a "
            f"response ({type(error).__name__})."
        ) from error

    if response.status_code >= 400:
        detail = None
        try:
            body = response.json()
            detail = body.get("detail") if isinstance(body, dict) else None
        except (ValueError, TypeError):
            detail = None
        detail = _format_error_detail(detail)
        if response.status_code < 500:
            message = (
                "The chatbot backend rejected the request "
                f"(HTTP {response.status_code}): {detail}"
            )
        else:
            message = (
                "The chatbot backend returned a server error "
                f"(HTTP {response.status_code}): {detail}"
            )
        raise FrontendAPIError(message)

    try:
        body = response.json()
    except (ValueError, TypeError) as error:
        raise FrontendAPIError(
            "The chatbot backend returned a successful response that was not "
            "valid JSON."
        ) from error
    if not isinstance(body, dict):
        raise FrontendAPIError(
            "The chatbot backend returned invalid JSON: expected a JSON object."
        )
    return body


def _format_error_detail(detail: Any) -> str:
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list):
        messages = []
        for item in detail:
            if not isinstance(item, dict):
                continue
            message = item.get("msg")
            if not isinstance(message, str) or not message:
                continue
            location = item.get("loc")
            if isinstance(location, (list, tuple)):
                location_text = ".".join(str(part) for part in location)
                if location_text:
                    message = f"{location_text}: {message}"
            messages.append(message)
        if messages:
            return "; ".join(messages)
    if isinstance(detail, dict):
        for key in ("message", "msg", "error"):
            message = detail.get(key)
            if isinstance(message, str) and message:
                return message
    return "No human-readable error details were returned."


def send_chat_query(
    question: str,
    source_category: str,
    *,
    conversation_history: list[dict[str, str]] | None = None,
    backend_url: str | None = None,
    post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Send a question to the existing chat API using its exact contract."""
    payload = build_chat_payload(question, source_category, conversation_history)
    return post_backend_request(
        CHAT_QUERY_PATH,
        json_payload=payload,
        backend_url=backend_url,
        post=post,
    )


def _render_response_label(response_type: str) -> None:
    label_classes = {
        "General conversation": "response-label--conversation",
        "General AI answer": "response-label--general",
        "Official SRM AP document answer": "response-label--document",
        "Official VIT AP document answer": "response-label--document",
        "Supplementary document answer": "response-label--document",
    }
    label_class = label_classes.get(response_type, "response-label--conversation")
    st.markdown(
        f'<span class="response-label {label_class}">'
        f"{html.escape(response_type)}</span>",
        unsafe_allow_html=True,
    )


def _answer_without_inline_citations(
    answer: str,
    citations: list[dict[str, Any]],
) -> str:
    if not citations:
        return answer
    citation_headings = (
        "Sources (official SRM AP collection):",
        "Sources (official VIT-AP University collection):",
        "Sources (supplementary/testing only; not official SRM AP policy evidence):",
    )
    for heading in citation_headings:
        marker = f"\n\n{heading}"
        if marker in answer:
            return answer.split(marker, maxsplit=1)[0].rstrip()
    return answer


def render_chat_interface(source_category: str) -> None:
    """Render conversation history, source citations, and the chat input."""
    assistant_title = (
        "VIT AP College AI Assistant"
        if source_category == "official_vit_ap"
        else "SRM AP College AI Assistant"
    )
    st.markdown(
        f"""
        <div class="hero-card">
          <h1>{assistant_title}</h1>
          <div>Ask a question and receive an answer grounded in the selected documents.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if source_category == "supplementary_testing":
        st.warning(
            "Supplementary/testing documents are not official SRM AP policy evidence."
        )
    elif source_category == "official_vit_ap":
        st.caption("Searching official VIT AP documents only.")
    else:
        st.caption("Searching official SRM AP documents only.")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Welcome! Ask about information in the selected documents. "
                    "If the documents do not provide enough evidence, I will say so."
                ),
                "citations": [],
                "response_type": "General conversation",
            }
        ]

    controls = st.columns([1, 5])
    with controls[0]:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    if len(st.session_state.chat_messages) <= 1:
        st.info(
            "Start by entering a question below. Choose the source collection "
            "in the sidebar."
        )

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                response_type = message.get("response_type")
                if response_type:
                    _render_response_label(response_type)
                _render_citations(message.get("citations", []))

    question = st.chat_input("Ask a question about the selected documents")
    if not question:
        return

    conversation_history = [
        {
            key: message[key]
            for key in ("role", "content", "response_type")
            if key in message
        }
        for message in st.session_state.chat_messages
        if message.get("role") in {"user", "assistant"}
    ][-20:]
    st.session_state.chat_messages.append(
        {"role": "user", "content": question, "citations": []}
    )
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and preparing an answer..."):
            try:
                response = send_chat_query(
                    question,
                    source_category,
                    conversation_history=conversation_history,
                )
                answer = response.get("answer")
                citations = response.get("citations", [])
                response_type = response.get("response_type")
                if (
                    not isinstance(answer, str)
                    or not isinstance(citations, list)
                    or (
                        response_type is not None
                        and not isinstance(response_type, str)
                    )
                ):
                    raise FrontendAPIError(
                        "The chatbot backend response is missing valid chat "
                        "fields (answer, citations, or response type)."
                    )
                st.markdown(_answer_without_inline_citations(answer, citations))
                if response_type:
                    _render_response_label(response_type)
                _render_citations(citations)
                st.session_state.chat_messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "response_type": response_type,
                    }
                )
            except (FrontendAPIError, ValueError) as error:
                safe_message = str(error)
                st.error(safe_message)
                st.session_state.chat_messages.append(
                    {
                        "role": "assistant",
                        "content": f"I couldn't complete that request: {safe_message}",
                        "citations": [],
                        "response_type": None,
                    }
                )


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    source_fields = (
        "filename",
        "source_category",
        "collection_name",
        "dataset_owner",
        "dataset_name",
        "source_filename",
        "file_type",
        "source_platform",
        "repository_url",
        "institution",
    )
    location_fields = (
        ("page_number", "page"),
        ("paragraph_number", "paragraph"),
        ("line_number", "line"),
        ("row_number", "row"),
        ("record_number", "record"),
        ("json_path", "JSON path"),
        ("section", "section"),
    )
    sources: dict[tuple[Any, ...], dict[str, Any]] = {}
    invalid_source_count = 0
    for citation in citations:
        if not isinstance(citation, dict):
            invalid_source_count += 1
            continue
        key = tuple(citation.get(field) for field in source_fields)
        source = sources.setdefault(
            key,
            {
                "citation": citation,
                "locations": [],
            },
        )
        location_parts = [
            f"{label} {citation[field]}"
            for field, label in location_fields
            if citation.get(field) is not None
        ]
        location = ", ".join(location_parts) if location_parts else "Location not provided"
        if location not in source["locations"]:
            source["locations"].append(location)

    if not sources:
        st.caption("Source details are unavailable for this answer.")
        return

    with st.expander("View Sources"):
        if invalid_source_count:
            st.warning(
                f"{invalid_source_count} source entr"
                f"{'y' if invalid_source_count == 1 else 'ies'} could not be displayed."
            )
        for index, source in enumerate(sources.values()):
            citation = source["citation"]
            category = citation.get("source_category")
            filename = (
                citation.get("source_filename")
                if category == "official_vit_ap"
                else citation.get("filename")
            ) or citation.get("filename") or "Unknown document"
            st.markdown(f"**{html.escape(str(filename))}**")
            if category == "supplementary_testing":
                st.warning(
                    "Supplementary/testing source — not official SRM AP policy evidence."
                )
            elif category == "official_srm_ap":
                st.caption("Source category: Official SRM AP documents")
            elif category == "official_vit_ap":
                st.caption("Source category: Official VIT AP documents")
            elif category:
                st.caption(f"Source category: {html.escape(str(category))}")

            provenance = (
                ("Source platform", "source_platform"),
                ("Dataset owner", "dataset_owner"),
                ("Dataset name", "dataset_name"),
                ("Original filename", "source_filename"),
                ("File type", "file_type"),
                ("Institution described", "institution"),
                ("Collection", "collection_name"),
            )
            for label, field in provenance:
                value = citation.get(field)
                if value:
                    st.caption(f"{label}: {value}")
            repository_url = citation.get("repository_url")
            if repository_url:
                st.text(f"Repository URL: {repository_url}")
            st.caption("References: " + "; ".join(source["locations"]))
            if index < len(sources) - 1:
                st.divider()
