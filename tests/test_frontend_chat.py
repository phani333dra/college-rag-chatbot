"""Presentation helpers for the Streamlit chat interface."""

import httpx
import pytest

from frontend.components.chat_interface import (
    FrontendAPIError,
    SOURCE_LABELS,
    _answer_without_inline_citations,
    build_chat_payload,
    get_backend_url,
    post_backend_request,
    send_chat_query,
    source_category_from_label,
)
from frontend.components import document_upload as document_upload_module
from frontend.components.document_upload import (
    _default_source_index,
    upload_document,
    upload_documents,
)


def test_chat_payload_matches_api_contract_and_bounds_history() -> None:
    history = [
        {"role": "user", "content": f"Message {index}"}
        for index in range(21)
    ]
    history[1] = {"role": "assistant", "content": "x" * 4001}
    history[2] = {
        "role": "assistant",
        "content": "Previous answer.",
        "response_type": "General conversation",
    }

    payload = build_chat_payload(
        " What programmes are offered for 2026–2027? ",
        "official_srm_ap",
        history,
    )

    assert payload["question"] == "What programmes are offered for 2026–2027?"
    assert payload["source_category"] == "official_srm_ap"
    assert len(payload["conversation_history"]) == 20
    assert len(payload["conversation_history"][0]["content"]) == 4000
    assert payload["conversation_history"][1]["response_type"] == "General conversation"


def test_vit_upload_option_sends_official_vit_category() -> None:
    request_arguments = {}

    def post(url, **kwargs):
        request_arguments.update(url=url, **kwargs)
        return httpx.Response(200, json={"status": "completed"})

    source_category = source_category_from_label("Official VIT AP documents")
    response = upload_document(
        "policy.pdf",
        b"PDF data",
        source_category,
        post=post,
    )

    assert response == {"status": "completed"}
    assert request_arguments["url"].endswith("/documents/upload")
    assert request_arguments["data"] == {"source_category": "official_vit_ap"}


def test_default_backend_url_is_shared_by_upload_and_chat(monkeypatch) -> None:
    monkeypatch.delenv("RAG_BACKEND_URL", raising=False)
    request_urls = []

    def post(url, **kwargs):
        request_urls.append(url)
        return httpx.Response(200, json={"answer": "ok"})

    assert get_backend_url() == "http://127.0.0.1:8001"
    upload_document(
        "policy.pdf",
        b"PDF data",
        "official_vit_ap",
        post=post,
    )
    send_chat_query(
        "What does this document say?",
        "official_vit_ap",
        post=post,
    )

    assert request_urls == [
        "http://127.0.0.1:8001/documents/upload",
        "http://127.0.0.1:8001/chat/query",
    ]


def test_vit_is_available_as_a_sidebar_and_chat_source() -> None:
    assert SOURCE_LABELS["Official VIT AP documents"] == "official_vit_ap"

    payload = build_chat_payload(
        "What does this document say?",
        source_category_from_label("Official VIT AP documents"),
    )

    assert payload["source_category"] == "official_vit_ap"


def test_upload_form_accepts_multiple_files(monkeypatch) -> None:
    uploader_arguments = {}
    monkeypatch.setattr(document_upload_module.st, "title", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(document_upload_module.st, "write", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        document_upload_module.st,
        "radio",
        lambda *_args, **_kwargs: "Official SRM AP documents",
    )
    monkeypatch.setattr(document_upload_module.st, "info", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        document_upload_module.st,
        "file_uploader",
        lambda *_args, **kwargs: uploader_arguments.update(kwargs) or [],
    )
    monkeypatch.setattr(
        document_upload_module.st,
        "caption",
        lambda *_args, **_kwargs: None,
    )

    document_upload_module.render_document_upload("official_srm_ap")

    assert uploader_arguments["accept_multiple_files"] is True


def test_multiple_uploads_keep_each_files_success_or_failure() -> None:
    calls = []

    def post(url, **kwargs):
        filename = kwargs["files"]["file"][0]
        calls.append(filename)
        if filename == "invalid.pdf":
            return httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "loc": ["body", "source_category"],
                            "msg": "Unsupported source category.",
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"filename": filename, "stored_chunk_count": 2},
        )

    outcomes = upload_documents(
        [
            ("valid.pdf", 8, b"PDF data"),
            ("invalid.pdf", 8, b"PDF data"),
        ],
        "official_vit_ap",
        post=post,
    )

    assert calls == ["valid.pdf", "invalid.pdf"]
    assert outcomes[0].summary == {
        "filename": "valid.pdf",
        "stored_chunk_count": 2,
    }
    assert outcomes[0].error is None
    assert outcomes[1].summary is None
    assert "body.source_category" in outcomes[1].error
    assert "Unsupported source category." in outcomes[1].error


def test_upload_defaults_preserve_existing_source_choices() -> None:
    assert _default_source_index("official_srm_ap") == 0
    assert _default_source_index("supplementary_testing") == 1
    assert _default_source_index("official_vit_ap") == 2


def test_answer_display_avoids_repeating_sources_shown_in_expander() -> None:
    answer = (
        "The academic calendar lists term dates.\n\n"
        "Sources (supplementary/testing only; not official SRM AP policy evidence):\n"
        "- faq.csv, row 4"
    )

    displayed = _answer_without_inline_citations(answer, [{"filename": "faq.csv"}])

    assert displayed == "The academic calendar lists term dates."


def test_answer_display_keeps_citations_when_no_source_list_is_appended() -> None:
    answer = "The answer mentions its source inline (faq.csv, row 4)."

    displayed = _answer_without_inline_citations(answer, [{"filename": "faq.csv"}])

    assert displayed == answer


def test_general_answer_display_does_not_remove_text_without_citations() -> None:
    answer = "The phrase Sources appears in this general explanation."

    displayed = _answer_without_inline_citations(answer, [])

    assert displayed == answer


def test_backend_connection_error_is_distinct_from_http_errors() -> None:
    def fail_to_connect(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(FrontendAPIError, match="Could not connect") as error:
        post_backend_request("/chat/query", post=fail_to_connect)

    assert "HTTP" not in str(error.value)


def test_backend_timeout_has_a_specific_message() -> None:
    def time_out(*_args, **_kwargs):
        raise httpx.ReadTimeout("request timed out")

    with pytest.raises(FrontendAPIError, match="request timed out") as error:
        post_backend_request("/chat/query", post=time_out)

    assert "60 seconds" in str(error.value)


@pytest.mark.parametrize(
    ("status_code", "detail", "expected_message"),
    [
        (
            422,
            "Question must not be empty.",
            "request (HTTP 422): Question must not be empty.",
        ),
        (
            502,
            "Answer generation is temporarily unavailable.",
            "server error (HTTP 502): Answer generation is temporarily unavailable.",
        ),
    ],
)
def test_backend_http_errors_include_status_and_detail(
    status_code: int,
    detail: str,
    expected_message: str,
) -> None:
    response = httpx.Response(status_code, json={"detail": detail})

    with pytest.raises(FrontendAPIError) as error:
        post_backend_request(
            "/chat/query",
            post=lambda *_args, **_kwargs: response,
        )

    assert expected_message in str(error.value)
    assert "Could not connect" not in str(error.value)


def test_backend_validation_error_formats_fastapi_detail_list() -> None:
    response = httpx.Response(
        422,
        json={
            "detail": [
                {
                    "loc": ["body", "source_category"],
                    "msg": "Input should be 'official_srm_ap'.",
                }
            ]
        },
    )

    with pytest.raises(FrontendAPIError) as error:
        post_backend_request(
            "/documents/upload",
            post=lambda *_args, **_kwargs: response,
        )

    assert "body.source_category" in str(error.value)
    assert "Input should be 'official_srm_ap'." in str(error.value)


@pytest.mark.parametrize(
    ("response", "expected_message"),
    [
        (
            httpx.Response(200, content=b"not-json"),
            "successful response that was not valid JSON",
        ),
        (
            httpx.Response(200, json=["not", "an", "object"]),
            "expected a JSON object",
        ),
    ],
)
def test_invalid_backend_responses_have_specific_messages(
    response: httpx.Response,
    expected_message: str,
) -> None:
    with pytest.raises(FrontendAPIError, match=expected_message):
        post_backend_request(
            "/chat/query",
            post=lambda *_args, **_kwargs: response,
        )
