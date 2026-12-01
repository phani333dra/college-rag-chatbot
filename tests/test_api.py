"""API tests using mocked RAG services and FastAPI TestClient."""

import csv
import json
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import backend.app.api.routes as routes_module
from backend.app.api.routes import (
    get_answer_service,
    get_ingestion_service,
    get_retrieval_service,
    router,
)
from backend.app.services.answer_service import (
    AnswerDiagnosticTrace,
    AnswerGenerationError,
    AnswerResult,
    CitationValidationOutcome,
    SourceCitation,
)
from backend.app.services.ingestion_service import IngestionSummary
from backend.app.services.retrieval_service import (
    EmptyCollectionError,
    RetrievedChunk,
    RetrievalError,
)
from backend.app.services.text_processing import SourceLocation


class FakeIngestionService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[Path, str, str | None]] = []

    def ingest_document(
        self,
        path: Path,
        source_category: str,
        source_filename: str | None = None,
    ) -> IngestionSummary:
        self.calls.append((path, source_category, source_filename))
        assert path.exists()
        if self.error is not None:
            raise self.error
        return IngestionSummary(
            filename=path.name,
            file_type=path.suffix.lstrip("."),
            source_category=source_category,
            extracted_segment_count=2,
            generated_chunk_count=3,
            stored_chunk_count=3,
            collection_name=source_category,
            status="completed",
        )


class FakeRetrievalService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def retrieve_policy(self, question: str) -> list[RetrievedChunk]:
        self.calls.append((question, "official_srm_ap"))
        if self.error is not None:
            raise self.error
        return [make_chunk("official_srm_ap")]

    def retrieve(
        self,
        question: str,
        collection_name: str,
    ) -> list[RetrievedChunk]:
        self.calls.append((question, collection_name))
        if self.error is not None:
            raise self.error
        return [make_chunk(collection_name)]


class FakeAnswerService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = []
        self.general_calls = []
        self.capture_diagnostics_calls = []
        self.diagnostic_fallback = False

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        conversation_history=(),
        *,
        capture_diagnostics: bool = False,
    ) -> AnswerResult:
        self.calls.append((question, retrieved_chunks))
        self.capture_diagnostics_calls.append(capture_diagnostics)
        if self.error is not None:
            raise self.error
        chunk = retrieved_chunks[0]
        answer = "Answer grounded in the selected documents."
        marker_indices = () if self.diagnostic_fallback else (1,)
        diagnostics = (
            AnswerDiagnosticTrace(
                retrieved_chunk_count=len(retrieved_chunks),
                excluded_chunk_count=0,
                included_chunks=tuple(retrieved_chunks),
                messages=(
                    {"role": "system", "content": "Use the supplied evidence."},
                    {
                        "role": "user",
                        "content": f"Question:\n{question}\n\nEvidence text.",
                    },
                ),
                raw_completion=(
                    answer
                    if self.diagnostic_fallback
                    else f"{answer} [[1]]"
                ),
                final_answer=answer,
                citation_validation=CitationValidationOutcome(
                    marker_indices=marker_indices,
                    invalid_marker_indices=(),
                    selected_chunk_indices=(1,),
                    fallback_used=self.diagnostic_fallback,
                    status=(
                        "unmarked_fallback"
                        if self.diagnostic_fallback
                        else "valid_markers"
                    ),
                ),
            )
            if capture_diagnostics
            else None
        )
        return AnswerResult(
            answer=answer,
            citations=(
                SourceCitation(
                    filename=chunk.filename,
                    page_number=2,
                    paragraph_number=None,
                    source_category=chunk.source_category,
                    collection_name=chunk.source_category,
                ),
            ),
            source_category=chunk.source_category,
            collection_name=chunk.source_category,
            diagnostics=diagnostics,
        )

    def generate_general_answer(
        self,
        question: str,
        conversation_history=(),
        *,
        conversational: bool = False,
    ) -> AnswerResult:
        self.general_calls.append((question, conversation_history, conversational))
        if self.error is not None:
            raise self.error
        return AnswerResult(
            answer="A general response.",
            citations=(),
            source_category=None,
            collection_name=None,
        )


def make_chunk(source_category: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        text="Evidence text.",
        filename="guide.pdf",
        file_type="pdf",
        chunk_index=1,
        source_locations=(SourceLocation(page_number=2),),
        similarity=0.9,
        distance=0.1,
        source_category=source_category,
    )


@pytest.fixture
def api_services():
    app = FastAPI()
    app.include_router(router)
    ingestion = FakeIngestionService()
    retrieval = FakeRetrievalService()
    answer = FakeAnswerService()
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    app.dependency_overrides[get_retrieval_service] = lambda: retrieval
    app.dependency_overrides[get_answer_service] = lambda: answer
    with TestClient(app) as client:
        yield client, ingestion, retrieval, answer


def test_health_endpoint(api_services) -> None:
    client, *_ = api_services

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_main_application_registers_api_router() -> None:
    from backend.app.main import app

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@pytest.mark.parametrize(
    ("filename", "content", "source_category", "file_type"),
    [
        ("policy.pdf", b"%PDF sample", "official_srm_ap", "pdf"),
        (
            "Hostel+Booking-+Withdrawal and Refund Policy.pdf",
            b"%PDF sample",
            "official_vit_ap",
            "pdf",
        ),
        ("guide.docx", b"PK sample", "supplementary_testing", "docx"),
    ],
)
def test_upload_accepts_pdf_and_docx(
    api_services,
    filename: str,
    content: bytes,
    source_category: str,
    file_type: str,
) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": (filename, content)},
        data={"source_category": source_category},
    )

    assert response.status_code == 200
    assert response.json()["file_type"] == file_type
    assert response.json()["source_category"] == source_category
    assert response.json()["collection_name"] == source_category
    assert ingestion.calls[0][1] == source_category
    assert not ingestion.calls[0][0].exists()
    if source_category == "official_vit_ap":
        assert ingestion.calls[0][2] == filename
        assert response.json()["filename"] == (
            "Hostel_Booking-_Withdrawal_and_Refund_Policy.pdf"
        )


def test_upload_filename_path_is_sanitized_and_not_returned_as_path(api_services) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("..\\..\\secret.pdf", b"PDF data")},
        data={"source_category": "official_srm_ap"},
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "secret.pdf"
    assert ".." not in response.json()["filename"]
    assert str(ingestion.calls[0][0].resolve()) not in response.text


def test_upload_rejects_invalid_file_type(api_services) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Text")},
        data={"source_category": "official_srm_ap"},
    )

    assert response.status_code == 415
    assert ingestion.calls == []


def test_upload_rejects_empty_file(api_services) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("empty.pdf", b"")},
        data={"source_category": "official_srm_ap"},
    )

    assert response.status_code == 400
    assert ingestion.calls == []


def test_upload_requires_source_category(api_services) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", b"PDF data")},
    )

    assert response.status_code == 422
    assert ingestion.calls == []


def test_upload_rejects_invalid_source_category(api_services) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", b"PDF data")},
        data={"source_category": "official"},
    )

    assert response.status_code == 422
    assert ingestion.calls == []


def test_chat_query_routes_vit_requests_only_to_vit_retrieval(api_services) -> None:
    client, _, retrieval, answer = api_services
    question = "Explain a policy detail without naming the institution."

    response = client.post(
        "/chat/query",
        json={
            "question": question,
            "source_category": "official_vit_ap",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["response_type"] == "Official VIT AP document answer"
    assert body["source_category"] == "official_vit_ap"
    assert body["collection_name"] == "official_vit_ap"
    assert body["citations"][0]["source_category"] == "official_vit_ap"
    assert retrieval.calls == [(question, "official_vit_ap")]
    assert answer.general_calls == []


def test_empty_vit_collection_does_not_fall_back_to_another_source(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services
    retrieval.error = EmptyCollectionError(
        "The official VIT AP collection is empty."
    )

    response = client.post(
        "/chat/query",
        json={
            "question": "What does this document say?",
            "source_category": "official_vit_ap",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert "official VIT AP document collection is empty" in body["answer"]
    assert body["citations"] == []
    assert body["source_category"] == "official_vit_ap"
    assert body["response_type"] == "Official VIT AP document answer"
    assert retrieval.calls == [
        ("What does this document say?", "official_vit_ap")
    ]
    assert answer.calls == []
    assert answer.general_calls == []


def test_vit_retrieval_failure_is_not_replaced_by_general_answer(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services
    retrieval.error = RetrievalError("Vector search failed.")

    response = client.post(
        "/chat/query",
        json={
            "question": "What does this document say?",
            "source_category": "official_vit_ap",
        },
    )

    assert response.status_code == 503
    assert retrieval.calls == [
        ("What does this document say?", "official_vit_ap")
    ]
    assert answer.calls == []
    assert answer.general_calls == []


def test_upload_rejects_file_over_size_limit(api_services) -> None:
    client, ingestion, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("large.pdf", b"x" * (10 * 1024 * 1024 + 1))},
        data={"source_category": "official_srm_ap"},
    )

    assert response.status_code == 413
    assert ingestion.calls == []


def test_successful_ingestion_response_has_summary_without_local_path(api_services) -> None:
    client, *_ = api_services

    response = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", b"PDF data")},
        data={"source_category": "official_srm_ap"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "filename": "policy.pdf",
        "file_type": "pdf",
        "source_category": "official_srm_ap",
        "extracted_segment_count": 2,
        "generated_chunk_count": 3,
        "stored_chunk_count": 3,
        "collection_name": "official_srm_ap",
        "status": "completed",
    }
    assert "C:\\" not in response.text
    assert "data/uploads" not in response.text


def test_upload_processing_error_is_safe(api_services) -> None:
    client, ingestion, *_ = api_services
    ingestion.error = RuntimeError("C:\\private\\secret path and key")

    response = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", b"PDF data")},
        data={"source_category": "official_srm_ap"},
    )

    assert response.status_code == 422
    assert "secret" not in response.text
    assert "C:\\" not in response.text


def test_successful_chat_query_returns_citations(api_services) -> None:
    client, _, retrieval, answer = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": "What does the document say?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer grounded in the selected documents."
    assert response.json()["citations"] == [
        {
            "filename": "guide.pdf",
            "page_number": 2,
            "paragraph_number": None,
            "source_category": "official_srm_ap",
            "collection_name": "official_srm_ap",
        }
    ]
    assert response.json()["response_type"] == "Official SRM AP document answer"
    assert retrieval.calls == [
        ("What does the document say?", "official_srm_ap")
    ]
    assert answer.calls


def _configure_diagnostic_dataset(monkeypatch, tmp_path, question: str) -> None:
    dataset_path = tmp_path / "srm_ap_questions_50.csv"
    with dataset_path.open("w", encoding="utf-8", newline="") as dataset_file:
        writer = csv.DictWriter(dataset_file, fieldnames=["question_id", "question"])
        writer.writeheader()
        writer.writerow({"question_id": "SRM013", "question": question})
    monkeypatch.setattr(routes_module, "BENCHMARK_DATASET_PATH", dataset_path)
    monkeypatch.setattr(
        routes_module,
        "RAG_DIAGNOSTICS_DIRECTORY",
        tmp_path / "diagnostics",
    )


def test_chat_query_openapi_exposes_diagnostic_query_parameters(api_services) -> None:
    client, *_ = api_services

    response = client.get("/openapi.json")

    assert response.status_code == 200
    operation = response.json()["paths"]["/chat/query"]["post"]
    parameters = {
        parameter["name"]: parameter
        for parameter in operation["parameters"]
    }
    assert parameters["diagnostics_enabled"]["in"] == "query"
    assert parameters["diagnostic_question_id"]["in"] == "query"
    enabled_schema = parameters["diagnostics_enabled"]["schema"]
    question_id_schema = parameters["diagnostic_question_id"]["schema"]
    if "default" in enabled_schema:
        assert enabled_schema["default"] is False
    if "default" in question_id_schema:
        assert question_id_schema["default"] is None


def test_diagnostics_are_disabled_by_default(api_services) -> None:
    client, _, _, answer = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": "What does the official SRM AP document say?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert answer.capture_diagnostics_calls == [False]
    assert "diagnostics" not in response.json()


@pytest.mark.parametrize(
    "query",
    [
        "?diagnostics_enabled=true",
        "?diagnostic_question_id=SRM013",
    ],
)
def test_diagnostic_capture_requires_both_opt_ins(api_services, query: str) -> None:
    client, _, retrieval, answer = api_services

    response = client.post(
        f"/chat/query{query}",
        json={
            "question": "What does the official SRM AP document say?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 422
    assert retrieval.calls == []
    assert answer.calls == []


def test_diagnostic_capture_validates_question_id_and_exact_question(
    api_services, monkeypatch, tmp_path
) -> None:
    client, _, retrieval, answer = api_services
    expected_question = "What does the official SRM AP document say?"
    _configure_diagnostic_dataset(monkeypatch, tmp_path, expected_question)

    response = client.post(
        "/chat/query?diagnostics_enabled=true&diagnostic_question_id=SRM013",
        json={
            "question": expected_question + " ",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 422
    assert retrieval.calls == []
    assert answer.calls == []


def test_diagnostic_capture_rejects_question_id_missing_from_dataset(
    api_services, monkeypatch, tmp_path
) -> None:
    client, _, retrieval, answer = api_services
    question = "What does the official SRM AP document say?"
    _configure_diagnostic_dataset(monkeypatch, tmp_path, question)

    response = client.post(
        "/chat/query?diagnostics_enabled=true&diagnostic_question_id=SRM999",
        json={
            "question": question,
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 422
    assert retrieval.calls == []
    assert answer.calls == []


@pytest.mark.parametrize(
    ("source_category", "conversation_history"),
    [
        ("supplementary_testing", []),
        ("official_srm_ap", [{"role": "user", "content": "Earlier question"}]),
    ],
)
def test_diagnostic_capture_rejects_nonofficial_or_historical_requests(
    api_services,
    monkeypatch,
    tmp_path,
    source_category: str,
    conversation_history: list[dict[str, str]],
) -> None:
    client, _, retrieval, answer = api_services
    question = "What does the official SRM AP document say?"
    _configure_diagnostic_dataset(monkeypatch, tmp_path, question)

    response = client.post(
        "/chat/query?diagnostics_enabled=true&diagnostic_question_id=SRM013",
        json={
            "question": question,
            "source_category": source_category,
            "conversation_history": conversation_history,
        },
    )

    assert response.status_code == 422
    assert retrieval.calls == []
    assert answer.calls == []


def test_opted_in_diagnostic_captures_sidecar_without_changing_response(
    api_services, monkeypatch, tmp_path
) -> None:
    client, _, _, answer = api_services
    question = "What does the official SRM AP document say?"
    _configure_diagnostic_dataset(monkeypatch, tmp_path, question)

    response = client.post(
        "/chat/query?diagnostics_enabled=true&diagnostic_question_id=SRM013",
        json={
            "question": question,
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Answer grounded in the selected documents.",
        "citations": [
            {
                "filename": "guide.pdf",
                "page_number": 2,
                "paragraph_number": None,
                "source_category": "official_srm_ap",
                "collection_name": "official_srm_ap",
            }
        ],
        "source_category": "official_srm_ap",
        "collection_name": "official_srm_ap",
        "response_type": "Official SRM AP document answer",
    }
    assert answer.capture_diagnostics_calls == [True]
    diagnostic_files = list(
        routes_module.RAG_DIAGNOSTICS_DIRECTORY.glob("*.jsonl")
    )
    assert len(diagnostic_files) == 1
    records = [
        json.loads(line)
        for line in diagnostic_files[0].read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["question_id"] == "SRM013"
    assert record["retrieval_status"] == "completed"
    assert [chunk["text"] for chunk in record["final_chunks"]] == ["Evidence text."]
    assert record["final_model_messages"][1]["content"].endswith("Evidence text.")
    assert record["raw_completion"].endswith("[[1]]")
    assert record["citation_validation"]["marker_mapping"] == [
        {"marker_index": 1, "chunk_id": "chunk-1", "valid": True}
    ]
    assert record["citation_validation"]["semantic_support"] == "not_evaluated"
    assert len(record["citations"]) == 1


def test_no_match_diagnostic_records_empty_retrieval_without_answer_call(
    api_services, monkeypatch, tmp_path
) -> None:
    client, _, retrieval, answer = api_services
    question = "What does the official SRM AP document say?"
    _configure_diagnostic_dataset(monkeypatch, tmp_path, question)
    retrieval.error = RetrievalError("No matching chunks.")

    response = client.post(
        "/chat/query?diagnostics_enabled=true&diagnostic_question_id=SRM013",
        json={
            "question": question,
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert answer.calls == []
    record = json.loads(
        next(
            routes_module.RAG_DIAGNOSTICS_DIRECTORY.glob("*.jsonl")
        ).read_text(encoding="utf-8")
    )
    assert record["retrieval_status"] == "no_matching_chunks"
    assert record["final_chunks"] == []
    assert record["final_model_messages"] == []
    assert record["citation_validation"]["status"] == "not_run"


def test_diagnostic_sidecar_records_unmarked_citation_fallback(
    api_services, monkeypatch, tmp_path
) -> None:
    client, _, _, answer = api_services
    question = "What does the official SRM AP document say?"
    _configure_diagnostic_dataset(monkeypatch, tmp_path, question)
    answer.diagnostic_fallback = True

    response = client.post(
        "/chat/query?diagnostics_enabled=true&diagnostic_question_id=SRM013",
        json={
            "question": question,
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    record = json.loads(
        next(
            routes_module.RAG_DIAGNOSTICS_DIRECTORY.glob("*.jsonl")
        ).read_text(encoding="utf-8")
    )
    validation = record["citation_validation"]
    assert validation["status"] == "unmarked_fallback"
    assert validation["marker_indices"] == []
    assert validation["fallback_used"] is True
    assert validation["selected_chunk_indices"] == [1]
    assert validation["selected_chunk_ids"] == ["chunk-1"]
    assert validation["marker_mapping"] == []


def test_diagnostic_sidecar_uses_exclusive_creation(
    monkeypatch, tmp_path
) -> None:
    existing_path = tmp_path / "existing.jsonl"
    existing_path.write_text("existing record\n", encoding="utf-8")
    monkeypatch.setattr(
        routes_module,
        "_diagnostic_output_path",
        lambda question_id: existing_path,
    )

    with pytest.raises(HTTPException) as error:
        routes_module._write_diagnostic_record(
            existing_path,
            {"question_id": "SRM013"},
        )

    assert error.value.status_code == 409
    assert existing_path.read_text(encoding="utf-8") == "existing record\n"


def test_chat_query_exposes_additive_huggingface_provenance(api_services) -> None:
    client, _, _, answer = api_services
    repository_url = "https://huggingface.co/datasets/tootooba/SMU_FAQDataset"
    answer.generate_answer = lambda question, chunks, conversation_history=(): AnswerResult(
        answer="Supplementary answer.",
        citations=(
            SourceCitation(
                filename="faq_data_cleaned.csv",
                page_number=None,
                paragraph_number=None,
                source_category="supplementary_testing",
                collection_name="supplementary_testing",
                row_number=2,
                dataset_owner="tootooba",
                dataset_name="SMU_FAQDataset",
                source_filename="smu_faq_dataset/faq_data_cleaned.csv",
                file_type="csv",
                source_platform="huggingface",
                repository_url=repository_url,
                institution="Saint Mary's University, Canada",
            ),
        ),
        source_category="supplementary_testing",
        collection_name="supplementary_testing",
    )

    response = client.post(
        "/chat/query",
        json={
            "question": "What is in this supplementary testing document?",
            "source_category": "supplementary_testing",
        },
    )

    assert response.status_code == 200
    citation = response.json()["citations"][0]
    assert citation["dataset_owner"] == "tootooba"
    assert citation["dataset_name"] == "SMU_FAQDataset"
    assert citation["source_platform"] == "huggingface"
    assert citation["repository_url"] == repository_url
    assert citation["institution"] == "Saint Mary's University, Canada"
    assert citation["row_number"] == 2
    assert citation["source_category"] == "supplementary_testing"


def test_official_policy_query_uses_only_official_collection(api_services) -> None:
    client, _, retrieval, _ = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": "What is the official tuition policy?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert retrieval.calls == [
        ("What is the official tuition policy?", "official_srm_ap")
    ]


def test_official_question_without_classifier_keywords_uses_rag_and_citations(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services
    question = "What minimum Class X aggregate is required for B.Tech. eligibility?"

    response = client.post(
        "/chat/query",
        json={
            "question": question,
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Answer grounded in the selected documents."
    assert body["response_type"] == "Official SRM AP document answer"
    assert body["source_category"] == "official_srm_ap"
    assert body["collection_name"] == "official_srm_ap"
    assert body["citations"][0]["filename"] == "guide.pdf"
    assert body["citations"][0]["page_number"] == 2
    assert retrieval.calls == [(question, "official_srm_ap")]
    assert answer.calls
    assert answer.general_calls == []


def test_official_programme_question_routes_and_returns_citations(api_services) -> None:
    client, _, retrieval, _ = api_services
    question = "What programmes are offered for the 2026–2027 academic year?"
    history = [
        {
            "role": "assistant",
            "content": "Welcome! Ask about information in the selected documents.",
            "response_type": "General conversation",
        }
    ]

    response = client.post(
        "/chat/query",
        json={
            "question": question,
            "source_category": "official_srm_ap",
            "conversation_history": history,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["response_type"] == "Official SRM AP document answer"
    assert body["source_category"] == "official_srm_ap"
    assert body["collection_name"] == "official_srm_ap"
    assert body["citations"][0]["filename"] == "guide.pdf"
    assert body["citations"][0]["source_category"] == "official_srm_ap"
    assert retrieval.calls == [(question, "official_srm_ap")]


def test_supplementary_query_selects_only_supplementary_collection(api_services) -> None:
    client, _, retrieval, answer = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": "What is in this testing document?",
            "source_category": "supplementary_testing",
        },
    )

    assert response.status_code == 200
    assert retrieval.calls == [
        ("What is in this testing document?", "supplementary_testing")
    ]
    assert response.json()["response_type"] == "Supplementary document answer"
    assert response.json()["citations"][0]["source_category"] == "supplementary_testing"
    assert answer.general_calls == []


@pytest.mark.parametrize(
    "question",
    [
        "academic calendar",
        "What is the SMU Academic Calendar?",
        "How do students arrange a campus tour?",
        "What are the admission requirements at Saint Mary's University?",
    ],
)
def test_supplementary_institutional_questions_retrieve_only_supplementary(
    api_services,
    question: str,
) -> None:
    client, _, retrieval, _ = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": question,
            "source_category": "supplementary_testing",
        },
    )

    assert response.status_code == 200
    assert response.json()["response_type"] == "Supplementary document answer"
    assert response.json()["source_category"] == "supplementary_testing"
    assert retrieval.calls == [(question, "supplementary_testing")]


def test_misspelled_calendar_label_uses_answer_source_not_intent_label(
    api_services,
    monkeypatch,
) -> None:
    client, _, retrieval, _ = api_services
    from backend.app.api import routes

    monkeypatch.setattr(
        routes,
        "classify_message",
        lambda *args, **kwargs: "Official SRM AP document answer",
    )

    response = client.post(
        "/chat/query",
        json={
            "question": "academic calender",
            "source_category": "supplementary_testing",
        },
    )

    assert response.status_code == 200
    assert response.json()["response_type"] == "Supplementary document answer"
    assert response.json()["source_category"] == "supplementary_testing"
    assert retrieval.calls == [("academic calendar", "supplementary_testing")]


@pytest.mark.parametrize(
    ("selected_category", "returned_category"),
    [
        ("official_srm_ap", "supplementary_testing"),
        ("supplementary_testing", "official_srm_ap"),
    ],
)
def test_chat_rejects_chunks_from_another_collection(
    api_services,
    selected_category: str,
    returned_category: str,
) -> None:
    client, _, retrieval, answer = api_services
    retrieval.retrieve_policy = lambda question: [make_chunk(returned_category)]
    retrieval.retrieve = lambda question, collection_name: [
        make_chunk(returned_category)
    ]

    response = client.post(
        "/chat/query",
        json={
            "question": (
                "What are the official SRM AP fees?"
                if selected_category == "official_srm_ap"
                else "What is in this supplementary testing document?"
            ),
            "source_category": selected_category,
        },
    )

    assert response.status_code == 503
    assert "outside the selected collection" in response.json()["detail"]
    assert answer.calls == []


def test_chat_rejects_empty_question(api_services) -> None:
    client, _, retrieval, answer = api_services

    response = client.post(
        "/chat/query",
        json={"question": "  ", "source_category": "official_srm_ap"},
    )

    assert response.status_code == 422
    assert retrieval.calls == []
    assert answer.calls == []


def test_chat_rejects_invalid_source_category(api_services) -> None:
    client, _, retrieval, _ = api_services

    response = client.post(
        "/chat/query",
        json={"question": "Question?", "source_category": "both"},
    )

    assert response.status_code == 422
    assert retrieval.calls == []


def test_retrieval_failure_returns_safe_error(api_services) -> None:
    client, _, retrieval, _ = api_services
    retrieval.error = RetrievalError("database path C:\\private\\secret")

    response = client.post(
        "/chat/query",
        json={
            "question": "What are the official SRM AP fees?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 503
    assert "secret" not in response.text
    assert "C:\\" not in response.text


def test_answer_failure_returns_safe_error(api_services) -> None:
    client, _, _, answer = api_services
    answer.error = AnswerGenerationError("private API key detail")

    response = client.post(
        "/chat/query",
        json={
            "question": "What are the official SRM AP fees?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Answer generation is temporarily unavailable."
    }
    assert "private API key detail" not in response.text
    assert "GROQ_API_KEY" not in response.text


def test_greeting_uses_general_conversation_without_retrieval(api_services) -> None:
    client, _, retrieval, answer = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": "Good morning!",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "A general response."
    assert response.json()["citations"] == []
    assert response.json()["source_category"] is None
    assert response.json()["response_type"] == "General conversation"
    assert retrieval.calls == []
    assert answer.general_calls == [("Good morning!", [], True)]


def test_general_educational_question_uses_general_ai_without_citations(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services

    response = client.post(
        "/chat/query",
        json={
            "question": "Explain Python functions.",
            "source_category": "supplementary_testing",
        },
    )

    assert response.status_code == 200
    assert response.json()["citations"] == []
    assert response.json()["response_type"] == "General AI answer"
    assert retrieval.calls == []
    assert answer.general_calls[0][2] is False


def test_general_follow_up_passes_conversation_context(api_services) -> None:
    client, _, retrieval, answer = api_services
    history = [
        {"role": "user", "content": "What is a Python function?"},
        {
            "role": "assistant",
            "content": "A function is a reusable block of code.",
            "response_type": "General AI answer",
        },
    ]

    response = client.post(
        "/chat/query",
        json={
            "question": "Why is it useful?",
            "source_category": "supplementary_testing",
            "conversation_history": history,
        },
    )

    assert response.status_code == 200
    assert response.json()["response_type"] == "General AI answer"
    assert answer.general_calls[0][1] == history
    assert retrieval.calls == []


def test_official_follow_up_retrieves_only_selected_official_collection(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services
    history = [
        {
            "role": "assistant",
            "content": "An academic calendar lists important dates.",
            "response_type": "Official SRM AP document answer",
        }
    ]

    response = client.post(
        "/chat/query",
        json={
            "question": "Why is it important?",
            "source_category": "official_srm_ap",
            "conversation_history": history,
        },
    )

    assert response.status_code == 200
    assert retrieval.calls == [("Why is it important?", "official_srm_ap")]
    assert answer.calls[0][0] == "Why is it important?"


def test_supplementary_follow_up_retrieves_only_selected_supplementary_collection(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services
    history = [
        {"role": "user", "content": "What is the SMU Academic Calendar?"},
        {
            "role": "assistant",
            "content": "The calendar lists important academic dates.",
            "response_type": "Supplementary document answer",
        },
    ]

    response = client.post(
        "/chat/query",
        json={
            "question": "Why do students need it?",
            "source_category": "supplementary_testing",
            "conversation_history": history,
        },
    )

    assert response.status_code == 200
    assert response.json()["response_type"] == "Supplementary document answer"
    assert retrieval.calls == [
        ("Why do students need it?", "supplementary_testing")
    ]
    assert answer.calls[0][0] == "Why do students need it?"

def test_official_no_match_returns_insufficient_evidence_without_fallback(
    api_services,
) -> None:
    client, _, retrieval, answer = api_services
    retrieval.error = RetrievalError(
        "No matching chunks found in the 'official_srm_ap' collection."
    )

    response = client.post(
        "/chat/query",
        json={
            "question": "What are the official SRM AP fees?",
            "source_category": "official_srm_ap",
        },
    )

    assert response.status_code == 200
    assert "available official SRM AP documents" in response.json()["answer"]
    assert "do not provide enough information" in response.json()["answer"]
    assert response.json()["citations"] == []
    assert response.json()["response_type"] == "Official SRM AP document answer"
    assert retrieval.calls == [("What are the official SRM AP fees?", "official_srm_ap")]
    assert answer.general_calls == []


def test_supplementary_no_match_stays_in_supplementary_collection(api_services) -> None:
    client, _, retrieval, answer = api_services
    retrieval.error = RetrievalError(
        "No matching chunks found in the 'supplementary_testing' collection."
    )

    response = client.post(
        "/chat/query",
        json={
            "question": "What is in this supplementary testing document?",
            "source_category": "supplementary_testing",
        },
    )

    assert response.status_code == 200
    assert retrieval.calls == [
        (
            "What is in this supplementary testing document?",
            "supplementary_testing",
        )
    ]
    assert response.json()["source_category"] == "supplementary_testing"
    assert response.json()["response_type"] == "Supplementary document answer"
    assert answer.general_calls == []


def test_chat_history_is_bounded() -> None:
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post(
            "/chat/query",
            json={
                "question": "Hi",
                "source_category": "official_srm_ap",
                "conversation_history": [
                    {"role": "user", "content": f"message {index}"}
                    for index in range(21)
                ],
            },
        )

    assert response.status_code == 422


def test_upload_rejects_duplicate_filename_without_overwriting(api_services) -> None:
    client, ingestion, *_ = api_services

    first = client.post(
        "/documents/upload",
        files={"file": ("same.pdf", b"first")},
        data={"source_category": "official_srm_ap"},
    )
    second = client.post(
        "/documents/upload",
        files={"file": ("same.pdf", b"second")},
        data={"source_category": "official_srm_ap"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(ingestion.calls) == 2
