"""HTTP routes for document ingestion, chatbot queries, and health checks."""

import csv
import json
import re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from pydantic import ValidationError

from backend.app.schemas.api_schemas import (
    ChatQueryRequest,
    ChatQueryResponse,
    IngestionSourceCategory,
    IngestionSummaryResponse,
    SourceCitationResponse,
)
from backend.app.services.conversation_router import (
    GENERAL_AI_ANSWER,
    GENERAL_CONVERSATION,
    OFFICIAL_DOCUMENT_ANSWER,
    OFFICIAL_VIT_DOCUMENT_ANSWER,
    SUPPLEMENTARY_DOCUMENT_ANSWER,
    classify_message,
    normalize_question,
)
from backend.app.services.answer_service import (
    AnswerGenerationError,
    AnswerResult,
    AnswerService,
)
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.ingestion_service import IngestionService
from backend.app.services.retrieval_service import (
    EmptyCollectionError,
    RetrievalError,
    RetrievalService,
)
from backend.app.services.vector_store import VectorStore

router = APIRouter()
MAX_UPLOAD_SIZE = 10 * 1024 * 1024
UPLOAD_DIRECTORY = Path("data/uploads")
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_DATASET_PATH = (
    PROJECT_ROOT / "benchmark" / "dataset" / "srm_ap_questions_50.csv"
)
RAG_DIAGNOSTICS_DIRECTORY = PROJECT_ROOT / "benchmark" / "results" / "diagnostics"


def _initialize_services(request: Request) -> None:
    """Create one shared embedding service and vector store per application."""
    if getattr(request.app.state, "rag_services_initialized", False):
        return

    embedding_service = EmbeddingService()
    vector_store = VectorStore(embedding_service=embedding_service)
    request.app.state.embedding_service = embedding_service
    request.app.state.vector_store = vector_store
    request.app.state.ingestion_service = IngestionService(
        vector_store=vector_store,
        embedding_service=embedding_service,
    )
    request.app.state.retrieval_service = RetrievalService(vector_store)
    request.app.state.answer_service = AnswerService()
    request.app.state.rag_services_initialized = True


def get_ingestion_service(request: Request) -> IngestionService:
    _initialize_services(request)
    return request.app.state.ingestion_service


def get_retrieval_service(request: Request) -> RetrievalService:
    _initialize_services(request)
    return request.app.state.retrieval_service


def get_answer_service(request: Request) -> AnswerService:
    _initialize_services(request)
    return request.app.state.answer_service


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return a lightweight backend liveness status."""
    return {"status": "healthy"}


@router.post(
    "/documents/upload",
    response_model=IngestionSummaryResponse,
)
def upload_document(
    file: Annotated[UploadFile, File(...)],
    source_category: Annotated[IngestionSourceCategory, Form(...)],
    ingestion_service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> IngestionSummaryResponse:
    """Save and ingest one PDF/DOCX upload into an explicitly selected collection."""
    original_basename = _upload_basename(file.filename)
    safe_filename = _safe_upload_filename(file.filename)
    extension = Path(safe_filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Only PDF and DOCX documents are supported.",
        )

    upload_root = UPLOAD_DIRECTORY.resolve()
    try:
        upload_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise HTTPException(status_code=500, detail="Unable to prepare upload storage.")

    saved_path = upload_root / safe_filename
    if saved_path.resolve().parent != upload_root:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")

    created = False
    try:
        try:
            with saved_path.open("xb") as destination:
                created = True
                total_size = 0
                while True:
                    content = file.file.read(64 * 1024)
                    if not content:
                        break
                    total_size += len(content)
                    if total_size > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded document exceeds the 10 MB size limit.",
                        )
                    destination.write(content)
                if total_size == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded document is empty.",
                    )
        except FileExistsError:
            raise HTTPException(
                status_code=409,
                detail="A file with this sanitized filename is already being processed.",
            )
        except HTTPException:
            raise
        except OSError:
            raise HTTPException(
                status_code=500,
                detail="Unable to save uploaded document.",
            )

        try:
            if source_category == "official_vit_ap":
                summary = ingestion_service.ingest_document(
                    saved_path,
                    source_category=source_category,
                    source_filename=original_basename,
                )
            else:
                summary = ingestion_service.ingest_document(
                    saved_path,
                    source_category=source_category,
                )
        except Exception:
            raise HTTPException(
                status_code=422,
                detail="Document ingestion failed. Check that the file is valid and readable.",
            )
        return IngestionSummaryResponse(
            filename=summary.filename,
            file_type=summary.file_type,
            source_category=summary.source_category,
            extracted_segment_count=summary.extracted_segment_count,
            generated_chunk_count=summary.generated_chunk_count,
            stored_chunk_count=summary.stored_chunk_count,
            collection_name=summary.collection_name,
            status=summary.status,
        )
    finally:
        if created:
            try:
                saved_path.unlink(missing_ok=True)
            except OSError:
                raise HTTPException(
                    status_code=500,
                    detail="Document was processed, but temporary upload cleanup failed.",
                )


@router.post(
    "/chat/query",
    response_model=ChatQueryResponse,
    response_model_exclude_unset=True,
)
def query_chatbot(
    payload: ChatQueryRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    answer_service: Annotated[AnswerService, Depends(get_answer_service)],
    diagnostics_enabled: bool = Query(default=False),
    diagnostic_question_id: str | None = Query(default=None),
) -> ChatQueryResponse:
    """Route each chat turn to general conversation, general AI, or one RAG collection."""
    diagnostics_requested = _validate_diagnostic_request(
        payload,
        diagnostics_enabled,
        diagnostic_question_id,
    )
    diagnostic_path = (
        _prepare_diagnostic_output(diagnostic_question_id)
        if diagnostics_requested and diagnostic_question_id is not None
        else None
    )
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    history = [
        turn.model_dump(exclude_none=True)
        for turn in payload.conversation_history
    ]
    response_type = classify_message(
        question,
        history,
        source_category=payload.source_category,
    )
    if diagnostics_requested and response_type in {
        GENERAL_CONVERSATION,
        GENERAL_AI_ANSWER,
    }:
        raise HTTPException(
            status_code=422,
            detail="Diagnostics are available only for official document answers.",
        )
    if response_type in {GENERAL_CONVERSATION, GENERAL_AI_ANSWER}:
        try:
            answer = answer_service.generate_general_answer(
                question,
                history,
                conversational=response_type == GENERAL_CONVERSATION,
            )
        except AnswerGenerationError:
            raise HTTPException(
                status_code=502,
                detail="Answer generation is temporarily unavailable.",
            )
        return ChatQueryResponse(
            answer=answer.answer,
            citations=[],
            source_category=None,
            collection_name=None,
            response_type=response_type,
        )

    collection_name = payload.source_category
    retrieval_question = normalize_question(question)
    try:
        if collection_name == "official_srm_ap":
            retrieved_chunks = retrieval_service.retrieve_policy(retrieval_question)
        else:
            retrieved_chunks = retrieval_service.retrieve(
                retrieval_question,
                collection_name=collection_name,
            )
    except EmptyCollectionError:
        return ChatQueryResponse(
            answer=(
                "The official VIT AP document collection is empty. "
                "Upload official VIT AP documents before asking questions."
            ),
            citations=[],
            source_category=collection_name,
            collection_name=collection_name,
            response_type=response_type,
        )
    except RetrievalError as error:
        if "No matching chunks" in str(error):
            collection_label = {
                "official_srm_ap": "official SRM AP documents",
                "official_vit_ap": "official VIT AP documents",
                "supplementary_testing": "supplementary/testing documents",
            }[collection_name]
            response = ChatQueryResponse(
                answer=(
                    f"The available {collection_label} do not provide enough "
                    "information to answer this question."
                ),
                citations=[],
                source_category=collection_name,
                collection_name=collection_name,
                response_type=response_type,
            )
            if diagnostics_requested and diagnostic_path is not None:
                _write_diagnostic_record(
                    diagnostic_path,
                    _diagnostic_record(
                        diagnostic_question_id,
                        question,
                        "no_matching_chunks",
                        final_answer=response.answer,
                    ),
                )
            return response
        if diagnostics_requested and diagnostic_path is not None:
            _write_diagnostic_record(
                diagnostic_path,
                _diagnostic_record(
                    diagnostic_question_id,
                    question,
                    "retrieval_failed",
                ),
            )
        raise HTTPException(
            status_code=503,
            detail="Document retrieval is temporarily unavailable.",
        )
    if any(chunk.source_category != collection_name for chunk in retrieved_chunks):
        raise HTTPException(
            status_code=503,
            detail="Document retrieval returned a source outside the selected collection.",
        )

    try:
        if diagnostics_requested:
            answer = answer_service.generate_answer(
                question,
                retrieved_chunks,
                conversation_history=history,
                capture_diagnostics=True,
            )
        else:
            answer = answer_service.generate_answer(
                question,
                retrieved_chunks,
                conversation_history=history,
            )
    except AnswerGenerationError:
        if diagnostics_requested and diagnostic_path is not None:
            _write_diagnostic_record(
                diagnostic_path,
                _diagnostic_record(
                    diagnostic_question_id,
                    question,
                    "answer_generation_failed",
                ),
            )
        raise HTTPException(
            status_code=502,
            detail="Answer generation is temporarily unavailable.",
        )
    if (
        answer.source_category != collection_name
        or answer.collection_name != collection_name
    ):
        raise HTTPException(
            status_code=502,
            detail="Answer generation returned a source outside the selected collection.",
        )
    if answer.source_category == "official_srm_ap":
        response_type = OFFICIAL_DOCUMENT_ANSWER
    elif answer.source_category == "official_vit_ap":
        response_type = OFFICIAL_VIT_DOCUMENT_ANSWER
    else:
        response_type = SUPPLEMENTARY_DOCUMENT_ANSWER

    try:
        citations = []
        for citation in answer.citations:
            citation_data = {
                "filename": citation.filename,
                "page_number": citation.page_number,
                "paragraph_number": citation.paragraph_number,
                "source_category": citation.source_category,
                "collection_name": citation.collection_name,
            }
            for field_name in (
                "line_number",
                "row_number",
                "record_number",
                "json_path",
                "section",
                "dataset_owner",
                "dataset_name",
                "source_filename",
                "file_type",
                "source_platform",
                "repository_url",
                "institution",
            ):
                value = getattr(citation, field_name, None)
                if value is not None:
                    citation_data[field_name] = value
            citations.append(SourceCitationResponse(**citation_data))
        response = ChatQueryResponse(
            answer=answer.answer,
            citations=citations,
            source_category=answer.source_category,
            collection_name=answer.collection_name,
            response_type=response_type,
        )
        if diagnostics_requested and diagnostic_path is not None:
            if answer.diagnostics is None:
                raise HTTPException(
                    status_code=502,
                    detail="Answer service did not return the requested diagnostics.",
                )
            _write_diagnostic_record(
                diagnostic_path,
                _diagnostic_record(
                    diagnostic_question_id,
                    question,
                    "completed",
                    answer=answer,
                ),
            )
        return response
    except (AttributeError, TypeError, ValidationError):
        raise HTTPException(
            status_code=502,
            detail="Answer service returned an invalid response.",
        )


def _validate_diagnostic_request(
    payload: ChatQueryRequest,
    diagnostics_enabled: bool,
    diagnostic_question_id: str | None,
) -> bool:
    has_question_id = diagnostic_question_id is not None
    if not diagnostics_enabled and not has_question_id:
        return False
    if not diagnostics_enabled or not has_question_id:
        raise HTTPException(
            status_code=422,
            detail="Diagnostics require both opt-in and a question ID.",
        )
    if payload.source_category != "official_srm_ap":
        raise HTTPException(
            status_code=422,
            detail="Diagnostics are restricted to official SRM AP questions.",
        )
    if payload.conversation_history:
        raise HTTPException(
            status_code=422,
            detail="Diagnostics require empty conversation history.",
        )
    if not re.fullmatch(r"SRM\d{3}", diagnostic_question_id):
        raise HTTPException(status_code=422, detail="Invalid diagnostic question ID.")

    try:
        with BENCHMARK_DATASET_PATH.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as dataset_file:
            matching_questions = [
                row.get("question", "")
                for row in csv.DictReader(dataset_file)
                if row.get("question_id") == diagnostic_question_id
            ]
    except (OSError, UnicodeError, csv.Error):
        raise HTTPException(
            status_code=500,
            detail="Unable to validate the diagnostic question against the benchmark.",
        )

    if len(matching_questions) != 1:
        raise HTTPException(
            status_code=422,
            detail="Diagnostic question ID must match exactly one benchmark row.",
        )
    if payload.question != matching_questions[0]:
        raise HTTPException(
            status_code=422,
            detail="Submitted question does not match the selected benchmark row.",
        )
    return True


def _diagnostic_output_path(question_id: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return RAG_DIAGNOSTICS_DIRECTORY / f"srm_ap_{question_id}_{timestamp}.jsonl"


def _prepare_diagnostic_output(question_id: str) -> Path:
    try:
        RAG_DIAGNOSTICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to prepare diagnostic storage.",
        )
    output_path = _diagnostic_output_path(question_id)
    if output_path.exists():
        raise HTTPException(
            status_code=409,
            detail="Diagnostic output already exists.",
        )
    return output_path


def _write_diagnostic_record(output_path: Path, record: dict) -> None:
    serialized_record = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    try:
        with output_path.open("x", encoding="utf-8", newline="\n") as output_file:
            output_file.write(serialized_record)
            output_file.write("\n")
    except FileExistsError:
        raise HTTPException(
            status_code=409,
            detail="Diagnostic output already exists.",
        )
    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to write diagnostic output.",
        )


def _diagnostic_record(
    question_id: str | None,
    question: str,
    retrieval_status: str,
    *,
    answer: AnswerResult | None = None,
    final_answer: str | None = None,
) -> dict:
    record = {
        "question_id": question_id,
        "question": question,
        "source_category": "official_srm_ap",
        "retrieval_status": retrieval_status,
        "final_chunks": [],
        "final_model_messages": [],
        "raw_completion": None,
        "final_answer": final_answer,
        "citation_validation": {
            "status": "not_run",
            "marker_indices": [],
            "invalid_marker_indices": [],
            "selected_chunk_indices": [],
            "selected_chunk_ids": [],
            "marker_mapping": [],
            "fallback_used": False,
            "semantic_support": "not_evaluated",
        },
        "citations": [],
    }
    if answer is None:
        return record

    trace = answer.diagnostics
    included_chunks = trace.included_chunks
    validation = trace.citation_validation
    selected_chunk_ids = [
        included_chunks[index - 1].chunk_id
        for index in validation.selected_chunk_indices
    ]
    marker_mapping = [
        {
            "marker_index": marker_index,
            "chunk_id": (
                included_chunks[marker_index - 1].chunk_id
                if 1 <= marker_index <= len(included_chunks)
                else None
            ),
            "valid": 1 <= marker_index <= len(included_chunks),
        }
        for marker_index in validation.marker_indices
    ]
    record.update(
        {
            "retrieved_chunk_count": trace.retrieved_chunk_count,
            "included_chunk_count": len(included_chunks),
            "excluded_chunk_count": trace.excluded_chunk_count,
            "final_chunks": [asdict(chunk) for chunk in included_chunks],
            "final_model_messages": list(trace.messages),
            "raw_completion": trace.raw_completion,
            "final_answer": trace.final_answer,
            "citation_validation": {
                "status": validation.status,
                "marker_indices": list(validation.marker_indices),
                "invalid_marker_indices": list(validation.invalid_marker_indices),
                "selected_chunk_indices": list(
                    validation.selected_chunk_indices
                ),
                "selected_chunk_ids": selected_chunk_ids,
                "marker_mapping": marker_mapping,
                "fallback_used": validation.fallback_used,
                "semantic_support": "not_evaluated",
            },
            "citations": [asdict(citation) for citation in answer.citations],
        }
    )
    return record


def _safe_upload_filename(filename: str | None) -> str:
    """Keep only a conservative basename and reject names with no useful stem."""
    basename = _upload_basename(filename)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", basename).strip(" .")
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    return safe_name


def _upload_basename(filename: str | None) -> str:
    """Return the uploaded basename without retaining any client-supplied path."""
    if not filename:
        raise HTTPException(status_code=400, detail="An upload filename is required.")
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not basename or basename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    return basename
