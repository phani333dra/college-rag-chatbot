"""Evaluation endpoints backed by the existing chat API."""

import asyncio
import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.app.api.routes import get_answer_service, get_retrieval_service
from backend.app.evaluation.evaluation_schemas import (
    EvaluationHistoryResponse,
    EvaluationRunProgress,
    EvaluationRunReport,
    RunEvaluationRequest,
)
from backend.app.evaluation.evaluation_judge import (
    EvaluationJudge,
    GroqEvaluationJudge,
)
from backend.app.evaluation.evaluation_service import (
    DEFAULT_EVALUATION_DATABASE_PATH,
    EvaluationAlreadyRunningError,
    EvaluationChatAPIError,
    EvaluationError,
    EvaluationResultStore,
    EvaluationService,
    PreparedEvaluationRun,
)
from backend.app.schemas.api_schemas import ChatQueryResponse
from backend.app.services.answer_service import AnswerService, DEFAULT_GROQ_MODEL

router = APIRouter(prefix="/evaluation", tags=["evaluation"])
CHAT_ENDPOINT_TIMEOUT_SECONDS = 300.0
CHAT_ENDPOINT_PATH = "/chat/query"
_LOGGER = logging.getLogger(__name__)


def get_evaluation_service(request: Request) -> EvaluationService:
    """Create one reusable evaluator with the project's configured dataset."""
    service = getattr(request.app.state, "evaluation_service", None)
    if service is None:
        service = EvaluationService(
            result_store=EvaluationResultStore(DEFAULT_EVALUATION_DATABASE_PATH),
        )
        request.app.state.evaluation_service = service
    return service


def _configured_judge(
    evaluation_service: EvaluationService,
    answer_service: AnswerService,
) -> EvaluationJudge:
    return evaluation_service.judge or GroqEvaluationJudge(
        model_name=getattr(
            answer_service,
            "model_name",
            DEFAULT_GROQ_MODEL,
        )
    )


async def _post_chat_request(
    client: httpx.AsyncClient,
    chat_payload,
) -> ChatQueryResponse:
    try:
        response = await asyncio.wait_for(
            client.post(
                CHAT_ENDPOINT_PATH,
                json=chat_payload.model_dump(mode="json"),
            ),
            timeout=CHAT_ENDPOINT_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as error:
        raise EvaluationChatAPIError(408) from error
    if response.status_code >= 400:
        raise EvaluationChatAPIError(response.status_code)
    try:
        return ChatQueryResponse.model_validate(response.json())
    except (ValueError, TypeError) as error:
        raise EvaluationError(
            "The chat API returned an invalid response."
        ) from error


async def _execute_background_run(
    request: Request,
    evaluation_service: EvaluationService,
    prepared: PreparedEvaluationRun,
    judge: EvaluationJudge,
) -> None:
    transport = httpx.ASGITransport(
        app=request.app,
        raise_app_exceptions=False,
    )
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://evaluation.local",
            timeout=None,
        ) as client:
            await evaluation_service.execute_run(
                prepared,
                lambda payload: _post_chat_request(client, payload),
                judge=judge,
            )
    except Exception as error:
        try:
            progress = evaluation_service.get_progress(
                prepared.report.evaluation_id
            )
            if progress is not None and progress.run_status == "running":
                evaluation_service.fail_run(prepared)
        except EvaluationError:
            _LOGGER.exception(
                "evaluation_failure_snapshot_unavailable "
                "(evaluation_id=%s)",
                prepared.report.evaluation_id,
            )
        _LOGGER.error(
            "evaluation_background_task_failed "
            "(evaluation_id=%s, exception_type=%s)",
            prepared.report.evaluation_id,
            type(error).__name__,
        )


@router.post("/run", response_model=EvaluationRunReport)
async def run_evaluation(
    payload: RunEvaluationRequest,
    request: Request,
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
    retrieval_service=Depends(get_retrieval_service),
    answer_service: AnswerService = Depends(get_answer_service),
) -> EvaluationRunReport:
    """Run selected verified questions through the actual /chat/query route."""
    try:
        evaluation_service.embedding_service = (
            retrieval_service.vector_store.embedding_service
        )
        judge = _configured_judge(evaluation_service, answer_service)
        transport = httpx.ASGITransport(
            app=request.app,
            raise_app_exceptions=False,
        )
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://evaluation.local",
            timeout=None,
        ) as client:
            return await evaluation_service.run(
                lambda payload: _post_chat_request(client, payload),
                question_ids=payload.question_ids,
                question_limit=payload.question_limit,
                judge=judge,
            )
    except EvaluationAlreadyRunningError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except EvaluationError as error:
        raise HTTPException(
            status_code=400
            if "unknown" in str(error) or "duplicate" in str(error)
            else 500,
            detail=str(error),
        ) from error


@router.post("/start", response_model=EvaluationRunProgress, status_code=202)
async def start_evaluation(
    payload: RunEvaluationRequest,
    request: Request,
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
    retrieval_service=Depends(get_retrieval_service),
    answer_service: AnswerService = Depends(get_answer_service),
) -> EvaluationRunProgress:
    """Reserve a run and execute it in the background for dashboard polling."""
    try:
        evaluation_service.embedding_service = (
            retrieval_service.vector_store.embedding_service
        )
        prepared = evaluation_service.prepare_run(
            question_ids=payload.question_ids,
            question_limit=payload.question_limit,
        )
        task = asyncio.create_task(
            _execute_background_run(
                request,
                evaluation_service,
                prepared,
                _configured_judge(evaluation_service, answer_service),
            )
        )
        tasks = getattr(request.app.state, "evaluation_tasks", None)
        if tasks is None:
            tasks = set()
            request.app.state.evaluation_tasks = tasks
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        progress = evaluation_service.get_progress(prepared.report.evaluation_id)
        if progress is None:
            raise EvaluationError("Unable to read evaluation progress.")
        return progress
    except EvaluationAlreadyRunningError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except EvaluationError as error:
        raise HTTPException(
            status_code=400
            if "unknown" in str(error) or "duplicate" in str(error)
            else 500,
            detail=str(error),
        ) from error


@router.get(
    "/progress/{evaluation_id}",
    response_model=EvaluationRunProgress,
)
def get_evaluation_progress(
    evaluation_id: str,
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunProgress:
    """Return durable run progress for the dashboard poll loop."""
    try:
        progress = evaluation_service.get_progress(evaluation_id)
    except EvaluationError as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to read evaluation progress.",
        ) from error
    if progress is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return progress


@router.get("/results", response_model=EvaluationHistoryResponse)
def list_evaluation_results(
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
    limit: int = Query(default=20, ge=1, le=100),
) -> EvaluationHistoryResponse:
    """List recent evaluation summaries from local SQLite storage."""
    try:
        return EvaluationHistoryResponse(
            runs=evaluation_service.result_store.list(limit=limit)
        )
    except EvaluationError as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to read evaluation history.",
        ) from error


@router.get("/results/{evaluation_id}", response_model=EvaluationRunReport)
def get_evaluation_result(
    evaluation_id: str,
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunReport:
    """Return all persisted question results for one evaluation run."""
    try:
        report = evaluation_service.result_store.get(evaluation_id)
    except EvaluationError as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to read evaluation results.",
        ) from error
    if report is None:
        raise HTTPException(status_code=404, detail="Evaluation result not found.")
    return report
