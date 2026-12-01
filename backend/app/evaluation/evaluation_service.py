"""Run human-reference evaluations against the existing chat API."""

import asyncio
import errno
import json
import logging
import os
import sqlite3
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from backend.app.schemas.api_schemas import ChatQueryRequest, ChatQueryResponse
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.text_processing import SourceLocation, TextChunk
from backend.app.evaluation.evaluation_judge import (
    EvaluationJudge,
    EvaluationJudgeError,
)
from backend.app.evaluation.evaluation_schemas import (
    CategoryEvaluationMetrics,
    EvaluationCitation,
    EvaluationDataset,
    EvaluationJudgeDecision,
    EvaluationJudgeInput,
    EvaluationMetrics,
    EvaluationQuestion,
    EvaluationQuestionResult,
    EvaluationRunProgress,
    EvaluationRunReport,
    EvaluationRunSummary,
)

DEFAULT_EVALUATION_DATASET_PATH = Path(__file__).with_name(
    "evaluation_dataset.json"
)
DEFAULT_EVALUATION_DATABASE_PATH = Path("data/evaluation_results.sqlite3")
DEFAULT_SEMANTIC_ACCEPTANCE_THRESHOLD = 0.76
DEFAULT_JUDGE_TIMEOUT_SECONDS = 180.0
MIN_JUDGE_CONFIDENCE = 0.65
DEFAULT_EVALUATION_QUESTION_LIMIT = 5
_LOGGER = logging.getLogger(__name__)

ChatRequestFunction = Callable[
    [ChatQueryRequest],
    Awaitable[ChatQueryResponse],
]
SemanticSimilarityFunction = Callable[[str, str], float]


class EvaluationError(Exception):
    """Raised when an evaluation dataset or stored report is invalid."""


class EvaluationAlreadyRunningError(EvaluationError):
    """Raised when a second evaluation starts before the active run finishes."""


class EvaluationChatAPIError(Exception):
    """Raised when the existing chat API returns a non-success status."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Chat API returned HTTP {status_code}.")


@dataclass(frozen=True)
class PreparedEvaluationRun:
    """Validated run metadata reserved before a background task is scheduled."""

    report: EvaluationRunReport
    questions: list[EvaluationQuestion]


class EvaluationResultStore:
    """Persist evaluation reports and question-level outcomes in SQLite."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _initialize(self) -> None:
        try:
            with sqlite3.connect(self.database_path, timeout=10) as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evaluation_runs (
                        evaluation_id TEXT PRIMARY KEY,
                        dataset_version TEXT NOT NULL,
                        source_document TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        completed_at TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        report_json TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evaluation_question_results (
                        evaluation_id TEXT NOT NULL,
                        question_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        question TEXT NOT NULL,
                        expected_answer TEXT NOT NULL,
                        generated_answer TEXT,
                        status TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        response_time_seconds REAL,
                        evaluated_at TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        PRIMARY KEY (evaluation_id, question_id),
                        FOREIGN KEY (evaluation_id)
                            REFERENCES evaluation_runs(evaluation_id)
                            ON DELETE CASCADE
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evaluation_active_run (
                        lock_id INTEGER PRIMARY KEY CHECK (lock_id = 1),
                        evaluation_id TEXT NOT NULL,
                        owner_pid INTEGER NOT NULL
                    )
                    """
                )
                connection.commit()
        except sqlite3.Error as error:
            raise EvaluationError(
                "Unable to initialize evaluation result storage."
            ) from error

    def save(self, report: EvaluationRunReport) -> None:
        """Store the latest run snapshot and question outcomes atomically."""
        try:
            with sqlite3.connect(self.database_path, timeout=10) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("BEGIN IMMEDIATE")
                if report.run_status == "running":
                    active_run = connection.execute(
                        """
                        SELECT evaluation_id, owner_pid
                        FROM evaluation_active_run
                        WHERE lock_id = 1
                        """
                    ).fetchone()
                    if active_run is not None and active_run[0] != report.evaluation_id:
                        if _is_process_running(active_run[1]):
                            raise EvaluationAlreadyRunningError(
                                "An evaluation is already running."
                            )
                        connection.execute(
                            "DELETE FROM evaluation_active_run WHERE lock_id = 1"
                        )
                    connection.execute(
                        """
                        INSERT INTO evaluation_active_run (
                            lock_id, evaluation_id, owner_pid
                        ) VALUES (1, ?, ?)
                        ON CONFLICT(lock_id) DO UPDATE SET
                            evaluation_id = excluded.evaluation_id,
                            owner_pid = excluded.owner_pid
                        WHERE evaluation_active_run.evaluation_id =
                            excluded.evaluation_id
                        """,
                        (report.evaluation_id, os.getpid()),
                    )
                    if connection.execute("SELECT changes()").fetchone()[0] == 0:
                        raise EvaluationAlreadyRunningError(
                            "An evaluation is already running."
                        )
                connection.execute(
                    """
                    INSERT INTO evaluation_runs (
                        evaluation_id, dataset_version, source_document,
                        started_at, completed_at, metrics_json, report_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(evaluation_id) DO UPDATE SET
                        dataset_version = excluded.dataset_version,
                        source_document = excluded.source_document,
                        started_at = excluded.started_at,
                        completed_at = excluded.completed_at,
                        metrics_json = excluded.metrics_json,
                        report_json = excluded.report_json
                    """,
                    (
                        report.evaluation_id,
                        report.dataset_version,
                        report.source_document,
                        report.started_at,
                        report.completed_at,
                        report.metrics.model_dump_json(),
                        report.model_dump_json(),
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO evaluation_question_results (
                        evaluation_id, question_id, category, question,
                        expected_answer, generated_answer, status, reason,
                        response_time_seconds, evaluated_at, result_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(evaluation_id, question_id) DO UPDATE SET
                        category = excluded.category,
                        question = excluded.question,
                        expected_answer = excluded.expected_answer,
                        generated_answer = excluded.generated_answer,
                        status = excluded.status,
                        reason = excluded.reason,
                        response_time_seconds = excluded.response_time_seconds,
                        evaluated_at = excluded.evaluated_at,
                        result_json = excluded.result_json
                    """,
                    [
                        (
                            report.evaluation_id,
                            result.question_id,
                            result.category,
                            result.question,
                            result.expected_answer,
                            result.generated_answer,
                            result.status,
                            result.reason,
                            result.response_time_seconds,
                            result.evaluated_at,
                            result.model_dump_json(),
                        )
                        for result in report.results
                    ],
                )
                if report.run_status != "running":
                    connection.execute(
                        """
                        DELETE FROM evaluation_active_run
                        WHERE evaluation_id = ?
                        """,
                        (report.evaluation_id,),
                    )
                connection.commit()
        except EvaluationAlreadyRunningError:
            raise
        except sqlite3.Error as error:
            raise EvaluationError("Unable to save evaluation results.") from error

    def get(self, evaluation_id: str) -> EvaluationRunReport | None:
        try:
            with sqlite3.connect(self.database_path, timeout=10) as connection:
                row = connection.execute(
                    "SELECT report_json FROM evaluation_runs WHERE evaluation_id = ?",
                    (evaluation_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise EvaluationError("Unable to read evaluation results.") from error
        if row is None:
            return None
        try:
            return EvaluationRunReport.model_validate_json(row[0])
        except ValueError as error:
            raise EvaluationError("Stored evaluation results are invalid.") from error

    def list(self, limit: int = 20) -> list[EvaluationRunSummary]:
        try:
            with sqlite3.connect(self.database_path, timeout=10) as connection:
                rows = connection.execute(
                    """
                    SELECT evaluation_id, dataset_version, source_document,
                           started_at, completed_at, metrics_json
                    FROM evaluation_runs
                    ORDER BY completed_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        except sqlite3.Error as error:
            raise EvaluationError("Unable to list evaluation results.") from error
        try:
            return [
                EvaluationRunSummary(
                    evaluation_id=row[0],
                    dataset_version=row[1],
                    source_document=row[2],
                    started_at=row[3],
                    completed_at=row[4],
                    metrics=EvaluationMetrics.model_validate_json(row[5]),
                )
                for row in rows
            ]
        except ValueError as error:
            raise EvaluationError("Stored evaluation summaries are invalid.") from error


class EvaluationService:
    """Evaluate responses obtained from the production chat endpoint."""

    def __init__(
        self,
        *,
        dataset_path: str | Path = DEFAULT_EVALUATION_DATASET_PATH,
        result_store: EvaluationResultStore,
        embedding_service: EmbeddingService | None = None,
        semantic_acceptance_threshold: float = DEFAULT_SEMANTIC_ACCEPTANCE_THRESHOLD,
        semantic_similarity: SemanticSimilarityFunction | None = None,
        judge: EvaluationJudge | None = None,
        judge_timeout_seconds: float = DEFAULT_JUDGE_TIMEOUT_SECONDS,
    ) -> None:
        if not 0.0 <= semantic_acceptance_threshold <= 1.0:
            raise ValueError(
                "semantic_acceptance_threshold must be between 0 and 1."
            )
        if judge_timeout_seconds <= 0:
            raise ValueError("judge_timeout_seconds must be positive.")
        self.dataset_path = Path(dataset_path)
        self.result_store = result_store
        self.embedding_service = embedding_service
        self.semantic_acceptance_threshold = semantic_acceptance_threshold
        self._semantic_similarity_override = semantic_similarity
        self.judge = judge
        self.judge_timeout_seconds = judge_timeout_seconds
        self._active_run_id: str | None = None
        self._reported_run_ids: set[str] = set()

    async def run(
        self,
        chat_request: ChatRequestFunction,
        question_ids: Sequence[str] | None = None,
        *,
        question_limit: int = DEFAULT_EVALUATION_QUESTION_LIMIT,
        judge: EvaluationJudge | None = None,
    ) -> EvaluationRunReport:
        """Run a bounded evaluation, persisting progress after every question."""
        prepared = self.prepare_run(
            question_ids=question_ids,
            question_limit=question_limit,
        )
        return await self.execute_run(
            prepared,
            chat_request,
            judge=judge,
        )

    @property
    def active_run_id(self) -> str | None:
        """Return the active run identifier, if any."""
        return self._active_run_id

    def prepare_run(
        self,
        *,
        question_ids: Sequence[str] | None = None,
        question_limit: int = DEFAULT_EVALUATION_QUESTION_LIMIT,
    ) -> PreparedEvaluationRun:
        """Validate, reserve, and persist the initial snapshot before work starts."""
        if self._active_run_id is not None:
            raise EvaluationAlreadyRunningError(
                "An evaluation is already running."
            )
        if not 1 <= question_limit <= 100:
            raise EvaluationError("question_limit must be between 1 and 100.")
        dataset = self.load_dataset()
        questions = self._select_questions(
            dataset.questions,
            question_ids,
            question_limit,
        )
        started_at = _utc_now()
        evaluation_id = str(uuid4())
        report = EvaluationRunReport(
            evaluation_id=evaluation_id,
            dataset_version=dataset.dataset_version,
            source_document=dataset.source_document,
            started_at=started_at,
            completed_at=started_at,
            metrics=_calculate_metrics([]),
            results=[],
            run_status="running",
            completed_questions=0,
            total_questions=len(questions),
        )
        self._active_run_id = evaluation_id
        try:
            self.result_store.save(report)
        except Exception:
            self._active_run_id = None
            raise
        return PreparedEvaluationRun(report=report, questions=questions)

    async def execute_run(
        self,
        prepared: PreparedEvaluationRun,
        chat_request: ChatRequestFunction,
        *,
        judge: EvaluationJudge | None = None,
    ) -> EvaluationRunReport:
        """Execute a reserved run and persist each progress/result transition."""
        report = prepared.report
        selected_judge = judge or self.judge
        try:
            for question_number, question in enumerate(
                prepared.questions,
                start=1,
            ):
                report = report.model_copy(
                    update={
                        "current_question_number": question_number,
                        "current_question_id": question.question_id,
                        "current_question": question.question,
                        "current_stage": "chatbot",
                    }
                )
                self.result_store.save(report)

                def set_stage(stage: str) -> None:
                    nonlocal report
                    report = report.model_copy(
                        update={"current_stage": stage}
                    )
                    self.result_store.save(report)

                result = await self._evaluate_question(
                    question,
                    chat_request,
                    selected_judge,
                    set_stage=set_stage,
                )
                results = [*report.results, result]
                report = report.model_copy(
                    update={
                        "results": results,
                        "metrics": _calculate_metrics(results),
                        "completed_questions": len(results),
                        "current_question_number": None,
                        "current_question_id": None,
                        "current_question": None,
                        "current_stage": None,
                        "last_error": (
                            _result_error(result) or report.last_error
                        ),
                    }
                )
                self.result_store.save(report)

            report = report.model_copy(
                update={
                    "run_status": (
                        "completed_with_errors"
                        if report.last_error
                        else "completed"
                    ),
                    "completed_at": _utc_now(),
                    "last_error": report.last_error,
                }
            )
            self.result_store.save(report)
            self._print_report_once(report)
            return report
        except asyncio.CancelledError:
            report = report.model_copy(
                update={
                    "run_status": "failed",
                    "completed_at": _utc_now(),
                    "current_stage": None,
                    "last_error": "Evaluation run was cancelled.",
                }
            )
            self.result_store.save(report)
            self._print_report_once(report)
            raise
        except Exception as error:
            self.fail_run(prepared, "Evaluation run failed.")
            _LOGGER.error(
                "evaluation_run_failed "
                "(evaluation_id=%s, exception_type=%s)",
                report.evaluation_id,
                type(error).__name__,
            )
            raise
        finally:
            if self._active_run_id == report.evaluation_id:
                self._active_run_id = None

    def fail_run(
        self,
        prepared: PreparedEvaluationRun,
        reason: str = "Evaluation run failed.",
    ) -> EvaluationRunReport:
        """Mark a reserved run failed when setup or execution cannot continue."""
        report = self.result_store.get(prepared.report.evaluation_id)
        if report is None:
            report = prepared.report
        should_report = report.run_status == "running"
        failed_report = report.model_copy(
            update={
                "run_status": "failed",
                "completed_at": _utc_now(),
                "current_stage": None,
                "last_error": reason,
            }
        )
        try:
            self.result_store.save(failed_report)
            if should_report:
                self._print_report_once(failed_report)
        finally:
            if self._active_run_id == prepared.report.evaluation_id:
                self._active_run_id = None
        return failed_report

    def _print_report_once(self, report: EvaluationRunReport) -> None:
        if report.evaluation_id in self._reported_run_ids:
            return
        print_evaluation_report(report)
        self._reported_run_ids.add(report.evaluation_id)

    def get_progress(self, evaluation_id: str) -> EvaluationRunProgress | None:
        """Read the latest durable progress snapshot for a run."""
        report = self.result_store.get(evaluation_id)
        if report is None:
            return None
        return EvaluationRunProgress(
            evaluation_id=report.evaluation_id,
            run_status=report.run_status,
            completed_questions=report.completed_questions,
            total_questions=report.total_questions,
            current_question_number=report.current_question_number,
            current_question_id=report.current_question_id,
            current_question=report.current_question,
            current_stage=report.current_stage,
            last_error=report.last_error,
        )

    def load_dataset(self) -> EvaluationDataset:
        try:
            raw_dataset = json.loads(self.dataset_path.read_text(encoding="utf-8"))
            dataset = EvaluationDataset.model_validate(raw_dataset)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            raise EvaluationError("Unable to load the evaluation dataset.") from error

        question_ids = [question.question_id for question in dataset.questions]
        if len(question_ids) != len(set(question_ids)):
            raise EvaluationError("The evaluation dataset contains duplicate IDs.")
        if any(
            question.expected_source_information.source_category
            != "official_srm_ap"
            for question in dataset.questions
        ):
            raise EvaluationError(
                "This evaluation dataset must use official SRM AP evidence only."
            )
        return dataset

    @staticmethod
    def _select_questions(
        questions: list[EvaluationQuestion],
        question_ids: Sequence[str] | None,
        question_limit: int,
    ) -> list[EvaluationQuestion]:
        if question_ids is not None:
            if len(question_ids) != len(set(question_ids)):
                raise EvaluationError("question_ids cannot contain duplicates.")
            by_id = {question.question_id: question for question in questions}
            missing_ids = [
                question_id
                for question_id in question_ids
                if question_id not in by_id
            ]
            if missing_ids:
                raise EvaluationError(
                    "One or more requested evaluation IDs are unknown."
                )
            selected_ids = set(question_ids)
            questions = [
                question
                for question in questions
                if question.question_id in selected_ids
            ]
        return questions[:question_limit]

    async def _evaluate_question(
        self,
        question: EvaluationQuestion,
        chat_request: ChatRequestFunction,
        judge: EvaluationJudge | None,
        *,
        set_stage: Callable[[str], None],
    ) -> EvaluationQuestionResult:
        request = ChatQueryRequest(
            question=question.question,
            source_category=question.expected_source_information.source_category,
            conversation_history=[],
        )
        started = perf_counter()
        try:
            response = await chat_request(request)
        except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as error:
            elapsed = perf_counter() - started
            _LOGGER.warning(
                "evaluation_chat_request_failed (question_id=%s, failure=timeout)",
                question.question_id,
            )
            return _failed_result(
                question,
                "Chat API request timed out.",
                elapsed,
            )
        except httpx.RequestError as error:
            elapsed = perf_counter() - started
            _LOGGER.warning(
                "evaluation_chat_request_failed (question_id=%s, failure=connection)",
                question.question_id,
            )
            return _failed_result(
                question,
                "Could not connect to the chat API.",
                elapsed,
            )
        except EvaluationChatAPIError as error:
            elapsed = perf_counter() - started
            _LOGGER.warning(
                "evaluation_chat_request_failed "
                "(question_id=%s, http_status=%d)",
                question.question_id,
                error.status_code,
            )
            reason = (
                "Chat API request timed out."
                if error.status_code == 408
                else f"Chat API returned HTTP {error.status_code}."
            )
            return _failed_result(
                question,
                reason,
                elapsed,
            )
        except Exception as error:
            elapsed = perf_counter() - started
            _LOGGER.warning(
                "evaluation_chat_request_failed "
                "(question_id=%s, exception_type=%s)",
                question.question_id,
                type(error).__name__,
            )
            return _failed_result(
                question,
                "Chat API request failed.",
                elapsed,
            )

        elapsed = perf_counter() - started
        if not isinstance(response, ChatQueryResponse):
            return _failed_result(
                question,
                "Chat API returned an invalid response.",
                elapsed,
            )

        citations = [
            EvaluationCitation(**citation.model_dump())
            for citation in response.citations
        ]
        judge_input = EvaluationJudgeInput(
            question_id=question.question_id,
            question=question.question,
            expected_answer=question.expected_answer,
            generated_answer=response.answer,
            source_document=question.source_document,
            official_source_information=question.expected_source_information,
            known_conflicting_claims=question.disallowed_claims,
            answer_source_category=response.source_category,
            answer_collection_name=response.collection_name,
            supporting_citations=citations,
        )

        judge_started = perf_counter()
        judge_decision: EvaluationJudgeDecision | None = None
        judge_failure_reason: str | None = None
        evaluation_elapsed: float | None = None
        if judge is None:
            judge_failure_reason = "Evaluation judge is not configured."
        else:
            set_stage("judge")
            try:
                judge_decision = await asyncio.wait_for(
                    asyncio.to_thread(judge.evaluate, judge_input),
                    timeout=self.judge_timeout_seconds,
                )
            except (asyncio.TimeoutError, TimeoutError):
                judge_failure_reason = "Evaluation judge request timed out."
                _LOGGER.warning(
                    "evaluation_judge_failed "
                    "(question_id=%s, error_category=timeout)",
                    question.question_id,
                )
            except EvaluationJudgeError as error:
                judge_failure_reason = (
                    "Evaluation judge failed: " + error.category + "."
                )
                _LOGGER.warning(
                    "evaluation_judge_failed "
                    "(question_id=%s, error_category=%s)",
                    question.question_id,
                    error.category,
                )
            except Exception as error:
                judge_failure_reason = "Evaluation judge failed."
                _LOGGER.warning(
                    "evaluation_judge_failed "
                    "(question_id=%s, exception_type=%s)",
                    question.question_id,
                    type(error).__name__,
                )
            evaluation_elapsed = perf_counter() - judge_started

        set_stage("semantic_similarity")
        similarity_started = perf_counter()
        try:
            semantic_similarity = await asyncio.to_thread(
                self._semantic_similarity,
                question.expected_answer,
                response.answer,
            )
        except Exception as error:
            _LOGGER.warning(
                "evaluation_similarity_failed "
                "(question_id=%s, exception_type=%s)",
                question.question_id,
                type(error).__name__,
            )
            semantic_similarity = None
        similarity_elapsed = perf_counter() - similarity_started

        if judge_decision is None:
            status = "needs_review"
            reason = judge_failure_reason or "Evaluation judge returned no decision."
            citation_evidence_found = False
        else:
            status, reason, citation_evidence_found = _adjudicate_judge_decision(
                question,
                response,
                judge_decision,
            )
        return EvaluationQuestionResult(
            question_id=question.question_id,
            category=question.category,
            question=question.question,
            expected_answer=question.expected_answer,
            generated_answer=response.answer,
            status=status,
            reason=reason,
            response_time_seconds=elapsed,
            semantic_similarity=semantic_similarity,
            similarity_time_seconds=similarity_elapsed,
            citations=citations,
            official_source_information=question.expected_source_information,
            citation_evidence_found=citation_evidence_found,
            manual_review_status=(
                "pending" if status == "needs_review" else "not_required"
            ),
            evaluated_at=_utc_now(),
            judge_score=judge_decision.score if judge_decision else None,
            judge_confidence=judge_decision.confidence if judge_decision else None,
            judge_reasoning=judge_decision.reasoning if judge_decision else None,
            missing_facts=judge_decision.missing_facts if judge_decision else [],
            incorrect_facts=judge_decision.incorrect_facts if judge_decision else [],
            citation_support=(
                judge_decision.citation_support if judge_decision else None
            ),
            evaluation_time_seconds=evaluation_elapsed,
        )

    def _semantic_similarity(self, expected: str, generated: str) -> float:
        if self._semantic_similarity_override is not None:
            similarity = self._semantic_similarity_override(expected, generated)
        else:
            if self.embedding_service is None:
                raise EvaluationError("The shared embedding service is unavailable.")
            chunks = [
                TextChunk(
                    filename="evaluation-reference.txt",
                    file_type="txt",
                    chunk_index=index,
                    text=text,
                    word_count=len(text.split()),
                    source_locations=(SourceLocation(),),
                )
                for index, text in enumerate((expected, generated), start=1)
            ]
            embeddings = self.embedding_service.embed_chunks(chunks)
            expected_vector, generated_vector = (
                embedding.embedding for embedding in embeddings
            )
            similarity = sum(
                left * right
                for left, right in zip(expected_vector, generated_vector, strict=True)
            )
        if (
            not isinstance(similarity, (float, int))
            or not -1.0 <= similarity <= 1.0
        ):
            raise ValueError("Cosine similarity must be between -1 and 1.")
        return max(0.0, float(similarity))


def _adjudicate_judge_decision(
    question: EvaluationQuestion,
    response: ChatQueryResponse,
    decision: EvaluationJudgeDecision,
) -> tuple[str, str, bool]:
    if not response.answer.strip():
        return "needs_review", "The chatbot returned an empty answer.", False
    source_info = question.expected_source_information
    expected_source = source_info.source_category
    if (
        response.source_category != expected_source
        or response.collection_name != expected_source
    ):
        return (
            "incorrect",
            "The chatbot response did not use the required official collection.",
            False,
        )
    if not response.citations:
        return (
            "needs_review",
            "No citations were returned; official-source support cannot be confirmed.",
            False,
        )

    expected_filename = question.source_document.casefold()
    if any(
        citation.source_category != expected_source
        or citation.collection_name != expected_source
        or citation.filename.casefold() != expected_filename
        for citation in response.citations
    ):
        return (
            "incorrect",
            "One or more citations do not use the expected official source.",
            False,
        )
    cited_pages = {
        citation.page_number
        for citation in response.citations
        if isinstance(citation.page_number, int)
    }
    expected_pages = set(source_info.pages)
    if not cited_pages.intersection(expected_pages):
        return (
            "incorrect",
            "Citations do not point to any expected evidence page.",
            False,
        )
    if not expected_pages.issubset(cited_pages):
        return (
            "needs_review",
            "Citations cover only part of the expected source pages.",
            False,
        )
    if decision.confidence < MIN_JUDGE_CONFIDENCE:
        return (
            "needs_review",
            "Judge confidence is below the conservative review threshold. "
            + decision.reasoning,
            True,
        )
    if decision.verdict == "correct":
        if (
            decision.score < 4
            or decision.citation_support != "supported"
            or decision.missing_facts
            or decision.incorrect_facts
        ):
            return (
                "needs_review",
                "The judge's correctness verdict does not meet all confirmation "
                "checks. " + decision.reasoning,
                True,
            )
        return "correct", decision.reasoning, True
    if decision.verdict == "incorrect":
        if decision.score > 2:
            return (
                "needs_review",
                "The judge's incorrect verdict conflicts with its score. "
                + decision.reasoning,
                True,
            )
        return "incorrect", decision.reasoning, True
    return "needs_review", decision.reasoning, True


def _calculate_metrics(
    results: Sequence[EvaluationQuestionResult],
) -> EvaluationMetrics:
    counts = Counter(result.status for result in results)
    correct = counts["correct"]
    incorrect = counts["incorrect"]
    needs_review = counts["needs_review"]
    denominator = correct + incorrect
    response_times = [
        result.response_time_seconds
        for result in results
        if result.response_time_seconds is not None
    ]
    evaluation_times = [
        result.evaluation_time_seconds
        for result in results
        if result.evaluation_time_seconds is not None
    ]
    similarity_times = [
        result.similarity_time_seconds
        for result in results
        if result.similarity_time_seconds is not None
    ]
    citation_answers = sum(result.citation_evidence_found for result in results)

    category_results: dict[str, list[EvaluationQuestionResult]] = {}
    for result in results:
        category_results.setdefault(result.category, []).append(result)
    category_metrics = []
    for category, category_items in sorted(category_results.items()):
        category_counts = Counter(item.status for item in category_items)
        category_denominator = (
            category_counts["correct"] + category_counts["incorrect"]
        )
        category_metrics.append(
            CategoryEvaluationMetrics(
                category=category,
                total_questions=len(category_items),
                correct_answers=category_counts["correct"],
                incorrect_answers=category_counts["incorrect"],
                needs_review_answers=category_counts["needs_review"],
                accuracy_denominator=category_denominator,
                accuracy_percentage=(
                    category_counts["correct"] / category_denominator * 100
                    if category_denominator
                    else None
                ),
            )
        )

    return EvaluationMetrics(
        total_questions=len(results),
        correct_answers=correct,
        incorrect_answers=incorrect,
        needs_review_answers=needs_review,
        reviewed_answers=0,
        pending_review_answers=needs_review,
        accuracy_denominator=denominator,
        accuracy_percentage=(
            correct / denominator * 100 if denominator else None
        ),
        average_response_time_seconds=(
            sum(response_times) / len(response_times) if response_times else None
        ),
        average_evaluation_time_seconds=(
            sum(evaluation_times) / len(evaluation_times)
            if evaluation_times
            else None
        ),
        average_similarity_time_seconds=(
            sum(similarity_times) / len(similarity_times)
            if similarity_times
            else None
        ),
        retrieval_success_rate=None,
        relevant_citation_answers=citation_answers,
        citation_evidence_rate=(
            citation_answers / len(results) * 100 if results else None
        ),
        category_wise_accuracy=category_metrics,
    )


def _failed_result(
    question: EvaluationQuestion,
    reason: str,
    elapsed: float,
) -> EvaluationQuestionResult:
    return EvaluationQuestionResult(
        question_id=question.question_id,
        category=question.category,
        question=question.question,
        expected_answer=question.expected_answer,
        generated_answer=None,
        status="needs_review",
        reason=reason,
        response_time_seconds=elapsed,
        semantic_similarity=None,
        citations=[],
        citation_evidence_found=False,
        manual_review_status="pending",
        evaluated_at=_utc_now(),
    )


def _result_error(result: EvaluationQuestionResult) -> str | None:
    if result.generated_answer is None:
        return result.reason
    if result.judge_score is None:
        return result.reason
    return None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _is_process_running(process_id: int) -> bool:
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as error:
        return error.errno != errno.ESRCH
    return True


def print_evaluation_report(report: EvaluationRunReport) -> None:
    """Print one formatted report for a terminal evaluation run."""
    metrics = report.metrics
    confirmed_answers = metrics.correct_answers + metrics.incorrect_answers
    accuracy = (
        f"{metrics.correct_answers / confirmed_answers * 100:.2f}%"
        if confirmed_answers
        else "N/A (No confirmed answers)"
    )
    citation_rate = (
        "N/A"
        if metrics.citation_evidence_rate is None
        else f"{metrics.citation_evidence_rate:.2f}%"
    )

    def format_duration(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.2f}s"

    lines = [
        "",
        "=" * 72,
        "CHATBOT EVALUATION REPORT",
        f"Evaluation ID: {report.evaluation_id}",
        f"Evaluation status: {report.run_status}",
        f"Total questions: {report.total_questions}",
        f"Completed questions: {report.completed_questions}",
        f"Correct answers: {metrics.correct_answers}",
        f"Incorrect answers: {metrics.incorrect_answers}",
        f"Needs-review answers: {metrics.needs_review_answers}",
        f"Accuracy: {accuracy} (confirmed answers only)",
        f"Citation evidence: {citation_rate} "
        f"({metrics.relevant_citation_answers}/{metrics.total_questions} evaluated)",
        "Average chatbot API time: "
        + format_duration(metrics.average_response_time_seconds),
        "Average Groq judge time: "
        + format_duration(metrics.average_evaluation_time_seconds),
        "Average semantic embedding time: "
        + format_duration(metrics.average_similarity_time_seconds),
    ]
    if report.last_error:
        lines.append(f"Run error: {' '.join(report.last_error.split())}")

    lines.extend(["", "Individual question results:"])
    for result in report.results:
        lines.extend(
            [
                f"- Question ID: {result.question_id}",
                f"  Question: {' '.join(result.question.split())}",
                f"  Verdict: {result.status}",
                "  Judge confidence: "
                + (
                    "N/A"
                    if result.judge_confidence is None
                    else f"{result.judge_confidence:.2f}"
                ),
                "  Citation support: "
                + (result.citation_support or "N/A"),
                f"  Reason / error: {' '.join(result.reason.split())}",
            ]
        )
    lines.append("=" * 72)
    print("\n".join(lines), flush=True)
