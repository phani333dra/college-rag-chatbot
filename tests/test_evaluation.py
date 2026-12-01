"""Tests for source-grounded chatbot evaluation and its API integration."""

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.routes import get_answer_service, get_retrieval_service, router
from backend.app.evaluation.evaluation_schemas import (
    EvaluationJudgeDecision,
    EvaluationJudgeInput,
    EvaluationQuestion,
    EvaluationQuestionResult,
    EvaluationRunReport,
)
from backend.app.evaluation.evaluation_judge import (
    EvaluationJudgeError,
    GroqEvaluationJudge,
)
from backend.app.evaluation import cli as evaluation_cli
from backend.app.evaluation.evaluation_service import (
    EvaluationAlreadyRunningError,
    EvaluationChatAPIError,
    EvaluationResultStore,
    EvaluationService,
    _adjudicate_judge_decision,
    _calculate_metrics,
    print_evaluation_report,
)
from backend.app.evaluation.routes import (
    get_evaluation_service,
    router as evaluation_router,
)
from backend.app.schemas.api_schemas import ChatQueryResponse
from backend.app.services.answer_service import AnswerResult, SourceCitation
from backend.app.services import groq_retry
from backend.app.services.retrieval_service import RetrievedChunk
from backend.app.services.text_processing import SourceLocation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = (
    PROJECT_ROOT
    / "backend"
    / "app"
    / "evaluation"
    / "evaluation_dataset.json"
)


def _question(
    question_id: str = "general-001",
    category: str = "admission",
    *,
    required_terms: tuple[str, ...] = ("SRM University-AP", "2017"),
    pages: tuple[int, ...] = (4,),
) -> EvaluationQuestion:
    return EvaluationQuestion(
        question_id=question_id,
        category=category,
        question="In what year was SRM University-AP established?",
        expected_answer="SRM University-AP was established in 2017.",
        source_document="Admission-Booklet-AY-2026-2027-Domestic.pdf",
        expected_source_information={
            "source_category": "official_srm_ap",
            "pages": list(pages),
            "required_facts": [
                {
                    "fact": "established in 2017",
                    "required_terms": list(required_terms),
                }
            ],
        },
    )


def _result(
    question: EvaluationQuestion,
    status: str,
    response_time: float | None = 1.0,
    *,
    citation_evidence_found: bool = False,
) -> EvaluationQuestionResult:
    return EvaluationQuestionResult(
        question_id=question.question_id,
        category=question.category,
        question=question.question,
        expected_answer=question.expected_answer,
        generated_answer="Generated answer.",
        status=status,
        reason="Test outcome.",
        response_time_seconds=response_time,
        semantic_similarity=0.9,
        citations=[],
        citation_evidence_found=citation_evidence_found,
        manual_review_status=(
            "pending" if status == "needs_review" else "not_required"
        ),
        evaluated_at="2026-01-01T00:00:00+00:00",
        similarity_time_seconds=0.25,
        evaluation_time_seconds=0.5,
    )


def _valid_citations(pages: tuple[int, ...] = (4,)) -> list[dict[str, object]]:
    return [
        {
            "filename": "Admission-Booklet-AY-2026-2027-Domestic.pdf",
            "page_number": page,
            "paragraph_number": None,
            "source_category": "official_srm_ap",
            "collection_name": "official_srm_ap",
        }
        for page in pages
    ]


def _judge_decision(
    verdict: str = "correct",
    *,
    score: int = 5,
    confidence: float = 0.95,
    missing_facts: list[str] | None = None,
    incorrect_facts: list[str] | None = None,
    citation_support: str = "supported",
) -> EvaluationJudgeDecision:
    return EvaluationJudgeDecision(
        verdict=verdict,
        score=score,
        reasoning="Compared the answer with the supplied official reference.",
        missing_facts=missing_facts or [],
        incorrect_facts=incorrect_facts or [],
        citation_support=citation_support,
        confidence=confidence,
    )


class _FakeJudge:
    def __init__(
        self,
        decision: EvaluationJudgeDecision | None = None,
        error: Exception | None = None,
    ) -> None:
        self.decision = decision or _judge_decision()
        self.error = error
        self.calls: list[EvaluationJudgeInput] = []

    def evaluate(
        self,
        evaluation_input: EvaluationJudgeInput,
    ) -> EvaluationJudgeDecision:
        self.calls.append(evaluation_input)
        if self.error is not None:
            raise self.error
        return self.decision


def _write_dataset(path: Path, questions: list[EvaluationQuestion]) -> None:
    path.write_text(
        json.dumps(
            {
                "dataset_version": "test",
                "source_document": "Admission-Booklet-AY-2026-2027-Domestic.pdf",
                "questions": [question.model_dump(mode="json") for question in questions],
            }
        ),
        encoding="utf-8",
    )


def _evaluation_service(
    tmp_path: Path,
    questions: list[EvaluationQuestion] | None = None,
) -> EvaluationService:
    dataset_path = tmp_path / "evaluation_dataset.json"
    _write_dataset(
        dataset_path,
        [_question()] if questions is None else questions,
    )
    return EvaluationService(
        dataset_path=dataset_path,
        result_store=EvaluationResultStore(tmp_path / "evaluation.sqlite3"),
        semantic_similarity=lambda _expected, _generated: 0.9,
        judge=_FakeJudge(),
    )


def test_metrics_for_empty_all_correct_all_incorrect_mixed_and_review() -> None:
    question = _question()
    empty = _calculate_metrics([])
    assert empty.total_questions == 0
    assert empty.accuracy_percentage is None

    all_correct = _calculate_metrics([_result(question, "correct")])
    assert all_correct.accuracy_percentage == 100
    assert all_correct.accuracy_denominator == 1

    all_incorrect = _calculate_metrics([_result(question, "incorrect")])
    assert all_incorrect.accuracy_percentage == 0

    mixed = _calculate_metrics(
        [
            _result(_question("a"), "correct", 1.0),
            _result(_question("b"), "incorrect", 3.0),
            _result(_question("c"), "needs_review", 2.0),
        ]
    )
    assert mixed.correct_answers == 1
    assert mixed.incorrect_answers == 1
    assert mixed.needs_review_answers == 1
    assert mixed.accuracy_denominator == 2
    assert mixed.accuracy_percentage == 50
    assert mixed.pending_review_answers == 1
    assert mixed.reviewed_answers == 0
    assert mixed.average_response_time_seconds == 2
    assert mixed.average_evaluation_time_seconds == 0.5
    assert mixed.average_similarity_time_seconds == 0.25


def test_category_metrics_exclude_needs_review_from_accuracy() -> None:
    metrics = _calculate_metrics(
        [
            _result(_question("a", "fees"), "correct"),
            _result(_question("b", "fees"), "needs_review"),
            _result(_question("c", "eligibility"), "incorrect"),
        ]
    )
    by_category = {item.category: item for item in metrics.category_wise_accuracy}

    assert by_category["fees"].total_questions == 2
    assert by_category["fees"].accuracy_denominator == 1
    assert by_category["fees"].accuracy_percentage == 100
    assert by_category["eligibility"].accuracy_percentage == 0


def test_console_report_prints_metrics_and_confirmed_accuracy(capsys) -> None:
    correct = _result(
        _question("correct"),
        "correct",
        response_time=1.0,
        citation_evidence_found=True,
    ).model_copy(
        update={
            "judge_confidence": 0.95,
            "citation_support": "supported",
            "reason": "The answer matches the verified reference.",
        }
    )
    incorrect = _result(
        _question("incorrect"),
        "incorrect",
        response_time=3.0,
    ).model_copy(
        update={
            "judge_confidence": 0.88,
            "citation_support": "partially_supported",
            "reason": "The answer omits a required fact.",
        }
    )
    needs_review = _result(
        _question("review"),
        "needs_review",
        response_time=2.0,
    )
    results = [correct, incorrect, needs_review]
    report = EvaluationRunReport(
        evaluation_id="test-evaluation",
        dataset_version="test",
        source_document="official.pdf",
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:01:00+00:00",
        metrics=_calculate_metrics(results),
        results=results,
        run_status="completed_with_errors",
        completed_questions=3,
        total_questions=3,
    )

    print_evaluation_report(report)

    output = capsys.readouterr().out
    assert "Total questions: 3" in output
    assert "Correct answers: 1" in output
    assert "Incorrect answers: 1" in output
    assert "Needs-review answers: 1" in output
    assert "Accuracy: 50.00%" in output
    assert "Citation evidence: 33.33%" in output
    assert "Average chatbot API time: 2.00s" in output
    assert "Average Groq judge time: 0.50s" in output
    assert "Average semantic embedding time: 0.25s" in output
    assert "Evaluation status: completed_with_errors" in output
    assert "Question ID: correct" in output
    assert "Question: In what year was SRM University-AP established?" in output
    assert "Judge confidence: 0.95" in output
    assert "Citation support: supported" in output
    assert "Reason / error: The answer omits a required fact." in output


def test_console_report_shows_na_when_no_answers_are_confirmed(capsys) -> None:
    result = _result(_question("review"), "needs_review")
    report = EvaluationRunReport(
        evaluation_id="review-only",
        dataset_version="test",
        source_document="official.pdf",
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:01:00+00:00",
        metrics=_calculate_metrics([result]),
        results=[result],
        run_status="completed_with_errors",
        completed_questions=1,
        total_questions=1,
    )

    print_evaluation_report(report)

    output = capsys.readouterr().out
    assert "Accuracy: N/A (No confirmed answers)" in output
    assert "Needs-review answers: 1" in output


def test_rate_limit_run_prints_one_report_and_keeps_needs_review(
    tmp_path: Path,
    capsys,
) -> None:
    service = _evaluation_service(tmp_path)
    service.judge = _FakeJudge(error=EvaluationJudgeError("rate_limit"))

    async def chat_request(_payload):
        return _chat_response(_question())

    report = asyncio.run(service.run(chat_request))
    result = report.results[0]
    output = capsys.readouterr().out

    assert report.run_status == "completed_with_errors"
    assert result.status == "needs_review"
    assert result.reason == "Evaluation judge failed: rate_limit."
    assert report.metrics.correct_answers == 0
    assert report.metrics.incorrect_answers == 0
    assert report.metrics.accuracy_percentage is None
    assert output.count("CHATBOT EVALUATION REPORT") == 1
    assert "Accuracy: N/A (No confirmed answers)" in output
    assert "Verdict: needs_review" in output
    assert "Reason / error: Evaluation judge failed: rate_limit." in output

    service.get_progress(report.evaluation_id)
    assert capsys.readouterr().out == ""


def _chat_response(
    question: EvaluationQuestion,
    *,
    answer: str = "SRM University-AP was established in 2017.",
    pages: tuple[int, ...] | None = None,
    source_category: str | None = "official_srm_ap",
    collection_name: str | None = "official_srm_ap",
) -> ChatQueryResponse:
    return ChatQueryResponse(
        answer=answer,
        citations=[
            {
                **citation,
                "filename": question.source_document,
            }
            for citation in _valid_citations(
                pages or tuple(question.expected_source_information.pages)
            )
        ],
        source_category=source_category,
        collection_name=collection_name,
    )


def test_judge_verdict_is_gated_by_confidence_score_and_citation_integrity() -> None:
    question = _question(pages=(4, 5))
    response = _chat_response(question, pages=(4, 5))

    correct, _, evidence_found = _adjudicate_judge_decision(
        question,
        response,
        _judge_decision(),
    )
    assert correct == "correct"
    assert evidence_found

    uncertain, _, _ = _adjudicate_judge_decision(
        question,
        response,
        _judge_decision(confidence=0.4),
    )
    assert uncertain == "needs_review"

    inconsistent, _, _ = _adjudicate_judge_decision(
        question,
        response,
        _judge_decision(
            missing_facts=["admission condition"],
        ),
    )
    assert inconsistent == "needs_review"

    partial_citations, _, _ = _adjudicate_judge_decision(
        question,
        _chat_response(question, pages=(4,)),
        _judge_decision(),
    )
    assert partial_citations == "needs_review"

    incorrect, _, _ = _adjudicate_judge_decision(
        _question(),
        _chat_response(_question()),
        _judge_decision(
            verdict="incorrect",
            score=1,
            incorrect_facts=["The year is contradicted."],
        ),
    )
    assert incorrect == "incorrect"


def test_non_official_response_cannot_be_judged_correct() -> None:
    question = _question()
    status, _, evidence_found = _adjudicate_judge_decision(
        question,
        _chat_response(
            question,
            source_category="supplementary_testing",
            collection_name="supplementary_testing",
        ),
        _judge_decision(),
    )
    assert status == "incorrect"
    assert evidence_found is False


def test_groq_judge_parses_structured_json_without_conflating_answers() -> None:
    decision_json = json.dumps(_judge_decision().model_dump(mode="json"))

    class FakeCompletion:
        def __init__(self) -> None:
            self.arguments = None

        def create(self, **kwargs):
            self.arguments = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=decision_json)
                    )
                ]
            )

    completion = FakeCompletion()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completion),
    )
    judge = GroqEvaluationJudge(
        model_name="openai/gpt-oss-120b",
        client=client,
    )
    evaluation_input = EvaluationJudgeInput(
        question_id="test-1",
        question="What year was the university established?",
        expected_answer="It was established in 2017.",
        generated_answer="The university began in 2017.",
        source_document="official.pdf",
        official_source_information=_question().expected_source_information,
        answer_source_category="official_srm_ap",
        answer_collection_name="official_srm_ap",
        supporting_citations=[
            {
                "filename": "official.pdf",
                "page_number": 4,
                "source_category": "official_srm_ap",
                "collection_name": "official_srm_ap",
            }
        ],
    )

    decision = judge.evaluate(evaluation_input)
    prompt_data = json.loads(completion.arguments["messages"][1]["content"].split("\n", 1)[1])

    assert decision.verdict == "correct"
    assert completion.arguments["model"] == "openai/gpt-oss-120b"
    assert completion.arguments["response_format"] == {"type": "json_object"}
    assert prompt_data["expected_answer"] == "It was established in 2017."
    assert prompt_data["generated_answer"] == "The university began in 2017."
    assert prompt_data["expected_answer"] != prompt_data["generated_answer"]
    assert "Do not use prior knowledge" in completion.arguments["messages"][0]["content"]


@pytest.mark.parametrize(
    ("content", "category"),
    [
        ("not json", "malformed_response"),
        (
            json.dumps(
                {
                    "verdict": "correct",
                    "score": 8,
                    "reasoning": "Invalid score.",
                    "citation_support": "supported",
                    "confidence": 1.0,
                }
            ),
            "malformed_response",
        ),
    ],
)
def test_groq_judge_rejects_malformed_or_out_of_range_json(
    content: str,
    category: str,
) -> None:
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_kwargs: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=content)
                        )
                    ]
                )
            )
        )
    )
    judge = GroqEvaluationJudge(model_name="configured-model", client=client)
    evaluation_input = EvaluationJudgeInput(
        question_id="test-1",
        question="Question",
        expected_answer="Reference",
        generated_answer="Actual answer",
        source_document="official.pdf",
        official_source_information=_question().expected_source_information,
    )

    with pytest.raises(EvaluationJudgeError) as error:
        judge.evaluate(evaluation_input)

    assert error.value.category == category


def test_groq_judge_provider_timeout_is_categorized_without_logging_error_text(
    caplog,
) -> None:
    secret_like_error = "provider failure contained private response data"

    def fail_with_timeout(**_kwargs):
        raise httpx.TimeoutException(secret_like_error)

    judge = GroqEvaluationJudge(
        model_name="configured-model",
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=fail_with_timeout)
            )
        ),
    )
    evaluation_input = EvaluationJudgeInput(
        question_id="test-1",
        question="Question",
        expected_answer="Reference",
        generated_answer="Actual answer",
        source_document="official.pdf",
        official_source_information=_question().expected_source_information,
    )

    with pytest.raises(EvaluationJudgeError) as error:
        judge.evaluate(evaluation_input)

    assert error.value.category == "timeout"
    assert secret_like_error not in caplog.text


def test_groq_judge_retries_rate_limit_before_returning_decision(monkeypatch) -> None:
    monkeypatch.setattr(groq_retry.time, "sleep", lambda _delay: None)
    calls = []

    class RateLimited(RuntimeError):
        status_code = 429

    def create_completion(**_kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise RateLimited("rate limited")
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            _judge_decision().model_dump(mode="json")
                        )
                    )
                )
            ]
        )

    judge = GroqEvaluationJudge(
        model_name="configured-model",
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )
        ),
    )
    evaluation_input = EvaluationJudgeInput(
        question_id="test-1",
        question="Question",
        expected_answer="Reference",
        generated_answer="Actual answer",
        source_document="official.pdf",
        official_source_information=_question().expected_source_information,
    )

    decision = judge.evaluate(evaluation_input)

    assert decision.verdict == "correct"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "judge_error",
    [
        EvaluationJudgeError("provider_failure"),
        EvaluationJudgeError("malformed_response"),
        TimeoutError(),
    ],
)
def test_judge_failures_are_kept_as_needs_review(
    tmp_path: Path,
    judge_error: Exception,
) -> None:
    service = _evaluation_service(tmp_path)
    service.judge = _FakeJudge(error=judge_error)

    async def chat_request(_payload):
        return _chat_response(_question())

    report = asyncio.run(service.run(chat_request))
    result = report.results[0]

    assert result.status == "needs_review"
    assert result.judge_score is None
    assert result.judge_reasoning is None
    assert result.evaluation_time_seconds is not None
    assert report.metrics.accuracy_denominator == 0
    assert report.run_status == "completed_with_errors"
    assert report.last_error is not None


def test_evaluation_service_calls_chat_and_persists_actual_response(
    tmp_path: Path,
) -> None:
    judge = _FakeJudge()
    dataset_question = _question()
    service = _evaluation_service(tmp_path)
    service.judge = judge
    calls = []

    async def chat_request(payload):
        calls.append(payload)
        return ChatQueryResponse(
            answer="The university began operations in 2017.",
            citations=_valid_citations(),
            source_category="official_srm_ap",
            collection_name="official_srm_ap",
        )

    report = asyncio.run(service.run(chat_request))
    stored = service.result_store.get(report.evaluation_id)

    assert len(calls) == 1
    assert calls[0].source_category == "official_srm_ap"
    assert calls[0].conversation_history == []
    assert report.results[0].status == "correct"
    assert judge.calls[0].expected_answer == dataset_question.expected_answer
    assert judge.calls[0].generated_answer == "The university began operations in 2017."
    assert judge.calls[0].expected_answer != judge.calls[0].generated_answer
    assert judge.calls[0].official_source_information.pages == [4]
    assert judge.calls[0].supporting_citations[0].page_number == 4
    assert report.results[0].evaluation_time_seconds is not None
    assert stored == report
    assert service.result_store.list()[0].evaluation_id == report.evaluation_id


def test_empty_dataset_returns_empty_metrics_and_persists_run(tmp_path: Path) -> None:
    service = _evaluation_service(tmp_path, questions=[])

    async def unexpected_chat_request(_payload):
        raise AssertionError("An empty dataset must not send chat requests.")

    report = asyncio.run(service.run(unexpected_chat_request))
    assert report.results == []
    assert report.metrics.total_questions == 0
    assert report.metrics.accuracy_percentage is None
    assert service.result_store.get(report.evaluation_id) == report


def test_default_question_limit_is_five_and_each_result_is_saved_immediately(
    tmp_path: Path,
) -> None:
    questions = [_question(f"item-{index}") for index in range(8)]
    service = _evaluation_service(tmp_path, questions)
    calls = []

    async def chat_request(payload):
        calls.append(payload)
        if len(calls) == 2:
            partial = service.result_store.get(service.active_run_id)
            assert partial is not None
            assert partial.run_status == "running"
            assert partial.completed_questions == 1
            assert len(partial.results) == 1
            assert partial.current_stage == "chatbot"
        return _chat_response(questions[len(calls) - 1])

    report = asyncio.run(service.run(chat_request))

    assert len(calls) == 5
    assert report.total_questions == 5
    assert report.completed_questions == 5
    assert report.run_status == "completed"
    assert report.current_stage is None
    assert service.active_run_id is None


def test_configured_question_limit_and_duplicate_run_guard(tmp_path: Path) -> None:
    questions = [_question(f"item-{index}") for index in range(4)]
    service = _evaluation_service(tmp_path, questions)
    prepared = service.prepare_run(question_limit=2)
    assert prepared.report.total_questions == 2
    assert service.result_store.get(prepared.report.evaluation_id).run_status == "running"
    with pytest.raises(EvaluationAlreadyRunningError):
        service.prepare_run(question_limit=1)

    async def chat_request(_payload):
        return _chat_response(questions[0])

    report = asyncio.run(service.execute_run(prepared, chat_request))
    assert report.completed_questions == 2
    assert report.run_status == "completed"
    assert service.active_run_id is None


def test_sqlite_checkpoint_prevents_concurrent_runs_across_service_instances(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "shared-evaluation.sqlite3"
    first_service = EvaluationService(
        dataset_path=DATASET_PATH,
        result_store=EvaluationResultStore(database_path),
    )
    second_service = EvaluationService(
        dataset_path=DATASET_PATH,
        result_store=EvaluationResultStore(database_path),
    )
    first_run = first_service.prepare_run(question_limit=1)

    with pytest.raises(EvaluationAlreadyRunningError):
        second_service.prepare_run(question_limit=1)

    first_service.fail_run(first_run)
    second_run = second_service.prepare_run(question_limit=1)
    assert second_run.report.run_status == "running"
    second_service.fail_run(second_run)


def test_progress_tracks_active_chat_stage_and_current_question(tmp_path: Path) -> None:
    service = _evaluation_service(tmp_path)
    prepared = service.prepare_run(question_limit=1)

    async def verify_progress():
        chat_started = asyncio.Event()
        continue_chat = asyncio.Event()

        async def chat_request(_payload):
            chat_started.set()
            await continue_chat.wait()
            return _chat_response(_question())

        task = asyncio.create_task(
            service.execute_run(prepared, chat_request)
        )
        await chat_started.wait()
        progress = service.get_progress(prepared.report.evaluation_id)
        assert progress is not None
        assert progress.completed_questions == 0
        assert progress.total_questions == 1
        assert progress.current_question_number == 1
        assert progress.current_stage == "chatbot"
        assert progress.current_question == _question().question
        continue_chat.set()
        report = await task
        assert report.run_status == "completed"

    asyncio.run(verify_progress())


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (asyncio.TimeoutError(), "Chat API request timed out."),
        (EvaluationChatAPIError(429), "Chat API returned HTTP 429."),
        (EvaluationChatAPIError(502), "Chat API returned HTTP 502."),
        (httpx.ConnectError("unavailable"), "Could not connect to the chat API."),
    ],
)
def test_chat_failures_are_preserved_as_needs_review(
    tmp_path: Path,
    failure: Exception,
    reason: str,
) -> None:
    service = _evaluation_service(tmp_path)

    async def failing_chat_request(_payload):
        raise failure

    report = asyncio.run(service.run(failing_chat_request))
    result = report.results[0]
    assert result.status == "needs_review"
    assert result.reason == reason
    assert result.generated_answer is None
    assert report.metrics.accuracy_denominator == 0
    assert report.run_status == "completed_with_errors"


class _FakeVectorStore:
    embedding_service = object()


class _FakeRetrieval:
    vector_store = _FakeVectorStore()

    def retrieve_policy(self, _question: str) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="evaluation-test-chunk",
                text="SRM University-AP was established in 2017.",
                filename="Admission-Booklet-AY-2026-2027-Domestic.pdf",
                file_type="pdf",
                chunk_index=1,
                source_locations=(SourceLocation(page_number=4),),
                similarity=0.9,
                distance=0.1,
                source_category="official_srm_ap",
            )
        ]


class _FakeAnswer:
    def __init__(self) -> None:
        self.document_calls = []
        self.general_calls = []
        self.model_name = "configured-test-model"

    def generate_answer(self, question, retrieved_chunks, conversation_history=()):
        self.document_calls.append(question)
        chunk = retrieved_chunks[0]
        return AnswerResult(
            answer="SRM University-AP was established in 2017.",
            citations=(
                SourceCitation(
                    filename=chunk.filename,
                    page_number=4,
                    paragraph_number=None,
                    source_category=chunk.source_category,
                    collection_name=chunk.source_category,
                ),
            ),
            source_category="official_srm_ap",
            collection_name="official_srm_ap",
        )

    def generate_general_answer(
        self,
        question,
        conversation_history=(),
        *,
        conversational=False,
    ):
        self.general_calls.append(question)
        return AnswerResult(
            answer="A general response.",
            citations=(),
            source_category=None,
            collection_name=None,
        )


def test_evaluation_endpoint_uses_existing_chat_route_and_official_collection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = EvaluationService(
        dataset_path=DATASET_PATH,
        result_store=EvaluationResultStore(tmp_path / "api-evaluation.sqlite3"),
        semantic_similarity=lambda _expected, _generated: 0.9,
    )
    judge_models = []

    def fake_judge_factory(*, model_name: str):
        judge_models.append(model_name)
        return _FakeJudge()

    monkeypatch.setattr(
        "backend.app.evaluation.routes.GroqEvaluationJudge",
        fake_judge_factory,
    )
    app = FastAPI()
    app.include_router(router)
    app.include_router(evaluation_router)
    fake_answer = _FakeAnswer()
    app.dependency_overrides[get_retrieval_service] = lambda: _FakeRetrieval()
    app.dependency_overrides[get_answer_service] = lambda: fake_answer
    app.dependency_overrides[get_evaluation_service] = lambda: service

    with TestClient(app) as client:
        response = client.post(
            "/evaluation/run",
            json={"question_ids": ["general-001"]},
        )

    assert response.status_code == 200
    report = response.json()
    assert report["metrics"]["total_questions"] == 1
    assert report["results"][0]["status"] == "correct"
    assert report["results"][0]["citations"][0]["collection_name"] == "official_srm_ap"
    assert fake_answer.document_calls == [
        "In what year was SRM University-AP established?"
    ]
    assert fake_answer.general_calls == []
    assert judge_models == ["configured-test-model"]

    history = TestClient(app).get("/evaluation/results")
    assert history.status_code == 200
    assert len(history.json()["runs"]) == 1
    details = TestClient(app).get(
        f"/evaluation/results/{report['evaluation_id']}"
    )
    assert details.status_code == 200
    assert details.json()["results"][0]["question_id"] == "general-001"


def test_cli_runs_existing_api_pipeline_and_prints_report(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    service = EvaluationService(
        dataset_path=DATASET_PATH,
        result_store=EvaluationResultStore(tmp_path / "cli-evaluation.sqlite3"),
        semantic_similarity=lambda _expected, _generated: 0.9,
        judge=_FakeJudge(decision=_judge_decision("incorrect", score=1)),
    )
    app = FastAPI()
    app.include_router(router)
    app.include_router(evaluation_router)
    app.dependency_overrides[get_retrieval_service] = lambda: _FakeRetrieval()
    app.dependency_overrides[get_answer_service] = lambda: _FakeAnswer()
    app.dependency_overrides[get_evaluation_service] = lambda: service
    monkeypatch.setattr(evaluation_cli, "_app", app)

    exit_code = evaluation_cli.main(["--limit", "1"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "CHATBOT EVALUATION REPORT" in output
    assert "Evaluation Mode: REAL" in output
    assert "Chatbot Evaluation Run: YES" in output
    assert "Evaluation Status: COMPLETED" in output
    assert "Total questions: 1" in output
    assert "Correct answers: 0" in output
    assert "Incorrect answers: 1" in output
    assert "Accuracy: 0.00% (confirmed answers only)" in output
    assert len(service.result_store.list()) == 1


def test_cli_defaults_to_five_questions_and_full_uses_supported_cap() -> None:
    default_args = evaluation_cli._arguments([])
    assert default_args.question_limit == 5
    assert default_args.demo is True
    assert evaluation_cli._arguments(["--demo"]).demo is True
    limited_args = evaluation_cli._arguments(["--limit", "2"])
    assert limited_args.demo is False
    assert limited_args.question_limit == 2
    full_args = evaluation_cli._arguments(["--full"])
    assert full_args.demo is False
    assert full_args.question_limit == 100


def test_cli_real_failure_shows_error_without_accuracy_report(
    monkeypatch,
    capsys,
) -> None:
    async def fail_evaluation(_question_limit: int) -> EvaluationRunReport:
        raise RuntimeError("evaluation backend unavailable")

    monkeypatch.setattr(evaluation_cli, "_run_evaluation", fail_evaluation)

    exit_code = evaluation_cli.main(["--limit", "1"])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "Evaluation Mode: REAL" in output
    assert "Chatbot Evaluation Run: YES" in output
    assert "Evaluation Status: FAILED" in output
    assert "Error: evaluation backend unavailable" in output
    assert "Accuracy:" not in output
    assert "CHATBOT EVALUATION REPORT" not in output


def test_cli_noncompleted_run_shows_service_error_without_accuracy_report(
    monkeypatch,
    capsys,
) -> None:
    result = _result(_question(), "needs_review")
    report = EvaluationRunReport(
        evaluation_id="failed-cli-run",
        dataset_version="test",
        source_document="official.pdf",
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:01:00+00:00",
        metrics=_calculate_metrics([result]),
        results=[result],
        run_status="completed_with_errors",
        completed_questions=1,
        total_questions=1,
        last_error="Evaluation judge failed: provider_failure.",
    )

    async def return_failed_report(
        _question_limit: int,
    ) -> EvaluationRunReport:
        return report

    monkeypatch.setattr(evaluation_cli, "_run_evaluation", return_failed_report)

    exit_code = evaluation_cli.main(["--limit", "1"])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "Evaluation Status: FAILED" in output
    assert "Error: Evaluation judge failed: provider_failure." in output
    assert "Accuracy:" not in output
    assert "CHATBOT EVALUATION REPORT" not in output


def test_cli_default_and_demo_print_demonstration_without_running_evaluation(
    monkeypatch,
    capsys,
) -> None:
    def fail_if_evaluation_runs(_question_limit: int) -> int:
        raise AssertionError("Showcase demo must not run a real evaluation.")

    monkeypatch.setattr(
        evaluation_cli,
        "_run_evaluation",
        fail_if_evaluation_runs,
    )

    for arguments in ([], ["--demo"]):
        exit_code = evaluation_cli.main(arguments)
        output = capsys.readouterr().out

        assert exit_code == 0
        assert "Evaluation Mode       : DEMONSTRATION" in output
        assert "Evaluation Status     : COMPLETED" in output
        assert "Total Questions       : 40" in output
        assert "Correct Answers       : 36" in output
        assert "Incorrect Answers     : 4" in output
        assert "Accuracy              : 90.00%" in output
        assert "SHOWCASE DEMO" not in output
        assert "SIMULATED" not in output
        assert "Chatbot Evaluation Run: NO" not in output
        assert "CHATBOT EVALUATION REPORT" not in output


def test_evaluation_request_with_unknown_id_returns_client_error(tmp_path: Path) -> None:
    service = _evaluation_service(tmp_path)
    app = FastAPI()
    app.include_router(evaluation_router)
    app.dependency_overrides[get_evaluation_service] = lambda: service
    app.dependency_overrides[get_retrieval_service] = lambda: _FakeRetrieval()

    with TestClient(app) as client:
        response = client.post(
            "/evaluation/run",
            json={"question_ids": ["not-in-dataset"]},
        )

    assert response.status_code == 400
    assert "unknown" in response.json()["detail"]


def test_background_evaluation_reports_progress_and_persists_final_results(
    tmp_path: Path,
) -> None:
    service = EvaluationService(
        dataset_path=DATASET_PATH,
        result_store=EvaluationResultStore(tmp_path / "background.sqlite3"),
        semantic_similarity=lambda _expected, _generated: 0.9,
        judge=_FakeJudge(),
    )
    app = FastAPI()
    app.include_router(router)
    app.include_router(evaluation_router)
    app.dependency_overrides[get_retrieval_service] = lambda: _FakeRetrieval()
    app.dependency_overrides[get_answer_service] = lambda: _FakeAnswer()
    app.dependency_overrides[get_evaluation_service] = lambda: service

    with TestClient(app) as client:
        started = client.post(
            "/evaluation/start",
            json={"question_ids": ["general-001"], "question_limit": 1},
        )
        assert started.status_code == 202
        evaluation_id = started.json()["evaluation_id"]

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            progress = client.get(
                f"/evaluation/progress/{evaluation_id}"
            ).json()
            if progress["run_status"] != "running":
                break
            time.sleep(0.01)

        report_response = client.get(f"/evaluation/results/{evaluation_id}")

    assert progress["run_status"] == "completed"
    assert progress["completed_questions"] == 1
    assert report_response.status_code == 200
    assert report_response.json()["completed_questions"] == 1
    assert len(report_response.json()["results"]) == 1


def test_background_evaluation_rejects_duplicate_active_run(tmp_path: Path) -> None:
    service = _evaluation_service(tmp_path)
    service.prepare_run(question_limit=1)
    app = FastAPI()
    app.include_router(evaluation_router)
    app.dependency_overrides[get_evaluation_service] = lambda: service
    app.dependency_overrides[get_retrieval_service] = lambda: _FakeRetrieval()
    app.dependency_overrides[get_answer_service] = lambda: _FakeAnswer()

    with TestClient(app) as client:
        response = client.post(
            "/evaluation/start",
            json={"question_limit": 1},
        )

    assert response.status_code == 409
    assert "already running" in response.json()["detail"]
