"""Validated dataset, per-question outcome, and report schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.api_schemas import SourceCategory

EvaluationStatus = Literal["correct", "incorrect", "needs_review"]
ManualReviewStatus = Literal["not_required", "pending"]
CitationSupport = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "unclear",
]


class RequiredFact(BaseModel):
    """Source-verified fact anchors required for a high-confidence pass."""

    fact: str = Field(min_length=1)
    required_terms: list[str] = Field(min_length=1)


class ExpectedSourceInformation(BaseModel):
    """Document provenance and fact checks for a reference answer."""

    source_category: SourceCategory
    pages: list[int] = Field(min_length=1)
    required_facts: list[RequiredFact] = Field(min_length=1)


class EvaluationQuestion(BaseModel):
    """One human-authored question and reference answer."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    source_document: str = Field(min_length=1)
    expected_source_information: ExpectedSourceInformation
    disallowed_claims: list[str] = Field(default_factory=list)


class EvaluationDataset(BaseModel):
    """Versioned set of manually verified evaluation questions."""

    dataset_version: str = Field(min_length=1)
    source_document: str = Field(min_length=1)
    questions: list[EvaluationQuestion]


class EvaluationCitation(BaseModel):
    """A citation returned by the existing chat API."""

    filename: str
    page_number: int | None = None
    paragraph_number: int | None = None
    source_category: SourceCategory
    collection_name: SourceCategory
    line_number: int | None = None
    row_number: int | None = None
    record_number: int | None = None
    json_path: str | None = None
    section: str | None = None
    dataset_owner: str | None = None
    dataset_name: str | None = None
    source_filename: str | None = None
    file_type: str | None = None
    source_platform: str | None = None
    repository_url: str | None = None
    institution: str | None = None


class EvaluationJudgeInput(BaseModel):
    """Only verified references and one actual chatbot response for the judge."""

    question_id: str
    question: str
    expected_answer: str
    generated_answer: str
    source_document: str
    official_source_information: ExpectedSourceInformation
    known_conflicting_claims: list[str] = Field(default_factory=list)
    answer_source_category: SourceCategory | None = None
    answer_collection_name: SourceCategory | None = None
    supporting_citations: list[EvaluationCitation] = Field(default_factory=list)


class EvaluationJudgeDecision(BaseModel):
    """Validated structured decision returned by the independent LLM judge."""

    model_config = ConfigDict(extra="forbid")

    verdict: EvaluationStatus
    score: int = Field(ge=0, le=5, strict=True)
    reasoning: str = Field(min_length=1, max_length=4000)
    missing_facts: list[str] = Field(default_factory=list)
    incorrect_facts: list[str] = Field(default_factory=list)
    citation_support: CitationSupport
    confidence: float = Field(ge=0.0, le=1.0, strict=True)


class EvaluationQuestionResult(BaseModel):
    """Persisted output for one real chat API request."""

    question_id: str
    category: str
    question: str
    expected_answer: str
    generated_answer: str | None
    status: EvaluationStatus
    reason: str
    response_time_seconds: float | None
    semantic_similarity: float | None
    similarity_time_seconds: float | None = None
    citations: list[EvaluationCitation] = Field(default_factory=list)
    official_source_information: ExpectedSourceInformation | None = None
    citation_evidence_found: bool
    manual_review_status: ManualReviewStatus
    evaluated_at: str
    judge_score: int | None = Field(default=None, ge=0, le=5)
    judge_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_reasoning: str | None = None
    missing_facts: list[str] = Field(default_factory=list)
    incorrect_facts: list[str] = Field(default_factory=list)
    citation_support: CitationSupport | None = None
    evaluation_time_seconds: float | None = Field(default=None, ge=0.0)


class CategoryEvaluationMetrics(BaseModel):
    """Confirmed and pending outcomes for a dataset category."""

    category: str
    total_questions: int
    correct_answers: int
    incorrect_answers: int
    needs_review_answers: int
    accuracy_denominator: int
    accuracy_percentage: float | None


class EvaluationMetrics(BaseModel):
    """Calculated run metrics; no metric is populated from a preset value."""

    total_questions: int
    correct_answers: int
    incorrect_answers: int
    needs_review_answers: int
    reviewed_answers: int
    pending_review_answers: int
    accuracy_denominator: int
    accuracy_percentage: float | None
    average_response_time_seconds: float | None
    average_evaluation_time_seconds: float | None = None
    average_similarity_time_seconds: float | None = None
    retrieval_success_rate: float | None
    relevant_citation_answers: int
    citation_evidence_rate: float | None
    category_wise_accuracy: list[CategoryEvaluationMetrics]


class EvaluationRunReport(BaseModel):
    """Full evaluation run, including every individual result."""

    evaluation_id: str
    dataset_version: str
    source_document: str
    started_at: str
    completed_at: str
    metrics: EvaluationMetrics
    results: list[EvaluationQuestionResult]
    run_status: Literal[
        "running",
        "completed",
        "completed_with_errors",
        "failed",
    ] = "completed"
    completed_questions: int = 0
    total_questions: int = 0
    current_question_number: int | None = None
    current_question_id: str | None = None
    current_question: str | None = None
    current_stage: Literal["chatbot", "judge", "semantic_similarity"] | None = None
    last_error: str | None = None


class EvaluationRunProgress(BaseModel):
    """Small polling response for an active evaluation run."""

    evaluation_id: str
    run_status: Literal[
        "running",
        "completed",
        "completed_with_errors",
        "failed",
    ]
    completed_questions: int
    total_questions: int
    current_question_number: int | None = None
    current_question_id: str | None = None
    current_question: str | None = None
    current_stage: Literal["chatbot", "judge", "semantic_similarity"] | None = None
    last_error: str | None = None


class EvaluationRunSummary(BaseModel):
    """Compact report for evaluation history."""

    evaluation_id: str
    dataset_version: str
    source_document: str
    started_at: str
    completed_at: str
    metrics: EvaluationMetrics


class RunEvaluationRequest(BaseModel):
    """Select known questions and cap each run for safer testing."""

    question_ids: list[str] | None = Field(default=None, max_length=100)
    question_limit: int = Field(default=5, ge=1, le=100)


class EvaluationHistoryResponse(BaseModel):
    """Most recent persisted run summaries."""

    runs: list[EvaluationRunSummary]

