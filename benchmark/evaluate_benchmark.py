"""Evaluate one completed SRM AP benchmark run with the existing Groq judge."""

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, TextIO

from pydantic import ValidationError

from benchmark.run_benchmark import DatasetError, load_questions
from backend.app.evaluation.evaluation_judge import (
    EvaluationJudge,
    EvaluationJudgeError,
    GroqEvaluationJudge,
)
from backend.app.evaluation.evaluation_schemas import (
    EvaluationCitation,
    EvaluationJudgeDecision,
    EvaluationJudgeInput,
    ExpectedSourceInformation,
    RequiredFact,
)
from backend.app.services.answer_service import DEFAULT_GROQ_MODEL

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARK_DIR / "results"
EXPECTED_COUNT = 50
COLLEGE = "SRM_AP"
SOURCE_CATEGORY = "official_srm_ap"
FAITHFULNESS_UNAVAILABLE = (
    "Unavailable: /chat/query did not return retrieved context. "
    "Citation metadata is not evidence text."
)
CONTEXT_RELEVANCE_UNAVAILABLE = (
    "Unavailable: retrieved context was not returned by /chat/query."
)

CSV_COLUMNS = [
    "question_id",
    "college",
    "category",
    "question",
    "reference_answer",
    "generated_answer",
    "source_title",
    "source_page",
    "citation_info",
    "citation_count",
    "judge_status",
    "correctness_verdict",
    "correctness_score_0_to_5",
    "judge_confidence",
    "judge_reasoning",
    "missing_facts",
    "incorrect_facts",
    "judge_citation_support",
    "faithfulness_score_1_to_5",
    "faithfulness_status",
    "context_relevance_score",
    "context_relevance_status",
    "judge_error_category",
    "error",
]


class InputRunError(ValueError):
    """Raised when an input file is not the completed SRM AP run requested."""


@dataclass(frozen=True)
class EvaluationOutputPaths:
    jsonl: Path
    csv: Path
    summary: Path


@dataclass
class ResumeEntry:
    record: dict[str, Any]
    original_jsonl_line: str | None


def load_completed_run(input_path: Path) -> list[dict[str, Any]]:
    """Load exactly the completed 50-question SRM run and verify dataset fields."""
    resolved_path = input_path.resolve()
    resolved_results_dir = RESULTS_DIR.resolve()
    if resolved_results_dir not in resolved_path.parents:
        raise InputRunError("Input JSONL must be inside benchmark/results/.")
    if not resolved_path.is_file():
        raise InputRunError(f"Input JSONL does not exist: {resolved_path}")

    records: list[dict[str, Any]] = []
    try:
        with resolved_path.open(encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise InputRunError(
                        f"Invalid JSON at input line {line_number}."
                    ) from error
                if not isinstance(record, dict):
                    raise InputRunError(
                        f"Input line {line_number} must be a JSON object."
                    )
                records.append(record)
    except OSError as error:
        raise InputRunError(f"Unable to read input JSONL: {error}") from error

    return load_completed_records(records)


def load_completed_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate in-memory run rows against the SRM CSV before judging."""
    if len(records) != EXPECTED_COUNT:
        raise InputRunError(
            f"Expected exactly {EXPECTED_COUNT} result rows; found {len(records)}."
        )

    questions = load_questions("srm_ap")
    expected_ids = [question["question_id"] for question in questions]
    actual_ids = [record.get("question_id") for record in records]
    if actual_ids != expected_ids:
        raise InputRunError("Input IDs must be the ordered SRM001-SRM050 sequence.")

    run_ids = {record.get("run_id") for record in records}
    if len(run_ids) != 1:
        raise InputRunError("Input rows must belong to one benchmark run.")
    if not isinstance(next(iter(run_ids)), str) or not next(iter(run_ids)):
        raise InputRunError("Input rows must include a non-empty run_id.")

    for record, question in zip(records, questions):
        if record.get("college") != COLLEGE:
            raise InputRunError("Only SRM AP results can be evaluated by this script.")
        if record.get("status") != "completed":
            raise InputRunError(
                f"{record['question_id']} is not a completed RAG result."
            )
        if record.get("request_source_category") != SOURCE_CATEGORY:
            raise InputRunError(
                f"{record['question_id']} did not use the official SRM AP collection."
            )
        if not isinstance(record.get("generated_answer"), str):
            raise InputRunError(
                f"{record['question_id']} has no generated answer."
            )
        citations = record.get("citations")
        if not isinstance(citations, list) or any(
            not isinstance(citation, dict) for citation in citations
        ):
            raise InputRunError(
                f"{record['question_id']} has an invalid citations field."
            )
        if (
            record.get("retrieved_context_available") is not False
            or record.get("retrieved_context") is not None
        ):
            raise InputRunError(
                f"{record['question_id']} does not match the context-free API output."
            )
        for field in (
            "question_id",
            "college",
            "category",
            "question",
            "reference_answer",
            "source_title",
            "source_url",
            "source_page",
            "answerable",
            "verified_by",
            "verification_date",
        ):
            if record.get(field) != question[field]:
                raise InputRunError(
                    f"{record['question_id']} does not match the source CSV field "
                    f"{field}."
                )
    return records


def build_judge_input(record: dict[str, Any]) -> EvaluationJudgeInput:
    """Adapt benchmark fields to the existing evaluation judge schema."""
    try:
        source_page = int(record["source_page"])
    except (KeyError, TypeError, ValueError) as error:
        raise InputRunError(
            f"{record.get('question_id', 'Question')} has an invalid source page."
        ) from error

    reference_answer = record["reference_answer"]
    try:
        citations = [
            EvaluationCitation.model_validate(citation)
            for citation in record["citations"]
        ]
        return EvaluationJudgeInput(
            question_id=record["question_id"],
            question=record["question"],
            expected_answer=reference_answer,
            generated_answer=record["generated_answer"],
            source_document=record["source_title"],
            official_source_information=ExpectedSourceInformation(
                source_category=SOURCE_CATEGORY,
                pages=[source_page],
                required_facts=[
                    RequiredFact(
                        fact=reference_answer,
                        required_terms=[reference_answer],
                    )
                ],
            ),
            known_conflicting_claims=[],
            answer_source_category=record.get("response_source_category"),
            answer_collection_name=record.get("response_collection_name"),
            supporting_citations=citations,
        )
    except ValidationError as error:
        raise InputRunError(
            f"{record.get('question_id', 'Question')} has invalid judge input fields."
        ) from error


def _citation_info(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return "No citations returned"
    formatted = []
    for citation in citations:
        filename = citation.get("filename") or "Unknown document"
        page = citation.get("page_number")
        location = f"page {page}" if page is not None else "page not supplied"
        category = citation.get("source_category") or "source category not supplied"
        formatted.append(f"{filename} ({location}; {category})")
    return " | ".join(formatted)


def _csv_record(
    source: dict[str, Any],
    evaluated: dict[str, Any],
) -> dict[str, Any]:
    judgment = evaluated["llm_judge"]
    return {
        "question_id": source["question_id"],
        "college": source["college"],
        "category": source["category"],
        "question": source["question"],
        "reference_answer": source["reference_answer"],
        "generated_answer": source["generated_answer"],
        "source_title": source["source_title"],
        "source_page": source["source_page"],
        "citation_info": _citation_info(source["citations"]),
        "citation_count": len(source["citations"]),
        "judge_status": judgment["status"],
        "correctness_verdict": judgment.get("verdict"),
        "correctness_score_0_to_5": judgment.get("score_0_to_5"),
        "judge_confidence": judgment.get("confidence"),
        "judge_reasoning": judgment.get("reasoning"),
        "missing_facts": "; ".join(judgment.get("missing_facts", [])),
        "incorrect_facts": "; ".join(judgment.get("incorrect_facts", [])),
        "judge_citation_support": judgment.get("citation_support"),
        "faithfulness_score_1_to_5": None,
        "faithfulness_status": FAITHFULNESS_UNAVAILABLE,
        "context_relevance_score": None,
        "context_relevance_status": CONTEXT_RELEVANCE_UNAVAILABLE,
        "judge_error_category": judgment.get("error_category"),
        "error": judgment.get("error"),
    }


def _evaluated_record(
    source: dict[str, Any],
    *,
    model_name: str,
    elapsed_seconds: float,
    decision: EvaluationJudgeDecision | None = None,
    error: EvaluationJudgeError | None = None,
    retry_count: int | None = None,
) -> dict[str, Any]:
    if decision is None:
        assert error is not None
        judgment: dict[str, Any] = {
            "status": "failed",
            "error_category": error.category,
            "error": str(error),
        }
        retry_after_at = _retry_after_at(error)
        if retry_after_at is not None:
            judgment["retry_after_at"] = retry_after_at
    else:
        judgment = {
            "status": "completed",
            "verdict": decision.verdict,
            "score_0_to_5": decision.score,
            "reasoning": decision.reasoning,
            "missing_facts": decision.missing_facts,
            "incorrect_facts": decision.incorrect_facts,
            "citation_support": decision.citation_support,
            "confidence": decision.confidence,
        }

    judgment["model"] = model_name
    judgment["elapsed_seconds"] = round(elapsed_seconds, 3)
    if retry_count is not None:
        judgment["retry_count"] = retry_count
    return {
        **source,
        "llm_judge": judgment,
        "context_dependent_metrics": {
            "retrieved_context_available": False,
            "faithfulness_score_1_to_5": None,
            "faithfulness_status": FAITHFULNESS_UNAVAILABLE,
            "context_relevance_score": None,
            "context_relevance_status": CONTEXT_RELEVANCE_UNAVAILABLE,
        },
    }


def _summarize(
    records: list[dict[str, Any]],
    evaluated_records: list[dict[str, Any]],
    *,
    model_name: str,
    input_path: Path,
) -> dict[str, Any]:
    judgments = [record["llm_judge"] for record in evaluated_records]
    completed = [
        judgment for judgment in judgments if judgment["status"] == "completed"
    ]
    verdict_counts = Counter(judgment["verdict"] for judgment in completed)
    score_counts = Counter(str(judgment["score_0_to_5"]) for judgment in completed)
    citation_support_counts = Counter(
        judgment["citation_support"] for judgment in completed
    )
    scores = [judgment["score_0_to_5"] for judgment in completed]
    confidences = [judgment["confidence"] for judgment in completed]
    citation_bearing_rows = sum(bool(record["citations"]) for record in records)

    if len(evaluated_records) == len(records):
        run_status = "completed" if len(completed) == len(records) else "completed_with_errors"
    else:
        run_status = "failed"

    return {
        "evaluation_run_id": evaluated_records[0]["llm_judge"].get(
            "evaluation_run_id"
        ),
        "input_file": str(input_path),
        "input_run_id": records[0]["run_id"],
        "college": COLLEGE,
        "dataset": "srm_ap_questions_50.csv",
        "reference_data_status": (
            "AI-assisted and source-grounded; no human verification is claimed."
        ),
        "judge": "GroqEvaluationJudge",
        "judge_model": model_name,
        "judge_score_definition": (
            "Existing judge schema score (0-5), assessing correctness, "
            "completeness, contradictions, and relevance; it is not a separate "
            "rubric-only correctness subscore."
        ),
        "run_status": run_status,
        "input_questions": len(records),
        "processed_questions": len(evaluated_records),
        "completed_judgments": len(completed),
        "failed_judgments": len(evaluated_records) - len(completed),
        "unprocessed_questions": len(records) - len(evaluated_records),
        "correctness_verdict_counts": {
            verdict: verdict_counts.get(verdict, 0)
            for verdict in ("correct", "incorrect", "needs_review")
        },
        "average_judge_score_0_to_5": (
            round(sum(scores) / len(scores), 3) if scores else None
        ),
        "judge_score_counts_0_to_5": {
            str(score): score_counts.get(str(score), 0)
            for score in range(6)
        },
        "average_judge_confidence": (
            round(sum(confidences) / len(confidences), 3)
            if confidences
            else None
        ),
        "citation_support_counts": {
            support: citation_support_counts.get(support, 0)
            for support in (
                "supported",
                "partially_supported",
                "unsupported",
                "unclear",
            )
        },
        "questions_with_citations": citation_bearing_rows,
        "questions_without_citations": len(records) - citation_bearing_rows,
        "context_based_faithfulness": {
            "available_count": 0,
            "unavailable_count": len(records),
            "reason": FAITHFULNESS_UNAVAILABLE,
        },
        "context_relevance": {
            "available_count": 0,
            "unavailable_count": len(records),
            "reason": CONTEXT_RELEVANCE_UNAVAILABLE,
        },
    }


def _new_output_paths(input_path: Path) -> EvaluationOutputPaths:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_stem = f"{input_path.stem}_judge_{timestamp}"
    return EvaluationOutputPaths(
        jsonl=RESULTS_DIR / f"{output_stem}.jsonl",
        csv=RESULTS_DIR / f"{output_stem}.csv",
        summary=RESULTS_DIR / f"{output_stem}_summary.json",
    )


def _retry_after_at(error: EvaluationJudgeError) -> str | None:
    """Extract Groq's Retry-After header as an absolute UTC timestamp."""
    cause: BaseException | None = error
    while cause is not None:
        response = getattr(cause, "response", None)
        headers = getattr(response, "headers", None)
        retry_after = headers.get("retry-after") if headers is not None else None
        if retry_after is not None:
            try:
                delay = float(retry_after)
                if math.isfinite(delay):
                    retry_time = datetime.now(timezone.utc) + timedelta(
                        seconds=max(delay, 0)
                    )
                    return retry_time.isoformat()
            except (TypeError, ValueError, OverflowError):
                try:
                    retry_time = parsedate_to_datetime(str(retry_after))
                except (TypeError, ValueError, OverflowError):
                    retry_time = None
                if retry_time is not None:
                    if retry_time.tzinfo is None:
                        retry_time = retry_time.replace(tzinfo=timezone.utc)
                    return retry_time.astimezone(timezone.utc).isoformat()
        cause = cause.__cause__ or cause.__context__
    return None


def _resume_outputs(judge_jsonl: Path) -> EvaluationOutputPaths:
    return EvaluationOutputPaths(
        jsonl=judge_jsonl,
        csv=judge_jsonl.with_suffix(".csv"),
        summary=judge_jsonl.with_name(judge_jsonl.stem + "_summary.json"),
    )


def _atomic_write(
    path: Path,
    write_content: Callable[[TextIO], None],
    *,
    encoding: str,
    newline: str | None,
) -> None:
    """Replace one output atomically using a temporary file beside the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding=encoding,
            newline=newline,
        ) as temporary_file:
            write_content(temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _load_resume_entries(path: Path) -> list[ResumeEntry]:
    entries: list[ResumeEntry] = []
    try:
        with path.open(encoding="utf-8", newline="") as results_file:
            for line_number, raw_line in enumerate(results_file, start=1):
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError as error:
                    raise InputRunError(
                        f"Invalid judge JSON at line {line_number}."
                    ) from error
                if not isinstance(record, dict):
                    raise InputRunError(
                        f"Judge result line {line_number} must be a JSON object."
                    )
                entries.append(ResumeEntry(record, raw_line))
    except OSError as error:
        raise InputRunError(f"Unable to read judge JSONL: {error}") from error
    return entries


def _validate_resume_entries(
    entries: list[ResumeEntry],
    source_records: list[dict[str, Any]],
) -> None:
    if len(entries) != EXPECTED_COUNT:
        raise InputRunError(
            f"Judge JSONL must contain exactly {EXPECTED_COUNT} rows; "
            f"found {len(entries)}."
        )
    expected_ids = [record["question_id"] for record in source_records]
    actual_ids = [entry.record.get("question_id") for entry in entries]
    if actual_ids != expected_ids:
        raise InputRunError("Judge JSONL IDs must be the ordered SRM001-SRM050 sequence.")

    for entry, source in zip(entries, source_records):
        record = entry.record
        judgment = record.get("llm_judge")
        if not isinstance(judgment, dict):
            raise InputRunError(
                f"{source['question_id']} has no valid llm_judge result."
            )
        if judgment.get("status") not in {"completed", "failed"}:
            raise InputRunError(
                f"{source['question_id']} has an unsupported judge status."
            )
        if record.get("college") != COLLEGE or record.get("run_id") != source["run_id"]:
            raise InputRunError(
                f"{source['question_id']} does not belong to the SRM AP input run."
            )
        for field in (
            "question_id",
            "college",
            "category",
            "question",
            "reference_answer",
            "source_title",
            "source_url",
            "source_page",
            "answerable",
            "verified_by",
            "verification_date",
            "generated_answer",
            "citations",
            "request_source_category",
        ):
            if record.get(field) != source.get(field):
                raise InputRunError(
                    f"{source['question_id']} differs from its RAG result in {field}."
                )
        retry_count = judgment.get("retry_count", 0)
        if (
            not isinstance(retry_count, int)
            or isinstance(retry_count, bool)
            or retry_count < 0
        ):
            raise InputRunError(
                f"{source['question_id']} has an invalid retry_count."
            )
        retry_after_at = judgment.get("retry_after_at")
        if retry_after_at is not None:
            try:
                datetime.fromisoformat(str(retry_after_at).replace("Z", "+00:00"))
            except ValueError as error:
                raise InputRunError(
                    f"{source['question_id']} has an invalid retry_after_at."
                ) from error


def _write_resume_outputs(
    entries: list[ResumeEntry],
    output_paths: EvaluationOutputPaths,
    *,
    model_name: str,
    input_path: Path,
) -> dict[str, Any]:
    def write_jsonl(output: TextIO) -> None:
        for entry in entries:
            line = entry.original_jsonl_line
            if line is None:
                line = json.dumps(entry.record, ensure_ascii=False) + "\n"
                entry.original_jsonl_line = line
            elif not line.endswith(("\n", "\r")):
                line += "\n"
                entry.original_jsonl_line = line
            output.write(line)

    _atomic_write(
        output_paths.jsonl,
        write_jsonl,
        encoding="utf-8",
        newline="\n",
    )

    records = [entry.record for entry in entries]

    def write_csv(output: TextIO) -> None:
        writer = csv.DictWriter(
            output,
            fieldnames=CSV_COLUMNS,
            extrasaction="ignore",
        )
        writer.writeheader()
        for record in records:
            writer.writerow(_csv_record(record, record))

    _atomic_write(
        output_paths.csv,
        write_csv,
        encoding="utf-8-sig",
        newline="",
    )

    summary = _summarize(
        records,
        records,
        model_name=model_name,
        input_path=input_path,
    )
    summary["retry_attempts_total"] = sum(
        record["llm_judge"].get("retry_count", 0) for record in records
    )

    def write_summary(output: TextIO) -> None:
        output.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    _atomic_write(
        output_paths.summary,
        write_summary,
        encoding="utf-8",
        newline="\n",
    )
    return summary


def _retry_delay(
    *,
    configured_delay: float,
    last_call_started: float | None,
    retry_after_at: str | None,
) -> float:
    delay = 0.0
    if last_call_started is not None:
        delay = max(0.0, configured_delay - (time.monotonic() - last_call_started))
    if retry_after_at:
        retry_time = datetime.fromisoformat(
            retry_after_at.replace("Z", "+00:00")
        )
        if retry_time.tzinfo is None:
            retry_time = retry_time.replace(tzinfo=timezone.utc)
        provider_delay = max(
            0.0,
            (retry_time.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds(),
        )
        delay = max(delay, provider_delay)
    return delay


def _retry_timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def resume_existing_evaluation(
    judge_jsonl_path: Path,
    judge: EvaluationJudge,
    *,
    delay_seconds: float = 5.0,
    max_rate_limit_retries: int = 3,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Retry eligible failed judgments without reevaluating successful rows."""
    resolved_path = judge_jsonl_path.resolve()
    resolved_results_dir = RESULTS_DIR.resolve()
    if resolved_results_dir not in resolved_path.parents:
        raise InputRunError("Judge JSONL must be inside benchmark/results/.")
    if not resolved_path.is_file():
        raise InputRunError(f"Judge JSONL does not exist: {resolved_path}")
    if delay_seconds < 0:
        raise InputRunError("delay_seconds must not be negative.")
    if max_rate_limit_retries < 0:
        raise InputRunError("max_rate_limit_retries must not be negative.")

    output_paths = _resume_outputs(resolved_path)
    try:
        prior_summary = json.loads(
            output_paths.summary.read_text(encoding="utf-8")
        )
    except OSError as error:
        raise InputRunError("The judge summary needed for resuming is missing.") from error
    except json.JSONDecodeError as error:
        raise InputRunError("The existing judge summary is invalid JSON.") from error
    if not isinstance(prior_summary, dict):
        raise InputRunError("The existing judge summary must be a JSON object.")

    input_value = prior_summary.get("input_file")
    model_name = prior_summary.get("judge_model")
    evaluation_run_id = prior_summary.get("evaluation_run_id")
    if not all(isinstance(value, str) and value for value in (
        input_value,
        model_name,
        evaluation_run_id,
    )):
        raise InputRunError("The existing judge summary has incomplete run metadata.")
    input_path = Path(input_value)
    source_records = load_completed_run(input_path)
    entries = _load_resume_entries(resolved_path)
    _validate_resume_entries(entries, source_records)

    for entry in entries:
        entry.record["llm_judge"].setdefault(
            "evaluation_run_id",
            evaluation_run_id,
        )
    _write_resume_outputs(
        entries,
        output_paths,
        model_name=model_name,
        input_path=input_path,
    )

    last_call_started: float | None = None
    provider_retry_after_at: str | None = None
    for index, entry in enumerate(entries):
        judgment = entry.record["llm_judge"]
        if judgment["status"] != "failed":
            continue

        error_category = judgment.get("error_category")
        retry_count = judgment.get("retry_count", 0)
        retry_limit = (
            max_rate_limit_retries
            if error_category == "rate_limit"
            else 1
        )
        if retry_count >= retry_limit:
            continue

        stored_retry_after = judgment.get("retry_after_at")
        retry_after_values = [
            value
            for value in (stored_retry_after, provider_retry_after_at)
            if isinstance(value, str)
        ]
        retry_after_at = (
            max(retry_after_values, key=lambda value: _retry_timestamp(value))
            if retry_after_values
            else None
        )
        wait_seconds = _retry_delay(
            configured_delay=delay_seconds,
            last_call_started=last_call_started,
            retry_after_at=retry_after_at,
        )
        if wait_seconds > 0:
            sleeper(wait_seconds)

        last_call_started = time.monotonic()
        source = {
            key: value
            for key, value in entry.record.items()
            if key not in {"llm_judge", "context_dependent_metrics"}
        }
        started = time.perf_counter()
        try:
            decision = judge.evaluate(build_judge_input(source))
        except EvaluationJudgeError as error:
            updated = _evaluated_record(
                source,
                model_name=model_name,
                elapsed_seconds=time.perf_counter() - started,
                error=error,
                retry_count=retry_count + 1,
            )
            updated["llm_judge"]["evaluation_run_id"] = evaluation_run_id
            if error.category == "rate_limit":
                next_retry_after = updated["llm_judge"].get("retry_after_at")
                if isinstance(next_retry_after, str) and (
                    provider_retry_after_at is None
                    or _retry_timestamp(next_retry_after)
                    > _retry_timestamp(provider_retry_after_at)
                ):
                    provider_retry_after_at = next_retry_after
        else:
            updated = _evaluated_record(
                source,
                model_name=model_name,
                elapsed_seconds=time.perf_counter() - started,
                decision=decision,
                retry_count=retry_count + 1,
            )
            updated["llm_judge"]["evaluation_run_id"] = evaluation_run_id

        entries[index] = ResumeEntry(updated, None)
        summary = _write_resume_outputs(
            entries,
            output_paths,
            model_name=model_name,
            input_path=input_path,
        )
        judgment = updated["llm_judge"]
        print(
            f"Retried {updated['question_id']}: {judgment['status']} "
            f"({judgment.get('verdict', judgment.get('error_category'))}); "
            f"{summary['completed_judgments']}/50 judgments complete",
            flush=True,
        )
        if judgment.get("error_category") == "client_initialization":
            break

    return _write_resume_outputs(
        entries,
        output_paths,
        model_name=model_name,
        input_path=input_path,
    )


def run_evaluation(
    records: list[dict[str, Any]],
    judge: EvaluationJudge,
    output_paths: EvaluationOutputPaths,
    *,
    model_name: str,
    input_path: Path,
) -> dict[str, Any]:
    """Judge one completed run and flush JSONL/CSV records after each question."""
    judge_inputs = [build_judge_input(record) for record in records]
    output_paths.jsonl.parent.mkdir(parents=True, exist_ok=True)
    evaluated_records: list[dict[str, Any]] = []

    with (
        output_paths.jsonl.open("x", encoding="utf-8", newline="\n") as jsonl_file,
        output_paths.csv.open("x", encoding="utf-8-sig", newline="") as csv_file,
    ):
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        csv_file.flush()

        for index, (source, judge_input) in enumerate(
            zip(records, judge_inputs),
            start=1,
        ):
            started = time.perf_counter()
            try:
                decision = judge.evaluate(judge_input)
            except EvaluationJudgeError as error:
                evaluated = _evaluated_record(
                    source,
                    model_name=model_name,
                    elapsed_seconds=time.perf_counter() - started,
                    error=error,
                )
            else:
                evaluated = _evaluated_record(
                    source,
                    model_name=model_name,
                    elapsed_seconds=time.perf_counter() - started,
                    decision=decision,
                )

            evaluated["llm_judge"]["evaluation_run_id"] = (
                output_paths.jsonl.stem
            )
            evaluated_records.append(evaluated)
            jsonl_file.write(json.dumps(evaluated, ensure_ascii=False) + "\n")
            jsonl_file.flush()
            writer.writerow(_csv_record(source, evaluated))
            csv_file.flush()

            judgment = evaluated["llm_judge"]
            status = judgment["status"]
            verdict = judgment.get("verdict", judgment.get("error_category"))
            print(
                f"[{index}/{len(records)}] {source['question_id']}: "
                f"{status} ({verdict})",
                flush=True,
            )
            if judgment.get("error_category") == "client_initialization":
                break

    summary = _summarize(
        records,
        evaluated_records,
        model_name=model_name,
        input_path=input_path,
    )
    output_paths.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a completed SRM AP run or resume its failed LLM judgments. "
            "Neither operation calls the RAG API."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input",
        type=Path,
        help="Completed SRM AP run JSONL file inside benchmark/results/.",
    )
    mode.add_argument(
        "--resume-from",
        type=Path,
        help="Existing judge JSONL file inside benchmark/results/ to resume.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=5.0,
        help="Minimum delay between judge calls when resuming (default: 5).",
    )
    parser.add_argument(
        "--max-rate-limit-retries",
        type=int,
        default=3,
        help="Maximum additional rate-limit retries per question (default: 3).",
    )
    args = parser.parse_args(argv)
    if args.delay_seconds < 0:
        parser.error("--delay-seconds must not be negative.")
    if args.max_rate_limit_retries < 0:
        parser.error("--max-rate-limit-retries must not be negative.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        judge = GroqEvaluationJudge(model_name=DEFAULT_GROQ_MODEL)
        if args.resume_from is not None:
            output_paths = _resume_outputs(args.resume_from.resolve())
            summary = resume_existing_evaluation(
                args.resume_from,
                judge,
                delay_seconds=args.delay_seconds,
                max_rate_limit_retries=args.max_rate_limit_retries,
            )
        else:
            records = load_completed_run(args.input)
            output_paths = _new_output_paths(args.input)
            summary = run_evaluation(
                records,
                judge,
                output_paths,
                model_name=DEFAULT_GROQ_MODEL,
                input_path=args.input.resolve(),
            )
    except (DatasetError, InputRunError, OSError) as error:
        print(f"Evaluation could not start: {error}", file=sys.stderr)
        return 2

    print(f"Evaluation status: {summary['run_status']}")
    print(f"Completed judgments: {summary['completed_judgments']}")
    print(f"Failed judgments: {summary['failed_judgments']}")
    print(f"Average judge score (0-5): {summary['average_judge_score_0_to_5']}")
    print(f"Per-question JSONL: {output_paths.jsonl}")
    print(f"Excel-readable CSV: {output_paths.csv}")
    print(f"Summary JSON: {output_paths.summary}")
    return 0 if summary["run_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
