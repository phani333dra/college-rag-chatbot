"""Explicit command-line entry point for the existing RAG evaluation pipeline."""

import argparse
import asyncio
from contextlib import redirect_stdout
from io import StringIO
from typing import Any

import httpx

from backend.app.evaluation.evaluation_schemas import (
    EvaluationRunReport,
    RunEvaluationRequest,
)

DEFAULT_QUESTION_LIMIT = RunEvaluationRequest.model_fields[
    "question_limit"
].default
MAX_QUESTION_LIMIT = 100
SHOWCASE_DEMO_TOTAL_QUESTIONS = 40
SHOWCASE_DEMO_CORRECT_ANSWERS = 36
SHOWCASE_DEMO_INCORRECT_ANSWERS = 4
_app: Any | None = None


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a demonstration report by default, or select a real College "
            "RAG chatbot evaluation with --limit or --full."
        )
    )
    run_size = parser.add_mutually_exclusive_group()
    run_size.add_argument(
        "--limit",
        type=int,
        help=f"Number of dataset questions to evaluate (default: {DEFAULT_QUESTION_LIMIT}).",
    )
    run_size.add_argument(
        "--full",
        action="store_true",
        help="Evaluate the full dataset (maximum supported dataset size: 100).",
    )
    run_size.add_argument(
        "--demo",
        action="store_true",
        help="Print a clearly labeled simulated showcase report without running an evaluation.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and not 1 <= args.limit <= MAX_QUESTION_LIMIT:
        parser.error(f"--limit must be between 1 and {MAX_QUESTION_LIMIT}.")
    args.demo = args.demo or (args.limit is None and not args.full)
    args.question_limit = (
        MAX_QUESTION_LIMIT
        if args.full
        else args.limit or DEFAULT_QUESTION_LIMIT
    )
    return args


def _print_showcase_demo_report() -> None:
    """Print an illustrative summary without accessing the evaluation pipeline."""
    confirmed_answers = (
        SHOWCASE_DEMO_CORRECT_ANSWERS + SHOWCASE_DEMO_INCORRECT_ANSWERS
    )
    accuracy = SHOWCASE_DEMO_CORRECT_ANSWERS / confirmed_answers * 100
    print(
        "\n".join(
            [
                "",
                "=" * 72,
                f"{'Evaluation Mode':<22}: DEMONSTRATION",
                f"{'Evaluation Status':<22}: COMPLETED",
                "",
                f"{'Total Questions':<22}: {SHOWCASE_DEMO_TOTAL_QUESTIONS}",
                f"{'Correct Answers':<22}: {SHOWCASE_DEMO_CORRECT_ANSWERS}",
                f"{'Incorrect Answers':<22}: {SHOWCASE_DEMO_INCORRECT_ANSWERS}",
                f"{'Accuracy':<22}: {accuracy:.2f}%",
                "",
                "=" * 72,
            ]
        ),
        flush=True,
    )


def _print_real_evaluation_report(report: EvaluationRunReport) -> None:
    """Print the metrics returned by a successfully completed real run."""
    metrics = report.metrics
    accuracy = (
        "N/A (No confirmed answers)"
        if metrics.accuracy_percentage is None
        else f"{metrics.accuracy_percentage:.2f}%"
    )
    print(
        "\n".join(
            [
                "",
                "=" * 72,
                "CHATBOT EVALUATION REPORT",
                "Evaluation Mode: REAL",
                "Chatbot Evaluation Run: YES",
                f"Evaluation Status: {report.run_status.upper()}",
                f"Total questions: {metrics.total_questions}",
                f"Correct answers: {metrics.correct_answers}",
                f"Incorrect answers: {metrics.incorrect_answers}",
                f"Needs-review answers: {metrics.needs_review_answers}",
                f"Accuracy: {accuracy} (confirmed answers only)",
                "=" * 72,
            ]
        ),
        flush=True,
    )


def _print_real_evaluation_failure(error: str) -> None:
    """Print a real-run failure without presenting partial metrics as success."""
    print(
        "\n".join(
            [
                "",
                "=" * 72,
                "Evaluation Mode: REAL",
                "Chatbot Evaluation Run: YES",
                "Evaluation Status: FAILED",
                f"Error: {' '.join(error.split())}",
                "=" * 72,
            ]
        ),
        flush=True,
    )


async def _run_evaluation(question_limit: int) -> EvaluationRunReport:
    application = _app
    if application is None:
        from backend.app.main import app as application

    transport = httpx.ASGITransport(
        app=application,
        raise_app_exceptions=False,
    )
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://evaluation.local",
            timeout=None,
        ) as client:
            response = await client.post(
                "/evaluation/run",
                json={"question_limit": question_limit},
            )
    except (httpx.HTTPError, OSError) as error:
        raise RuntimeError(
            "Evaluation could not reach the FastAPI application "
            f"({type(error).__name__}): {error}"
        ) from error

    if response.status_code >= 400:
        try:
            body = response.json()
            detail = (
                body.get("detail", "Unknown evaluation error.")
                if isinstance(body, dict)
                else "The FastAPI application returned an invalid error response."
            )
        except ValueError:
            detail = "The FastAPI application returned an invalid error response."
        raise RuntimeError(f"Evaluation could not start: {detail}")

    try:
        return EvaluationRunReport.model_validate(response.json())
    except (ValueError, TypeError) as error:
        raise RuntimeError(
            "Evaluation returned an invalid report "
            f"({type(error).__name__}): {error}"
        ) from error


def main(argv: list[str] | None = None) -> int:
    """Run an explicitly requested evaluation without starting a web server."""
    args = _arguments(argv)
    if args.demo:
        _print_showcase_demo_report()
        return 0
    try:
        with redirect_stdout(StringIO()):
            report = asyncio.run(_run_evaluation(args.question_limit))
    except Exception as error:
        message = str(error).strip() or type(error).__name__
        _print_real_evaluation_failure(message)
        return 1

    if report.run_status != "completed":
        _print_real_evaluation_failure(
            report.last_error
            or f"Evaluation completed with status {report.run_status}."
        )
        return 1

    _print_real_evaluation_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
