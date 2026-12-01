"""Run benchmark questions against a configured college RAG API."""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

BENCHMARK_DIR = Path(__file__).resolve().parent
DATASET_DIR = BENCHMARK_DIR / "dataset"
RESULTS_DIR = BENCHMARK_DIR / "results"
DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
CHAT_QUERY_PATH = "/chat/query"
DEFAULT_TIMEOUT_SECONDS = 300.0
EXPECTED_QUESTION_COUNT = 50

TEMPLATE_COLUMNS = [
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
]
DATASETS = {
    "srm_ap": {
        "path": DATASET_DIR / "srm_ap_questions_50.csv",
        "college_value": "SRM_AP",
        "id_prefix": "SRM",
    },
    "vit_ap": {
        "path": DATASET_DIR / "vit_ap_questions_50.csv",
        "college_value": "VIT_AP",
        "id_prefix": "VIT",
    },
}


class DatasetError(ValueError):
    """Raised when a benchmark CSV does not match the expected dataset shape."""


class BackendUnavailableError(ValueError):
    """Raised when a college does not have a configured RAG backend."""


class ChatRequestError(RuntimeError):
    """Raised when /chat/query fails or returns an invalid response."""


@dataclass(frozen=True)
class BackendConfig:
    base_url: str
    source_category: str


@dataclass(frozen=True)
class RunSummary:
    output_path: Path
    attempted: int
    completed: int
    failed: int


def load_questions(college: str) -> list[dict[str, str]]:
    """Load and validate one of the source-grounded 50-question CSVs."""
    try:
        dataset_info = DATASETS[college]
    except KeyError as error:
        raise DatasetError(f"Unknown benchmark dataset: {college}") from error

    path: Path = dataset_info["path"]
    try:
        with path.open(encoding="utf-8-sig", newline="") as dataset_file:
            reader = csv.DictReader(dataset_file)
            if reader.fieldnames != TEMPLATE_COLUMNS:
                raise DatasetError(
                    f"{path.name} does not have the exact question template columns."
                )
            questions = []
            for row_number, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise DatasetError(
                        f"{path.name} has an invalid CSV row at line {row_number}."
                    )
                questions.append(dict(row))
    except OSError as error:
        raise DatasetError(f"Unable to read {path.name}: {error}") from error

    if len(questions) != EXPECTED_QUESTION_COUNT:
        raise DatasetError(
            f"{path.name} must contain exactly {EXPECTED_QUESTION_COUNT} data rows; "
            f"found {len(questions)}."
        )

    expected_prefix = dataset_info["id_prefix"]
    expected_college = dataset_info["college_value"]
    expected_ids = [
        f"{expected_prefix}{number:03d}"
        for number in range(1, EXPECTED_QUESTION_COUNT + 1)
    ]
    actual_ids = [question["question_id"] for question in questions]
    if actual_ids != expected_ids:
        raise DatasetError(
            f"{path.name} must contain ordered IDs "
            f"{expected_ids[0]}-{expected_ids[-1]}."
        )
    for question in questions:
        if question["college"] != expected_college:
            raise DatasetError(
                f"{path.name} contains an unexpected college value."
            )
        for field in (
            "question",
            "reference_answer",
            "source_title",
            "source_page",
        ):
            if not question[field].strip():
                raise DatasetError(
                    f"{question['question_id']} has an empty {field}."
                )
    return questions


def get_backend_config(college: str, base_url: str | None = None) -> BackendConfig:
    """Return only verified backend routing; VIT-AP remains intentionally unset."""
    if college == "vit_ap":
        raise BackendUnavailableError(
            "VIT-AP evaluation is pending: no VIT-AP backend endpoint or "
            "accepted source_category is configured."
        )
    if college != "srm_ap":
        raise BackendUnavailableError(f"No RAG backend is configured for {college}.")

    resolved_url = (
        base_url
        or os.environ.get("SRM_AP_API_URL")
        or DEFAULT_BACKEND_URL
    ).strip().rstrip("/")
    parsed_url = urlsplit(resolved_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise BackendUnavailableError("The SRM AP backend URL must use HTTP or HTTPS.")
    if parsed_url.username or parsed_url.password:
        raise BackendUnavailableError(
            "Do not include credentials in the SRM AP backend URL."
        )
    if parsed_url.query or parsed_url.fragment:
        raise BackendUnavailableError(
            "The SRM AP backend URL must not include a query or fragment."
        )
    return BackendConfig(
        base_url=resolved_url,
        source_category="official_srm_ap",
    )


def post_chat_query(
    question: dict[str, str],
    backend: BackendConfig,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Send the exact current ChatQueryRequest and validate its response shape."""
    payload = {
        "question": question["question"],
        "source_category": backend.source_category,
        "conversation_history": [],
    }
    request = Request(
        backend.base_url + CHAT_QUERY_PATH,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            response_body = response.read()
    except HTTPError as error:
        raise ChatRequestError(f"Chat API returned HTTP {error.code}.") from error
    except (TimeoutError, URLError, OSError) as error:
        raise ChatRequestError(
            f"Chat API request failed ({type(error).__name__}): {error}"
        ) from error

    try:
        result = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ChatRequestError("Chat API returned invalid JSON.") from error
    if not isinstance(result, dict):
        raise ChatRequestError("Chat API response must be a JSON object.")
    if not isinstance(result.get("answer"), str):
        raise ChatRequestError("Chat API response has no valid answer field.")
    citations = result.get("citations")
    if not isinstance(citations, list) or any(
        not isinstance(citation, dict) for citation in citations
    ):
        raise ChatRequestError("Chat API response has no valid citations list.")
    return result


def _result_record(
    question: dict[str, str],
    backend: BackendConfig,
    run_id: str,
    elapsed_seconds: float,
    *,
    response: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = dict(question)
    record.update(
        {
            "run_id": run_id,
            "api_endpoint": backend.base_url + CHAT_QUERY_PATH,
            "request_source_category": backend.source_category,
            "status": "failed" if error else "completed",
            "generated_answer": response.get("answer") if response else None,
            "citations": response.get("citations") if response else None,
            "retrieved_context": (
                response.get("retrieved_context") if response else None
            ),
            "retrieved_context_available": (
                response is not None
                and response.get("retrieved_context") is not None
            ),
            "response_source_category": (
                response.get("source_category") if response else None
            ),
            "response_collection_name": (
                response.get("collection_name") if response else None
            ),
            "response_type": response.get("response_type") if response else None,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "error": error,
        }
    )
    return record


def run_questions(
    questions: list[dict[str, str]],
    backend: BackendConfig,
    output_path: Path,
    *,
    limit: int,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    request_sender: Callable[
        [dict[str, str], BackendConfig, float], dict[str, Any]
    ] = post_chat_query,
) -> RunSummary:
    """Append each question result immediately so earlier work survives failures."""
    selected_questions = questions[:limit]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    failed = 0
    run_id = output_path.stem

    with output_path.open("x", encoding="utf-8", newline="\n") as results_file:
        for question in selected_questions:
            started = time.perf_counter()
            try:
                response = request_sender(question, backend, timeout_seconds)
            except ChatRequestError as error:
                elapsed = time.perf_counter() - started
                record = _result_record(
                    question,
                    backend,
                    run_id,
                    elapsed,
                    error=str(error),
                )
                failed += 1
            else:
                elapsed = time.perf_counter() - started
                record = _result_record(
                    question,
                    backend,
                    run_id,
                    elapsed,
                    response=response,
                )
                completed += 1

            results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            results_file.flush()

    return RunSummary(
        output_path=output_path,
        attempted=len(selected_questions),
        completed=completed,
        failed=failed,
    )


def _new_output_path(college: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return RESULTS_DIR / f"{college}_{timestamp}.jsonl"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a limited set of benchmark questions against a configured "
            "college RAG API. The default is one question."
        )
    )
    parser.add_argument(
        "--college",
        required=True,
        choices=sorted(DATASETS),
        help="Dataset/backend to select; VIT-AP is pending backend configuration.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help=f"Questions to run (1-{EXPECTED_QUESTION_COUNT}; default: 1).",
    )
    parser.add_argument(
        "--backend-url",
        help="SRM backend base URL; defaults to SRM_AP_API_URL or localhost:8000.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-question API timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS:g}).",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= EXPECTED_QUESTION_COUNT:
        parser.error(f"--limit must be between 1 and {EXPECTED_QUESTION_COUNT}.")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        backend = get_backend_config(args.college, args.backend_url)
        questions = load_questions(args.college)
        summary = run_questions(
            questions,
            backend,
            _new_output_path(args.college),
            limit=args.limit,
            timeout_seconds=args.timeout,
        )
    except (BackendUnavailableError, DatasetError) as error:
        print(f"Benchmark could not start: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Unable to write benchmark results: {error}", file=sys.stderr)
        return 2

    print(f"College: {args.college}")
    print(f"Questions attempted: {summary.attempted}")
    print(f"Completed: {summary.completed}")
    print(f"Failed: {summary.failed}")
    print(f"Results: {summary.output_path}")
    return 1 if summary.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
