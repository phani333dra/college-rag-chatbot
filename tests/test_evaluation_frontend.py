"""Tests for frontend communication with the evaluation API."""

import httpx
import pytest

from frontend.components.chat_interface import FrontendAPIError
from frontend.components.evaluation_dashboard import (
    get_evaluation_progress,
    get_evaluation_report,
    post_evaluation_request,
    start_evaluation_request,
)


class _Response:
    status_code = 200

    @staticmethod
    def json() -> dict[str, object]:
        return {
            "evaluation_id": "run-1",
            "metrics": {"total_questions": 1},
            "results": [],
        }


def test_dashboard_posts_to_real_evaluation_endpoint_and_returns_report() -> None:
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response()

    report = post_evaluation_request(
        backend_url="http://localhost:8000/",
        post=fake_post,
    )

    assert calls == [
        (
            "http://localhost:8000/evaluation/run",
            {"json": {}, "timeout": 1800.0},
        )
    ]
    assert report["evaluation_id"] == "run-1"


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("offline"), httpx.TimeoutException("timed out")],
)
def test_dashboard_surfaces_network_errors_without_fake_results(failure) -> None:
    def failing_post(_url, **_kwargs):
        raise failure

    with pytest.raises(FrontendAPIError):
        post_evaluation_request(
            backend_url="http://localhost:8000",
            post=failing_post,
        )


def test_dashboard_starts_bounded_run_and_reads_progress_and_final_results() -> None:
    start_calls = []
    get_calls = []

    class StartResponse:
        status_code = 202

        @staticmethod
        def json():
            return {
                "evaluation_id": "run-5",
                "run_status": "running",
                "completed_questions": 0,
                "total_questions": 5,
            }

    class ProgressResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "evaluation_id": "run-5",
                "run_status": "running",
                "completed_questions": 2,
                "total_questions": 5,
                "current_question_number": 3,
                "current_stage": "judge",
                "current_question": "Current question?",
            }

    class ReportResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "evaluation_id": "run-5",
                "run_status": "completed",
                "results": [],
                "metrics": {},
            }

    def fake_post(url, **kwargs):
        start_calls.append((url, kwargs))
        return StartResponse()

    def fake_get(url, **kwargs):
        get_calls.append((url, kwargs))
        if "/progress/" in url:
            return ProgressResponse()
        return ReportResponse()

    started = start_evaluation_request(
        5,
        backend_url="http://localhost:8000/",
        post=fake_post,
    )
    progress = get_evaluation_progress(
        started["evaluation_id"],
        backend_url="http://localhost:8000/",
        get=fake_get,
    )
    report = get_evaluation_report(
        started["evaluation_id"],
        backend_url="http://localhost:8000/",
        get=fake_get,
    )

    assert start_calls == [
        (
            "http://localhost:8000/evaluation/start",
            {"json": {"question_limit": 5}, "timeout": 30.0},
        )
    ]
    assert progress["current_question_number"] == 3
    assert progress["current_stage"] == "judge"
    assert report["run_status"] == "completed"
    assert [call[0] for call in get_calls] == [
        "http://localhost:8000/evaluation/progress/run-5",
        "http://localhost:8000/evaluation/results/run-5",
    ]


def test_dashboard_does_not_accept_partial_results_as_success() -> None:
    class IncompleteResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "evaluation_id": "run-failed",
                "run_status": "failed",
                "results": [],
            }

    with pytest.raises(FrontendAPIError, match="did not complete"):
        get_evaluation_report(
            "run-failed",
            backend_url="http://localhost:8000",
            get=lambda *_args, **_kwargs: IncompleteResponse(),
        )


def test_dashboard_can_load_completed_run_with_recorded_errors() -> None:
    class CompletedWithErrorsResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "evaluation_id": "run-with-errors",
                "run_status": "completed_with_errors",
                "results": [{"status": "needs_review"}],
            }

    report = get_evaluation_report(
        "run-with-errors",
        backend_url="http://localhost:8000",
        get=lambda *_args, **_kwargs: CompletedWithErrorsResponse(),
    )

    assert report["run_status"] == "completed_with_errors"
