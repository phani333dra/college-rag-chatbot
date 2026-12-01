"""Streamlit dashboard for real backend chatbot evaluations."""

from collections.abc import Callable, Mapping
import time
from typing import Any

import httpx
import streamlit as st

from frontend.components.chat_interface import (
    FrontendAPIError,
    get_backend_url,
)

EVALUATION_RUN_PATH = "/evaluation/run"
EVALUATION_START_PATH = "/evaluation/start"
EVALUATION_HISTORY_PATH = "/evaluation/results"
EVALUATION_PROGRESS_PATH = "/evaluation/progress"
REQUEST_TIMEOUT_SECONDS = 30.0
LEGACY_RUN_REQUEST_TIMEOUT_SECONDS = 1800.0
EVALUATION_POLL_TIMEOUT_SECONDS = 3600.0
EVALUATION_POLL_INTERVAL_SECONDS = 1.0


def post_evaluation_request(
    *,
    backend_url: str | None = None,
    post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Trigger the backend dataset run and validate the returned report shape."""
    request_post = post or httpx.post
    try:
        response = request_post(
            f"{(backend_url or get_backend_url()).rstrip('/')}"
            f"{EVALUATION_RUN_PATH}",
            json={},
            timeout=LEGACY_RUN_REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise FrontendAPIError(
            "The evaluation request timed out. Check the backend and retry."
        ) from error
    except httpx.RequestError as error:
        raise FrontendAPIError(
            "Could not connect to the evaluation service."
        ) from error

    if response.status_code >= 400:
        raise FrontendAPIError(
            "The backend could not complete the evaluation run."
        )
    try:
        report = response.json()
    except ValueError as error:
        raise FrontendAPIError(
            "The evaluation service returned an invalid response."
        ) from error
    if not isinstance(report, Mapping) or not isinstance(report.get("metrics"), Mapping):
        raise FrontendAPIError(
            "The evaluation service returned an invalid response."
        )
    if not isinstance(report.get("results"), list):
        raise FrontendAPIError(
            "The evaluation service returned an invalid response."
        )
    return dict(report)


def start_evaluation_request(
    question_limit: int,
    *,
    backend_url: str | None = None,
    post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    request_post = post or httpx.post
    try:
        response = request_post(
            f"{(backend_url or get_backend_url()).rstrip('/')}"
            f"{EVALUATION_START_PATH}",
            json={"question_limit": question_limit},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise FrontendAPIError("The evaluation could not be started in time.") from error
    except httpx.RequestError as error:
        raise FrontendAPIError(
            "Could not connect to the evaluation service."
        ) from error
    if response.status_code >= 400:
        if response.status_code == 409:
            raise FrontendAPIError(
                "Another evaluation is already running. Wait for it to finish."
            )
        raise FrontendAPIError(_response_error(response))
    try:
        progress = response.json()
    except ValueError as error:
        raise FrontendAPIError(
            "The evaluation service returned an invalid start response."
        ) from error
    if (
        not isinstance(progress, Mapping)
        or not isinstance(progress.get("evaluation_id"), str)
        or not isinstance(progress.get("total_questions"), int)
    ):
        raise FrontendAPIError(
            "The evaluation service returned an invalid start response."
        )
    return dict(progress)


def get_evaluation_progress(
    evaluation_id: str,
    *,
    backend_url: str | None = None,
    get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    request_get = get or httpx.get
    try:
        response = request_get(
            f"{(backend_url or get_backend_url()).rstrip('/')}"
            f"{EVALUATION_PROGRESS_PATH}/{evaluation_id}",
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise FrontendAPIError("Timed out while checking evaluation progress.") from error
    except httpx.RequestError as error:
        raise FrontendAPIError(
            "Could not connect to the evaluation service."
        ) from error
    if response.status_code >= 400:
        raise FrontendAPIError(_response_error(response))
    try:
        progress = response.json()
    except ValueError as error:
        raise FrontendAPIError(
            "The evaluation service returned invalid progress data."
        ) from error
    if not isinstance(progress, Mapping) or not isinstance(
        progress.get("run_status"),
        str,
    ):
        raise FrontendAPIError(
            "The evaluation service returned invalid progress data."
        )
    return dict(progress)


def get_evaluation_report(
    evaluation_id: str,
    *,
    backend_url: str | None = None,
    get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    request_get = get or httpx.get
    try:
        response = request_get(
            f"{(backend_url or get_backend_url()).rstrip('/')}"
            f"{EVALUATION_HISTORY_PATH}/{evaluation_id}",
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise FrontendAPIError("Timed out while loading evaluation results.") from error
    except httpx.RequestError as error:
        raise FrontendAPIError(
            "Could not connect to the evaluation service."
        ) from error
    if response.status_code >= 400:
        raise FrontendAPIError(_response_error(response))
    try:
        report = response.json()
    except ValueError as error:
        raise FrontendAPIError(
            "The evaluation service returned an invalid report."
        ) from error
    if not isinstance(report, Mapping) or not isinstance(report.get("results"), list):
        raise FrontendAPIError("The evaluation service returned an invalid report.")
    if report.get("run_status") not in {"completed", "completed_with_errors"}:
        raise FrontendAPIError(
            "The evaluation run did not complete; partial results were retained."
        )
    return dict(report)


def _response_error(response: Any) -> str:
    try:
        detail = response.json().get("detail")
    except (AttributeError, ValueError):
        detail = None
    return detail if isinstance(detail, str) else "The evaluation request failed."


def render_evaluation_dashboard() -> None:
    """Render actual persisted metrics and individual answer evaluations."""
    st.title("Chatbot Evaluation Dashboard")
    st.caption(
        "Each chatbot answer is sent to a separate, source-constrained LLM judge. "
        "Needs-review items are excluded from confirmed-answer accuracy."
    )
    question_limit = st.number_input(
        "Questions to evaluate",
        min_value=1,
        max_value=100,
        value=5,
        step=1,
        help="Runs are capped at this many dataset questions.",
    )
    is_running = st.session_state.get("evaluation_running", False)
    if st.button(
        "Run Chatbot Evaluation",
        type="primary",
        disabled=is_running,
    ):
        st.session_state["evaluation_running"] = True
        st.session_state.pop("latest_evaluation_report", None)
        progress_bar = st.progress(0.0, text="Starting evaluation...")
        progress_message = st.empty()
        errors_message = st.empty()
        try:
            progress = start_evaluation_request(int(question_limit))
            evaluation_id = progress["evaluation_id"]
            total = progress["total_questions"]
            progress_message.info(
                f"Completed 0 of {total} questions. Preparing the first question."
            )
            deadline = time.monotonic() + EVALUATION_POLL_TIMEOUT_SECONDS
            while True:
                if time.monotonic() >= deadline:
                    raise FrontendAPIError(
                        "Evaluation polling timed out. The latest progress and "
                        "completed results remain available on the backend."
                    )
                progress = get_evaluation_progress(evaluation_id)
                total = progress["total_questions"]
                completed = progress["completed_questions"]
                fraction = completed / total if total else 1.0
                progress_bar.progress(
                    fraction,
                    text=f"Completed {completed} of {total} questions",
                )
                current_number = progress.get("current_question_number")
                current_question = progress.get("current_question")
                current_stage = progress.get("current_stage")
                if current_number and current_question:
                    stage_labels = {
                        "chatbot": "Chat API: retrieval and answer generation",
                        "judge": "Groq judge",
                        "semantic_similarity": "Semantic embedding diagnostic",
                    }
                    progress_message.info(
                        f"Question {current_number} of {total} "
                        f"({stage_labels.get(current_stage, 'processing')}): "
                        f"{current_question}"
                    )
                elif progress["run_status"] == "completed":
                    progress_message.success(
                        f"Completed {completed} of {total} questions."
                    )
                elif progress["run_status"] == "completed_with_errors":
                    progress_message.warning(
                        f"Completed {completed} of {total} questions with errors. "
                        "Inspect the saved question results."
                    )
                if progress.get("last_error"):
                    errors_message.warning(
                        "Latest evaluation error: " + progress["last_error"]
                    )
                if progress["run_status"] == "failed":
                    raise FrontendAPIError(
                        progress.get("last_error") or "Evaluation run failed."
                    )
                if progress["run_status"] in {
                    "completed",
                    "completed_with_errors",
                }:
                    st.session_state["latest_evaluation_report"] = (
                        get_evaluation_report(evaluation_id)
                    )
                    break
                time.sleep(EVALUATION_POLL_INTERVAL_SECONDS)
        except FrontendAPIError as error:
            st.error(str(error))
        finally:
            st.session_state["evaluation_running"] = False

    report = st.session_state.get("latest_evaluation_report")
    if not isinstance(report, Mapping):
        st.info("Run an evaluation to display actual chatbot results.")
        return

    metrics = report["metrics"]
    first_row = st.columns(4)
    first_row[0].metric("Total evaluated", metrics["total_questions"])
    first_row[1].metric("Correct", metrics["correct_answers"])
    first_row[2].metric("Incorrect", metrics["incorrect_answers"])
    first_row[3].metric("Needs review", metrics["needs_review_answers"])

    second_row = st.columns(6)
    accuracy = metrics["accuracy_percentage"]
    second_row[0].metric(
        "Confirmed-answer accuracy",
        "N/A" if accuracy is None else f"{accuracy:.1f}%",
    )
    average_response_time = metrics["average_response_time_seconds"]
    second_row[1].metric(
        "Average chatbot API time",
        "N/A" if average_response_time is None else f"{average_response_time:.2f}s",
    )
    average_evaluation_time = metrics["average_evaluation_time_seconds"]
    second_row[2].metric(
        "Average Groq judge time",
        "N/A"
        if average_evaluation_time is None
        else f"{average_evaluation_time:.2f}s",
    )
    average_similarity_time = metrics.get("average_similarity_time_seconds")
    second_row[3].metric(
        "Average semantic embedding time",
        "N/A"
        if average_similarity_time is None
        else f"{average_similarity_time:.2f}s",
    )
    second_row[4].metric("Reviewed", metrics["reviewed_answers"])
    second_row[5].metric("Pending manual review", metrics["pending_review_answers"])

    if metrics["retrieval_success_rate"] is None:
        st.caption(
            "Retrieval success rate is unavailable: the chat API does not expose "
            "the full retrieved-chunk list. Citation evidence is reported separately."
        )
    citation_rate = metrics["citation_evidence_rate"]
    if citation_rate is not None:
        st.metric("Expected-source citation evidence", f"{citation_rate:.1f}%")

    categories = metrics["category_wise_accuracy"]
    st.subheader("Category-wise performance")
    st.dataframe(
        [
            {
                "Category": item["category"],
                "Total": item["total_questions"],
                "Correct": item["correct_answers"],
                "Incorrect": item["incorrect_answers"],
                "Needs review": item["needs_review_answers"],
                "Accuracy denominator": item["accuracy_denominator"],
                "Accuracy": (
                    "N/A"
                    if item["accuracy_percentage"] is None
                    else f"{item['accuracy_percentage']:.1f}%"
                ),
            }
            for item in categories
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Individual question results")
    for result in report["results"]:
        with st.expander(
            f"{result['question_id']} · {result['status']} · {result['question']}"
        ):
            st.markdown(f"**Category:** {result['category']}")
            st.markdown(f"**Expected answer:** {result['expected_answer']}")
            generated_answer = result["generated_answer"]
            st.markdown(
                "**Generated answer:** "
                + (generated_answer if generated_answer else "No answer returned.")
            )
            similarity = result["semantic_similarity"]
            st.markdown(
                "**Semantic similarity (supporting only):** "
                + ("Unavailable" if similarity is None else f"{similarity:.3f}")
            )
            st.markdown(
                "**Stage times (chat / judge / embedding):** "
                f"{result['response_time_seconds']!s} / "
                f"{result.get('evaluation_time_seconds')!s} / "
                f"{result.get('similarity_time_seconds')!s} seconds"
            )
            st.markdown(
                "**Judge score / confidence:** "
                + (
                    "Unavailable"
                    if result.get("judge_score") is None
                    or result.get("judge_confidence") is None
                    else (
                        f"{result['judge_score']}/5 · "
                        f"{result['judge_confidence']:.2f}"
                    )
                )
            )
            st.markdown(
                "**Evaluation reasoning:** "
                + (
                    result.get("judge_reasoning")
                    or result["reason"]
                )
            )
            missing_facts = result.get("missing_facts") or []
            st.markdown(
                "**Missing facts:** "
                + ("; ".join(missing_facts) if missing_facts else "None reported.")
            )
            incorrect_facts = result.get("incorrect_facts") or []
            st.markdown(
                "**Incorrect facts:** "
                + (
                    "; ".join(incorrect_facts)
                    if incorrect_facts
                    else "None reported."
                )
            )
            st.markdown(
                "**Citation support:** "
                + (result.get("citation_support") or "Unavailable")
            )
            st.markdown(f"**Evaluation status reason:** {result['reason']}")
            st.markdown(f"**Citations:** {result['citations'] or 'None'}")
