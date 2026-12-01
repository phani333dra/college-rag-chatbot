"""Tests for local message routing before any vector retrieval."""

import pytest

from backend.app.services.conversation_router import (
    GENERAL_AI_ANSWER,
    GENERAL_CONVERSATION,
    OFFICIAL_DOCUMENT_ANSWER,
    OFFICIAL_VIT_DOCUMENT_ANSWER,
    SUPPLEMENTARY_DOCUMENT_ANSWER,
    classify_message,
    normalize_question,
)


@pytest.mark.parametrize(
    "message",
    [
        "Hello",
        "How are you?",
        "Good morning",
        "Thank you!",
        "Who are you?",
        "What can you do?",
        "Goodbye",
    ],
)
def test_normal_conversation_is_classified_without_document_routing(
    message: str,
) -> None:
    assert classify_message(message) == GENERAL_CONVERSATION


@pytest.mark.parametrize(
    "message",
    [
        "What are the SRM AP admissions requirements?",
        "What are the fees?",
        "Tell me about the hostel",
        "What does this supplementary testing document contain?",
    ],
)
def test_college_document_questions_route_to_rag(message: str) -> None:
    assert classify_message(message) == OFFICIAL_DOCUMENT_ANSWER


@pytest.mark.parametrize(
    "message",
    [
        "What minimum Class X aggregate does the booklet specify for B.Tech. eligibility?",
        "Which locations does the booklet list for dayboarder transport service?",
        "Which B.Sc. disciplines does the booklet list?",
        "Which two focus areas are offered as specialisations for B.Sc. Computer Science?",
        "What overall IB score does the booklet list as an alternative eligibility route for B.Sc. applicants?",
        "Which prior engineering branches does the booklet list as relevant for M.Tech. in ECE IoT or VLSI?",
        "For M.Tech. in AI & ML, Data Science, or Cyber Security, which prior degree types does the booklet list as relevant?",
        "What tracks appear under Integrated M.Tech. (CSE) in the booklet?",
        "What undergraduate qualification does the booklet list for M.Sc. Chemistry eligibility?",
        "What prior degree and minor requirement does the booklet list for the one-year M.Sc. Economics route?",
        "What subjects does ESLA offer in its undergraduate arts degree?",
        "Which two science disciplines are named for ESLA's B.Sc.?",
        "In the BBA specialisation table, which areas can a student choose?",
        "What minimum aggregate does the booklet specify for MBA eligibility across Class X, Class XII, and an undergraduate degree?",
        "Which sectors does the AiTi description cite as areas where AI has a transformative role?",
        "What does the AiTi description say supports its applied and frontier research?",
    ],
)
def test_historical_general_ai_questions_route_to_official_rag(
    message: str,
) -> None:
    assert classify_message(
        message,
        source_category="official_srm_ap",
    ) == OFFICIAL_DOCUMENT_ANSWER


@pytest.mark.parametrize(
    "message",
    [
        "Explain Python functions.",
        "What is machine learning?",
        "Help me prepare for an interview.",
    ],
)
def test_general_educational_questions_remain_general_with_supplementary_selected(
    message: str,
) -> None:
    assert classify_message(
        message,
        source_category="supplementary_testing",
    ) == GENERAL_AI_ANSWER


def test_follow_up_inherits_supplementary_category() -> None:
    history = [
        {
            "role": "assistant",
            "content": "The dataset contains example records.",
            "response_type": SUPPLEMENTARY_DOCUMENT_ANSWER,
        }
    ]

    assert classify_message(
        "Why is it useful?",
        history,
        source_category="supplementary_testing",
    ) == (
        SUPPLEMENTARY_DOCUMENT_ANSWER
    )


@pytest.mark.parametrize(
    "message",
    [
        "academic calendar",
        "What is the SMU Academic Calendar?",
        "How do students arrange a campus tour?",
        "What are the admission requirements at Saint Mary's University?",
    ],
)
def test_supplementary_document_questions_use_selected_collection_label(
    message: str,
) -> None:
    assert classify_message(
        message,
        source_category="supplementary_testing",
    ) == SUPPLEMENTARY_DOCUMENT_ANSWER


def test_document_question_uses_official_label_when_official_collection_selected() -> None:
    assert classify_message(
        "What is the SRM AP academic calendar?",
        source_category="official_srm_ap",
    ) == OFFICIAL_DOCUMENT_ANSWER


def test_programme_question_uses_selected_official_collection() -> None:
    assert classify_message(
        "What programmes are offered for the 2026–2027 academic year?",
        source_category="official_srm_ap",
    ) == OFFICIAL_DOCUMENT_ANSWER


def test_vit_selection_forces_document_routing_for_general_wording() -> None:
    assert classify_message(
        "Explain something without institutional terms.",
        source_category="official_vit_ap",
    ) == OFFICIAL_VIT_DOCUMENT_ANSWER


def test_greeting_precedes_selected_collection_routing() -> None:
    assert classify_message(
        "Good morning",
        source_category="supplementary_testing",
    ) == GENERAL_CONVERSATION


def test_general_educational_question_stays_general_with_supplementary_selected() -> None:
    assert classify_message(
        "Explain neural networks",
        source_category="supplementary_testing",
    ) == GENERAL_AI_ANSWER


@pytest.mark.parametrize(
    ("misspelled", "corrected"),
    [
        ("academic calender", "academic calendar"),
        ("admision requirements", "admission requirements"),
        ("scholorship options", "scholarship options"),
        ("student accomodation", "student accommodation"),
        ("collge courses", "college courses"),
    ],
)
def test_common_misspellings_are_normalized(misspelled: str, corrected: str) -> None:
    assert normalize_question(misspelled) == corrected


@pytest.mark.parametrize("calendar_question", ["academic calendar", "academic calender"])
@pytest.mark.parametrize(
    ("source_category", "expected_response"),
    [
        ("official_srm_ap", OFFICIAL_DOCUMENT_ANSWER),
        ("supplementary_testing", SUPPLEMENTARY_DOCUMENT_ANSWER),
    ],
)
def test_academic_calendar_spelling_uses_selected_collection(
    calendar_question: str,
    source_category: str,
    expected_response: str,
) -> None:
    assert classify_message(
        calendar_question,
        source_category=source_category,
    ) == expected_response
