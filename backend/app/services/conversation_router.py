"""Classify chat turns before choosing general AI or document retrieval."""

import re
from collections.abc import Mapping, Sequence

GENERAL_CONVERSATION = "General conversation"
GENERAL_AI_ANSWER = "General AI answer"
OFFICIAL_DOCUMENT_ANSWER = "Official SRM AP document answer"
OFFICIAL_VIT_DOCUMENT_ANSWER = "Official VIT AP document answer"
SUPPLEMENTARY_DOCUMENT_ANSWER = "Supplementary document answer"

_CONVERSATIONAL_MESSAGES = re.compile(
    r"^(?:"
    r"hi|hello|hey|hiya|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"how\s+(?:are you|are things|is it going)|how's it going|"
    r"thank(?:s| you)(?:\s+very much)?|"
    r"who are you|what can you do|"
    r"goodbye|bye|see you(?: soon)?|"
    r"nice to meet you|"
    r"i(?:'m| am) (?:good|fine|well)(?:,\s*thanks)?"
    r")[.!?\s]*$",
    re.IGNORECASE,
)
_INSTITUTIONAL_TERMS = re.compile(
    r"\b(?:"
    r"srm(?:\s+ap)?|university|college|admissions?|"
    r"courses?|programs?|programmes?|departments?|faculty|fees?|tuition|"
    r"exams?|examinations?|academic\s+regulations?|"
    r"hostels?|libraries|library|placements?|scholarships?|accommodations?|"
    r"campus|attendance|semester|enrollment|enrolment|"
    r"registration|grading|credit\s+hours?|academic\s+calendar|"
    r"student\s+(?:services|handbook|policy|policies)|"
    r"supplementary|testing\s+documents?|selected\s+documents?|documents?"
    r")\b",
    re.IGNORECASE,
)
_COMMON_MISSPELLINGS = {
    "calender": "calendar",
    "admision": "admission",
    "scholorship": "scholarship",
    "accomodation": "accommodation",
    "collge": "college",
}
_MISSPELLING_PATTERN = re.compile(
    r"\b(" + "|".join(_COMMON_MISSPELLINGS) + r")\b",
    re.IGNORECASE,
)
_CONTEXTUAL_FOLLOW_UP = re.compile(
    r"^(?:"
    r"why|how|what|when|where|who|which|can|could|would|"
    r"tell me|explain|elaborate"
    r")\b.*\b(?:it|that|this|they|them|these|those|more|same)\b"
    r"|^(?:tell me more|explain more|elaborate|what about that|and then)"
    r"[.!?\s]*$",
    re.IGNORECASE,
)


def normalize_question(question: str) -> str:
    """Correct a short list of common typos before intent and retrieval matching."""
    return _MISSPELLING_PATTERN.sub(
        lambda match: _COMMON_MISSPELLINGS[match.group(0).lower()],
        question,
    )


def classify_message(
    question: str,
    conversation_history: Sequence[Mapping[str, str]] = (),
    source_category: str = "official_srm_ap",
) -> str:
    """Choose the conversation or selected-collection answer category."""
    normalized_question = normalize_question(question).strip()
    if _CONVERSATIONAL_MESSAGES.fullmatch(normalized_question):
        return GENERAL_CONVERSATION
    if source_category in {"official_srm_ap", "official_vit_ap"}:
        return _document_answer_type(source_category)
    if _INSTITUTIONAL_TERMS.search(normalized_question):
        return _document_answer_type(source_category)
    if _CONTEXTUAL_FOLLOW_UP.search(normalized_question):
        previous_category = _last_assistant_category(conversation_history)
        if previous_category is not None:
            if previous_category in {
                OFFICIAL_DOCUMENT_ANSWER,
                OFFICIAL_VIT_DOCUMENT_ANSWER,
                SUPPLEMENTARY_DOCUMENT_ANSWER,
            }:
                return _document_answer_type(source_category)
            return previous_category
    return GENERAL_AI_ANSWER


def _document_answer_type(source_category: str) -> str:
    if source_category == "official_vit_ap":
        return OFFICIAL_VIT_DOCUMENT_ANSWER
    if source_category == "supplementary_testing":
        return SUPPLEMENTARY_DOCUMENT_ANSWER
    return OFFICIAL_DOCUMENT_ANSWER


def _last_assistant_category(
    conversation_history: Sequence[Mapping[str, str]],
) -> str | None:
    for turn in reversed(conversation_history):
        if turn.get("role") != "assistant":
            continue
        response_type = turn.get("response_type")
        if response_type in {
            GENERAL_CONVERSATION,
            GENERAL_AI_ANSWER,
            OFFICIAL_DOCUMENT_ANSWER,
            OFFICIAL_VIT_DOCUMENT_ANSWER,
        }:
            return response_type
        if response_type == SUPPLEMENTARY_DOCUMENT_ANSWER:
            return SUPPLEMENTARY_DOCUMENT_ANSWER
    return None
