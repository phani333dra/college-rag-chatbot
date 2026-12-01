"""Tests for grounded answer generation with mocked Groq responses."""

import json
import logging
import os
import re
from types import SimpleNamespace

import httpx
import pytest
from groq import APIStatusError, RateLimitError

import backend.app.services.answer_service as answer_service_module
from backend.app.services import groq_retry
from backend.app.services.answer_service import (
    DEFAULT_GROQ_MODEL,
    INSUFFICIENT_EVIDENCE_ANSWER,
    AnswerGenerationError,
    AnswerResult,
    AnswerService,
    SourceCitation,
)
from backend.app.services.retrieval_service import RetrievedChunk
from backend.app.services.text_processing import SourceLocation


def make_chunk(
    *,
    text: str = "The application deadline is October 1.",
    filename: str = "academic-calendar.pdf",
    file_type: str = "pdf",
    chunk_index: int = 1,
    source_locations: tuple[SourceLocation, ...] = (SourceLocation(page_number=4),),
    source_category: str = "official_srm_ap",
    source_filename: str | None = None,
    institution: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{filename}::{file_type}::chunk-{chunk_index}",
        text=text,
        filename=filename,
        file_type=file_type,
        chunk_index=chunk_index,
        source_locations=source_locations,
        similarity=0.9,
        distance=0.1,
        source_category=source_category,
        source_filename=source_filename,
        institution=institution,
    )


class FakeGroqClient:
    def __init__(
        self,
        content="The supplied document lists October 1.",
        *,
        auto_cite: bool = True,
    ) -> None:
        self.content = content
        self.auto_cite = auto_cite
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create_completion)
        )

    def create_completion(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.content, Exception):
            raise self.content
        if self.content == "malformed":
            return SimpleNamespace(choices=[])
        content = self.content
        if (
            self.auto_cite
            and isinstance(content, str)
            and content.strip()
            and INSUFFICIENT_EVIDENCE_ANSWER not in content
            and "[[" not in content
        ):
            chunk_numbers = re.findall(
                r"\[Chunk (\d+);",
                kwargs["messages"][-1]["content"],
            )
            if chunk_numbers:
                content = f"{content} " + " ".join(
                    f"[[{number}]]" for number in chunk_numbers
                )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content)
                )
            ]
        )


@pytest.fixture(autouse=True)
def isolate_answer_service_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(
        answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV,
        raising=False,
    )
    monkeypatch.setattr(
        answer_service_module,
        "_ENV_FILE_PATH",
        tmp_path / "missing.env",
    )


def test_successful_answer_uses_mocked_groq_response() -> None:
    client = FakeGroqClient()

    result = AnswerService(client=client).generate_answer(
        "When is the deadline?",
        [make_chunk()],
    )

    assert isinstance(result, AnswerResult)
    assert result.answer.startswith("The supplied document lists October 1.")
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == DEFAULT_GROQ_MODEL
    assert result.diagnostics is None


def test_prompt_contains_question_evidence_and_grounding_instructions() -> None:
    client = FakeGroqClient()

    AnswerService(client=client).generate_answer(
        "What is the deadline?",
        [make_chunk()],
    )

    system_prompt = client.calls[0]["messages"][0]["content"]
    user_prompt = client.calls[0]["messages"][1]["content"]
    assert "using only the document excerpts" in system_prompt.lower()
    assert INSUFFICIENT_EVIDENCE_ANSWER in system_prompt
    assert "cite only excerpts that support that claim" in system_prompt.lower()
    assert "What is the deadline?" in user_prompt
    assert "The application deadline is October 1." in user_prompt
    assert "academic-calendar.pdf" in user_prompt
    assert "page 4" in user_prompt


def test_vit_answer_uses_vit_only_guidance_and_original_source_citation() -> None:
    client = FakeGroqClient()
    chunk = make_chunk(
        filename="Hostel_Booking_Policy.pdf",
        source_filename="Hostel Booking Policy.pdf",
        source_category="official_vit_ap",
        institution="VIT-AP University",
    )

    result = AnswerService(client=client).generate_answer(
        "What does the policy say?",
        [chunk],
    )

    system_prompt = client.calls[0]["messages"][0]["content"]
    assert "official_vit_ap collection" in system_prompt
    assert "Do not use or mix in SRM AP" in system_prompt
    assert "supplementary/testing evidence" in system_prompt
    assert "official_srm_ap collection" not in system_prompt
    assert "supplementary_testing collection" not in system_prompt
    assert result.citations[0].filename == "Hostel_Booking_Policy.pdf"
    assert result.citations[0].source_filename == "Hostel Booking Policy.pdf"
    assert result.citations[0].institution == "VIT-AP University"
    assert "- Hostel Booking Policy.pdf, p. 4" in result.answer
    assert "Hostel_Booking_Policy.pdf, p. 4" not in result.answer


def test_multi_part_answer_preserves_supported_details_and_qualifications() -> None:
    client = FakeGroqClient(
        "Options: Data Engineering and Climate Science. "
        "Eligibility requires an approved degree. The annual charge is $1,200 "
        "per year, subject to revision. [[1]]"
    )
    evidence = (
        "Options: Data Engineering and Climate Science. "
        "Eligibility: an approved degree. "
        "Annual charge: $1,200 per year, subject to revision."
    )

    result = AnswerService(client=client).generate_answer(
        "List the options, eligibility condition, and annual charge, including "
        "its qualification.",
        [make_chunk(text=evidence)],
    )

    system_prompt = client.calls[0]["messages"][0]["content"].lower()
    user_prompt = client.calls[0]["messages"][1]["content"]
    assert "treat each requested item, condition, and detail as a checklist" in system_prompt
    assert "include every supported detail" in system_prompt
    assert "preserve qualifications, exceptions, caveats, and exact values" in system_prompt
    assert "do not infer or invent missing facts" in system_prompt
    assert "if a requested detail is unsupported, identify that gap" in system_prompt
    assert INSUFFICIENT_EVIDENCE_ANSWER.lower() in system_prompt
    assert evidence in user_prompt
    assert "Data Engineering and Climate Science" in result.answer
    assert "approved degree" in result.answer
    assert "$1,200 per year, subject to revision" in result.answer
    assert result.citations


def test_fee_prompt_keeps_conflicting_programme_schedules_separate() -> None:
    client = FakeGroqClient()
    chunks = [
        make_chunk(
            text=(
                "B.Tech CSE tuition: ₹4,00,000 per year. "
                "CSE Category A yearly tuition fee ₹40,000, concession 90%."
            ),
            filename="Admission-Booklet-AY-2026-2027-Domestic.pdf",
            source_locations=(SourceLocation(page_number=9),),
        ),
        make_chunk(
            text=(
                "Non-engineering programmes yearly tuition fee: ₹1,00,000 "
                "(subject to revision)."
            ),
            filename="Admission-Booklet-AY-2026-2027-Domestic.pdf",
            chunk_index=2,
            source_locations=(SourceLocation(page_number=33),),
        ),
    ]

    AnswerService(client=client).generate_answer(
        "What is the annual tuition fee and scholarship concession?",
        chunks,
    )

    system_prompt = client.calls[0]["messages"][0]["content"].lower()
    user_prompt = client.calls[0]["messages"][1]["content"]
    assert "never present one group's amount as universal" in system_prompt
    assert "state the discrepancy" in system_prompt
    assert "insufficient" in system_prompt
    assert "B.Tech CSE tuition: ₹4,00,000 per year." in user_prompt
    assert "Non-engineering programmes yearly tuition fee: ₹1,00,000" in user_prompt


def test_regular_tuition_answer_cites_only_the_regular_fee_chunk() -> None:
    client = FakeGroqClient(
        "The annual tuition fee is ₹4,00,000 per year. [[1]]"
    )
    chunks = [
        make_chunk(
            text=(
                "Yearly Tuition Fees: programme CSE with AI/ML; "
                "yearly_tuition_fee: ₹4,00,000"
            ),
            filename="admission-booklet.pdf",
            source_locations=(SourceLocation(page_number=9),),
        ),
        make_chunk(
            text=(
                "scholarship_category: Category A; concession: 90%; "
                "yearly_tuition_fee: ₹40,000"
            ),
            filename="admission-booklet.pdf",
            chunk_index=2,
            source_locations=(SourceLocation(page_number=13),),
        ),
    ]

    result = AnswerService(client=client).generate_answer(
        "What is the annual tuition fee for CSE with AI/ML?",
        chunks,
    )

    assert [citation.page_number for citation in result.citations] == [9]
    assert result.citations[0].chunk_id == chunks[0].chunk_id
    assert "[[1]]" not in result.answer
    assert "p. 13" not in result.answer
    assert f"chunk_id={chunks[0].chunk_id}" in client.calls[0]["messages"][1]["content"]


def test_fee_prompt_requires_insufficient_evidence_when_table_mapping_is_missing() -> None:
    client = FakeGroqClient(INSUFFICIENT_EVIDENCE_ANSWER)
    chunk = make_chunk(
        text=(
            "Category A: ₹40,000. Concession: 90%. "
            "The programme association is missing from this excerpt."
        ),
        source_locations=(SourceLocation(page_number=13),),
    )

    result = AnswerService(client=client).generate_answer(
        "What is the payable tuition fee for this programme?",
        [chunk],
    )

    system_prompt = client.calls[0]["messages"][0]["content"].lower()
    assert "table extraction obscures row or programme associations" in system_prompt
    assert "do not guess" in system_prompt
    assert result.answer.startswith(INSUFFICIENT_EVIDENCE_ANSWER)
    assert result.citations == ()


def test_non_fee_question_does_not_receive_fee_specific_instructions() -> None:
    client = FakeGroqClient()

    AnswerService(client=client).generate_answer(
        "What are the eligibility requirements?",
        [make_chunk(text="Applicants must meet the stated criteria.")],
    )

    system_prompt = client.calls[0]["messages"][0]["content"].lower()
    assert "never present one group's amount as universal" not in system_prompt


def test_citation_is_appended_with_filename_and_page() -> None:
    result = AnswerService(client=FakeGroqClient()).generate_answer(
        "When is the deadline?",
        [make_chunk()],
    )

    assert result.citations == (
        SourceCitation(
            filename="academic-calendar.pdf",
            page_number=4,
            paragraph_number=None,
            source_category="official_srm_ap",
            collection_name="official_srm_ap",
        ),
    )
    assert "- academic-calendar.pdf, p. 4" in result.answer


def test_duplicate_citations_are_deduplicated() -> None:
    chunks = [
        make_chunk(chunk_index=1),
        make_chunk(chunk_index=2, text="The date is repeated."),
    ]

    result = AnswerService(client=FakeGroqClient()).generate_answer(
        "When is the deadline?",
        chunks,
    )

    assert len(result.citations) == 1
    assert result.answer.count("- academic-calendar.pdf, p. 4") == 1


def test_multiple_chunks_and_locations_create_distinct_citations() -> None:
    chunks = [
        make_chunk(
            source_locations=(
                SourceLocation(page_number=4),
                SourceLocation(paragraph_number=7),
            )
        ),
        make_chunk(
            filename="student-guide.docx",
            file_type="docx",
            chunk_index=2,
            source_locations=(SourceLocation(paragraph_number=12),),
        ),
    ]

    result = AnswerService(client=FakeGroqClient()).generate_answer(
        "What does the document say?",
        chunks,
    )

    assert len(result.citations) == 3
    assert "academic-calendar.pdf, p. 4" in result.answer
    assert "academic-calendar.pdf, paragraph 7" in result.answer
    assert "student-guide.docx, paragraph 12" in result.answer


def test_empty_context_returns_insufficient_evidence_without_api_call() -> None:
    client = FakeGroqClient()

    result = AnswerService(client=client).generate_answer("Question?", [])

    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.citations == ()
    assert client.calls == []


def test_general_answer_has_no_citations_or_document_source() -> None:
    client = FakeGroqClient("A function is a reusable block of code.")

    result = AnswerService(client=client).generate_general_answer(
        "What is a Python function?"
    )

    assert result.answer == "A function is a reusable block of code."
    assert result.citations == ()
    assert result.source_category is None
    assert result.collection_name is None
    assert "do not imply that this answer came from college documents" in (
        client.calls[0]["messages"][0]["content"].lower()
    )


def test_general_answer_uses_conversation_history() -> None:
    client = FakeGroqClient("It helps make code reusable.")

    AnswerService(client=client).generate_general_answer(
        "Why is it useful?",
        [
            {"role": "user", "content": "What is a Python function?"},
            {
                "role": "assistant",
                "content": "A function is a reusable block of code.",
            },
        ],
    )

    assert client.calls[0]["messages"][-2:] == [
        {"role": "assistant", "content": "A function is a reusable block of code."},
        {"role": "user", "content": "Why is it useful?"},
    ]


def test_rag_answer_receives_history_only_as_reference_context() -> None:
    client = FakeGroqClient()

    AnswerService(client=client).generate_answer(
        "Why is it important?",
        [make_chunk(text="The academic calendar includes key dates.")],
        conversation_history=[
            {
                "role": "assistant",
                "content": "An academic calendar lists important dates.",
            }
        ],
    )

    user_prompt = client.calls[0]["messages"][1]["content"]
    assert "An academic calendar lists important dates." in user_prompt
    assert "never as evidence" in user_prompt
    assert "The academic calendar includes key dates." in user_prompt


def test_rag_history_below_character_budget_is_preserved() -> None:
    client = FakeGroqClient()
    history = [
        {"role": "user", "content": "What is the academic calendar?"},
        {"role": "assistant", "content": "It lists important academic dates."},
    ]

    AnswerService(client=client).generate_answer(
        "Why is it important?",
        [make_chunk()],
        conversation_history=history,
    )

    user_prompt = client.calls[0]["messages"][1]["content"]
    assert "user: What is the academic calendar?" in user_prompt
    assert "assistant: It lists important academic dates." in user_prompt


def test_rag_history_over_budget_keeps_newest_complete_messages_in_order() -> None:
    client = FakeGroqClient()
    history = [
        {"role": "user", "content": "old " * 900},
        {"role": "assistant", "content": "middle " * 500},
        {"role": "user", "content": "recent question " * 150},
        {"role": "assistant", "content": "latest answer " * 150},
    ]

    AnswerService(client=client).generate_answer(
        "What about this?",
        [make_chunk()],
        conversation_history=history,
    )

    user_prompt = client.calls[0]["messages"][1]["content"]
    recent_message = ("recent question " * 150).strip()
    latest_message = ("latest answer " * 150).strip()
    assert "old old" not in user_prompt
    assert "middle middle" not in user_prompt
    recent_turn = f"user: {recent_message}"
    latest_turn = f"assistant: {latest_message}"
    assert recent_turn in user_prompt
    assert latest_turn in user_prompt
    assert user_prompt.index(recent_turn) < user_prompt.index(latest_turn)


def test_rag_history_does_not_repeat_current_question() -> None:
    client = FakeGroqClient()
    question = "Why is it important?"

    AnswerService(client=client).generate_answer(
        question,
        [make_chunk()],
        conversation_history=[
            {"role": "assistant", "content": "It provides useful context."},
            {"role": "user", "content": question},
        ],
    )

    user_prompt = client.calls[0]["messages"][1]["content"]
    assert user_prompt.count(question) == 1
    assert "assistant: It provides useful context." in user_prompt


def test_general_answer_history_is_not_subject_to_rag_budget() -> None:
    client = FakeGroqClient()
    history = [
        {"role": "user", "content": "first " * 700},
        {"role": "assistant", "content": "second " * 300},
    ]

    AnswerService(client=client).generate_general_answer(
        "Continue.",
        history,
    )

    assert client.calls[0]["messages"][1]["content"] == history[0]["content"].strip()
    assert client.calls[0]["messages"][2]["content"] == history[1]["content"].strip()


def test_rag_prompt_size_logging_is_structured_and_contains_no_prompt_text(
    caplog,
) -> None:
    question_secret = "private-question-marker"
    history_secret = "private-history-marker"
    document_secret = "private-document-marker"
    chunk = make_chunk(text=f"Evidence {document_secret}")
    client = FakeGroqClient()

    with caplog.at_level(
        logging.INFO,
        logger=answer_service_module.__name__,
    ):
        AnswerService(client=client).generate_answer(
            f"What is this? {question_secret}",
            [chunk],
            conversation_history=[
                {"role": "user", "content": f"Earlier: {history_secret}"}
            ],
        )

    record = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "groq_request_prompt_size"
    )
    request_body = {
        "messages": client.calls[0]["messages"],
        "model": DEFAULT_GROQ_MODEL,
        "temperature": 0.1,
    }
    serialized_body = json.dumps(
        request_body,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    assert record.model_name == DEFAULT_GROQ_MODEL
    assert record.selected_collection == "official_srm_ap"
    assert record.retrieved_chunk_count == 1
    assert record.included_chunk_count == 1
    assert record.excluded_chunk_count == 0
    assert record.included_document_characters == len(chunk.text)
    assert record.history_message_count == 1
    assert record.history_characters == len(f"Earlier: {history_secret}")
    assert record.serialized_request_bytes == len(serialized_body)
    assert question_secret not in caplog.text
    assert history_secret not in caplog.text
    assert document_secret not in caplog.text


def test_rag_prompt_size_budget_does_not_truncate_retrieved_evidence(
    monkeypatch, tmp_path
) -> None:
    client = FakeGroqClient()
    evidence = "Complete programme/category/amount relationship. " * 250
    chunk = make_chunk(text=evidence)
    monkeypatch.setenv(
        answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV,
        str(len(evidence)),
    )
    monkeypatch.setattr(
        answer_service_module, "_ENV_FILE_PATH", tmp_path / "missing.env"
    )

    AnswerService(client=client).generate_answer(
        "What is the amount?",
        [chunk],
    )

    user_prompt = client.calls[0]["messages"][1]["content"]
    assert evidence in user_prompt
    assert len(chunk.text) > 6000


def test_default_document_context_budget_selects_ranked_whole_chunks(
    monkeypatch, tmp_path, caplog
) -> None:
    monkeypatch.delenv(
        answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV,
        raising=False,
    )
    monkeypatch.setattr(
        answer_service_module, "_ENV_FILE_PATH", tmp_path / "missing.env"
    )
    chunks = [
        make_chunk(text="A" * 7000, chunk_index=1),
        make_chunk(
            text="B" * 6000,
            chunk_index=2,
            source_locations=(SourceLocation(page_number=5),),
        ),
        make_chunk(
            text="C" * 5000,
            chunk_index=3,
            source_locations=(SourceLocation(page_number=6),),
        ),
    ]
    client = FakeGroqClient()

    with caplog.at_level(logging.INFO, logger=answer_service_module.__name__):
        result = AnswerService(client=client).generate_answer(
            "Question?",
            chunks,
        )

    user_prompt = client.calls[0]["messages"][1]["content"]
    record = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "groq_request_prompt_size"
    )
    assert "A" * 7000 in user_prompt
    assert "B" * 6000 not in user_prompt
    assert "C" * 5000 in user_prompt
    assert record.retrieved_chunk_count == 3
    assert record.included_chunk_count == 2
    assert record.excluded_chunk_count == 1
    assert record.included_document_characters == 12_000
    assert [citation.page_number for citation in result.citations] == [4, 6]


def test_diagnostics_capture_only_final_chunks_and_exact_model_messages(
    monkeypatch
) -> None:
    monkeypatch.setenv(
        answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV,
        "12000",
    )
    chunks = [
        make_chunk(text="A" * 7000, chunk_index=1),
        make_chunk(text="B" * 6000, chunk_index=2),
        make_chunk(text="C" * 5000, chunk_index=3),
    ]
    client = FakeGroqClient()

    result = AnswerService(client=client).generate_answer(
        "Question?",
        chunks,
        capture_diagnostics=True,
    )

    trace = result.diagnostics
    assert trace is not None
    assert trace.retrieved_chunk_count == 3
    assert trace.excluded_chunk_count == 1
    assert trace.included_chunks == (chunks[0], chunks[2])
    assert trace.messages == tuple(client.calls[0]["messages"])
    assert "A" * 7000 in trace.messages[1]["content"]
    assert "C" * 5000 in trace.messages[1]["content"]
    assert "B" * 6000 not in trace.messages[1]["content"]
    assert trace.raw_completion == (
        "The supplied document lists October 1. [[1]] [[2]]"
    )
    assert trace.final_answer == result.answer


@pytest.mark.parametrize(
    (
        "completion",
        "markers",
        "invalid_markers",
        "selected_indices",
        "fallback_used",
        "status",
    ),
    [
        (
            "The second excerpt supports this. [[2]]",
            (2,),
            (),
            (2,),
            False,
            "valid_markers",
        ),
        (
            "An unmarked factual answer.",
            (),
            (),
            (1, 2),
            True,
            "unmarked_fallback",
        ),
        (
            "A claim with an invalid marker. [[9]]",
            (9,),
            (9,),
            (1, 2),
            True,
            "invalid_markers_fallback",
        ),
    ],
)
def test_diagnostic_citation_mapping_and_fallback_are_recorded(
    completion: str,
    markers: tuple[int, ...],
    invalid_markers: tuple[int, ...],
    selected_indices: tuple[int, ...],
    fallback_used: bool,
    status: str,
) -> None:
    chunks = [
        make_chunk(
            text="First evidence.",
            chunk_index=1,
            source_locations=(SourceLocation(page_number=4),),
        ),
        make_chunk(
            text="Second evidence.",
            chunk_index=2,
            source_locations=(SourceLocation(page_number=5),),
        ),
    ]
    result = AnswerService(
        client=FakeGroqClient(completion, auto_cite=False)
    ).generate_answer(
        "Question?",
        chunks,
        capture_diagnostics=True,
    )

    trace = result.diagnostics
    assert trace is not None
    validation = trace.citation_validation
    assert validation.marker_indices == markers
    assert validation.invalid_marker_indices == invalid_markers
    assert validation.selected_chunk_indices == selected_indices
    assert validation.fallback_used is fallback_used
    assert validation.status == status
    assert trace.raw_completion == completion
    assert [citation.page_number for citation in result.citations] == [
        (4, 5)[index - 1] for index in selected_indices
    ]


def test_diagnostic_capture_rejects_conversation_history() -> None:
    client = FakeGroqClient()

    with pytest.raises(AnswerGenerationError, match="conversation history"):
        AnswerService(client=client).generate_answer(
            "Question?",
            [make_chunk()],
            conversation_history=({"role": "user", "content": "Earlier"},),
            capture_diagnostics=True,
        )

    assert client.calls == []


def test_context_budget_keeps_complete_table_row_and_citation_metadata(
    monkeypatch, tmp_path
) -> None:
    table_row = (
        "programme_group: B.Tech CSE; scholarship_category: Category A; "
        "concession: 90%; yearly_tuition_fee: ₹40,000"
    )
    monkeypatch.setenv(
        answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV,
        str(len(table_row)),
    )
    monkeypatch.setattr(
        answer_service_module, "_ENV_FILE_PATH", tmp_path / "missing.env"
    )
    chunk = make_chunk(
        text=table_row,
        filename="fees.pdf",
        source_locations=(
            SourceLocation(
                page_number=12,
                paragraph_number=4,
                row_number=8,
                section="Scholarships",
            ),
        ),
    )
    client = FakeGroqClient()

    result = AnswerService(client=client).generate_answer(
        "What is the Category A fee?",
        [chunk],
    )

    assert table_row in client.calls[0]["messages"][1]["content"]
    assert result.citations == (
        SourceCitation(
            filename="fees.pdf",
            page_number=12,
            paragraph_number=4,
            source_category="official_srm_ap",
            collection_name="official_srm_ap",
            row_number=8,
            section="Scholarships",
        ),
    )
    assert chunk.chunk_id == "fees.pdf::pdf::chunk-1"


def test_context_budget_loaded_from_dotenv(monkeypatch, tmp_path) -> None:
    config_name = answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV
    previous_value = os.environ.pop(config_name, None)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"{config_name}=4\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(answer_service_module, "_ENV_FILE_PATH", env_file)
    chunks = [
        make_chunk(text="1234"),
        make_chunk(text="56", chunk_index=2),
    ]
    client = FakeGroqClient()

    try:
        result = AnswerService(client=client).generate_answer(
            "Question?",
            chunks,
        )

        assert "1234" in client.calls[0]["messages"][1]["content"]
        assert "56" not in client.calls[0]["messages"][1]["content"]
        assert [citation.filename for citation in result.citations] == [
            "academic-calendar.pdf"
        ]
    finally:
        if previous_value is None:
            os.environ.pop(config_name, None)
        else:
            os.environ[config_name] = previous_value


def test_context_budget_excluding_every_chunk_returns_insufficient_evidence(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(
        answer_service_module.RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS_ENV,
        "3",
    )
    monkeypatch.setattr(
        answer_service_module, "_ENV_FILE_PATH", tmp_path / "missing.env"
    )
    client = FakeGroqClient()

    result = AnswerService(client=client).generate_answer(
        "What does this say?",
        [make_chunk(text="X" * 12_001)],
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.citations == ()
    assert result.source_category == "official_srm_ap"
    assert result.collection_name == "official_srm_ap"
    assert client.calls == []


def test_context_budget_does_not_mix_official_and_supplementary_chunks() -> None:
    client = FakeGroqClient()

    with pytest.raises(AnswerGenerationError, match="different source categories"):
        AnswerService(client=client).generate_answer(
            "Question?",
            [
                make_chunk(source_category="official_srm_ap"),
                make_chunk(
                    source_category="supplementary_testing",
                    chunk_index=2,
                ),
            ],
        )

    assert client.calls == []


def test_model_insufficient_evidence_response_has_no_citations() -> None:
    client = FakeGroqClient(INSUFFICIENT_EVIDENCE_ANSWER)

    result = AnswerService(client=client).generate_answer(
        "What is the eligibility rule?",
        [make_chunk(text="The excerpt discusses registration but not eligibility.")],
    )

    assert result.answer.startswith(INSUFFICIENT_EVIDENCE_ANSWER)
    assert result.citations == ()
    assert "Sources (" not in result.answer


def test_unmarked_answer_keeps_provenance_for_included_evidence() -> None:
    client = FakeGroqClient(
        "A factual answer without an evidence marker.",
        auto_cite=False,
    )

    result = AnswerService(client=client).generate_answer(
        "What does this document say?",
        [make_chunk()],
    )

    assert result.answer.startswith("A factual answer without an evidence marker.")
    assert len(result.citations) == 1
    assert "academic-calendar.pdf, p. 4" in result.answer


def test_empty_question_is_rejected() -> None:
    with pytest.raises(AnswerGenerationError, match="non-empty"):
        AnswerService(client=FakeGroqClient()).generate_answer("  ", [make_chunk()])


def test_missing_api_key_is_reported_without_project_dotenv(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        answer_service_module, "_ENV_FILE_PATH", tmp_path / "missing.env"
    )

    with pytest.raises(AnswerGenerationError, match="GROQ_API_KEY"):
        AnswerService().generate_answer("Question?", [make_chunk()])


def test_api_key_can_be_loaded_from_configured_dotenv_without_overriding_environment(
    monkeypatch, tmp_path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=test-key-from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(answer_service_module, "_ENV_FILE_PATH", env_file)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client_configuration = []

    def fake_groq_client(*, api_key, timeout, max_retries):
        client_configuration.append((api_key, timeout, max_retries))
        return FakeGroqClient()

    monkeypatch.setattr(answer_service_module, "Groq", fake_groq_client)
    service = AnswerService()
    service.generate_answer("Question?", [make_chunk()])

    assert client_configuration == [
        (
            "test-key-from-dotenv",
            answer_service_module.DEFAULT_GROQ_REQUEST_TIMEOUT_SECONDS,
            0,
        )
    ]


def test_default_model_is_current_groq_model() -> None:
    assert DEFAULT_GROQ_MODEL == "openai/gpt-oss-120b"


def test_groq_api_failure_is_reported_without_exposing_provider_error() -> None:
    client = FakeGroqClient(RuntimeError("provider error containing private details"))

    with pytest.raises(AnswerGenerationError, match="Groq failed") as error:
        AnswerService(client=client).generate_answer("Question?", [make_chunk()])

    assert "private details" not in str(error.value)


def test_groq_failure_logs_safe_status_without_provider_message(
    caplog,
    monkeypatch,
) -> None:
    monkeypatch.setattr(groq_retry.time, "sleep", lambda _delay: None)

    class RateLimitError(RuntimeError):
        status_code = 429

    client = FakeGroqClient(RateLimitError("private response body and key"))

    with caplog.at_level(
        logging.WARNING,
        logger=answer_service_module.__name__,
    ):
        with pytest.raises(AnswerGenerationError, match="Groq failed"):
            AnswerService(client=client).generate_answer("Question?", [make_chunk()])

    assert "RateLimitError" in caplog.text
    assert "http_status=429" in caplog.text
    assert "private response body" not in caplog.text
    assert "key" not in caplog.text
    record = caplog.records[-1]
    assert record.event == "groq_completion_failed"
    assert record.error_category == "rate_limit"
    assert record.request_reached is True
    assert record.model_name == DEFAULT_GROQ_MODEL


def test_provider_http_failure_logs_status_and_safe_provider_code(caplog) -> None:
    secret = "private response text and api-key-value"
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        503,
        request=request,
        json={"error": {"code": "upstream_unavailable", "message": secret}},
    )
    error = APIStatusError(secret, response=response, body=response.json())
    client = FakeGroqClient(error)

    with caplog.at_level(logging.WARNING, logger=answer_service_module.__name__):
        with pytest.raises(AnswerGenerationError, match="Groq failed"):
            AnswerService(client=client).generate_answer("Question?", [make_chunk()])

    record = caplog.records[-1]
    assert record.exception_type == "APIStatusError"
    assert record.http_status == 503
    assert record.provider_error_code == "upstream_unavailable"
    assert record.error_category == "provider_server_error"
    assert record.request_reached is True
    assert secret not in caplog.text


def test_sdk_rate_limit_logs_rate_limit_category_without_response_body(
    caplog,
    monkeypatch,
) -> None:
    monkeypatch.setattr(groq_retry.time, "sleep", lambda _delay: None)

    secret = "private rate-limit body and token-value"
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        429,
        request=request,
        json={"error": {"code": "rate_limit_exceeded", "message": secret}},
    )
    error = RateLimitError(secret, response=response, body=response.json())

    with caplog.at_level(logging.WARNING, logger=answer_service_module.__name__):
        with pytest.raises(AnswerGenerationError, match="Groq failed"):
            AnswerService(client=FakeGroqClient(error)).generate_answer(
                "Question?", [make_chunk()]
            )

    record = caplog.records[-1]
    assert record.exception_type == "RateLimitError"
    assert record.http_status == 429
    assert record.provider_error_code == "rate_limit_exceeded"
    assert record.error_category == "rate_limit"
    assert record.request_reached is True
    assert secret not in caplog.text


def test_answer_generation_retries_429_and_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(groq_retry.time, "sleep", lambda _delay: None)
    client = FakeGroqClient()
    original_create = client.chat.completions.create
    calls = []

    class RateLimited(RuntimeError):
        status_code = 429

    def retry_once(**kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise RateLimited("rate limited")
        return original_create(**kwargs)

    client.chat.completions.create = retry_once
    result = AnswerService(client=client).generate_answer(
        "When is the deadline?",
        [make_chunk()],
    )

    assert result.answer.startswith("The supplied document lists October 1.")
    assert len(calls) == 2


def test_unsafe_provider_error_code_is_not_logged(caplog) -> None:
    secret = "token-value-in-provider-code"

    class ProviderError(RuntimeError):
        status_code = 400
        code = secret

    with caplog.at_level(logging.WARNING, logger=answer_service_module.__name__):
        with pytest.raises(AnswerGenerationError, match="Groq failed"):
            AnswerService(client=FakeGroqClient(ProviderError(secret))).generate_answer(
                "Question?", [make_chunk()]
            )

    assert "provider_error_code=unknown" in caplog.text
    assert secret not in caplog.text


def test_groq_client_initialization_failure_logs_without_secret(
    monkeypatch, tmp_path, caplog
) -> None:
    secret = "initialization-token-value"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.setattr(
        answer_service_module, "_ENV_FILE_PATH", tmp_path / "missing.env"
    )

    def fail_client_init(*, api_key, timeout, max_retries):
        assert api_key == secret
        assert timeout == answer_service_module.DEFAULT_GROQ_REQUEST_TIMEOUT_SECONDS
        assert max_retries == 0
        raise RuntimeError(secret)

    monkeypatch.setattr(answer_service_module, "Groq", fail_client_init)
    with caplog.at_level(logging.WARNING, logger=answer_service_module.__name__):
        with pytest.raises(AnswerGenerationError, match="initialize"):
            AnswerService().generate_answer("Question?", [make_chunk()])

    record = caplog.records[-1]
    assert record.event == "groq_client_initialization_failed"
    assert record.exception_type == "RuntimeError"
    assert record.error_category == "client_initialization"
    assert record.request_reached is False
    assert secret not in caplog.text


@pytest.mark.parametrize(
    ("response", "error_category"),
    [
        ("malformed", "malformed_response"),
        (None, "malformed_response"),
        ("", "empty_response"),
        ("   ", "empty_response"),
    ],
)
def test_malformed_groq_response_is_rejected_and_logged(
    response, error_category, caplog
) -> None:
    client = FakeGroqClient(response)

    with caplog.at_level(logging.WARNING, logger=answer_service_module.__name__):
        with pytest.raises(AnswerGenerationError, match="malformed|empty"):
            AnswerService(client=client).generate_answer("Question?", [make_chunk()])

    record = caplog.records[-1]
    assert record.event == "groq_completion_response_invalid"
    assert record.error_category == error_category
    assert record.request_reached is True


def test_local_validation_failure_is_distinguished_without_provider_request(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=answer_service_module.__name__):
        with pytest.raises(AnswerGenerationError, match="non-empty"):
            AnswerService(client=FakeGroqClient()).generate_answer(" ", [make_chunk()])

    record = caplog.records[-1]
    assert record.event == "answer_generation_failed"
    assert record.error_category == "local_validation"
    assert record.request_reached is False


def test_supplementary_sources_are_not_presented_as_official_policy() -> None:
    client = FakeGroqClient("The test document states October 1.")
    result = AnswerService(client=client).generate_answer(
        "When is the date?",
        [
            make_chunk(
                filename="sample-dataset.pdf",
                source_category="supplementary_testing",
            )
        ],
    )

    system_prompt = client.calls[0]["messages"][0]["content"]
    assert "not official SRM AP policy evidence" in system_prompt
    assert "not official SRM AP policy evidence" in result.answer
    assert result.source_category == "supplementary_testing"
    assert result.collection_name == "supplementary_testing"


def test_official_source_category_is_preserved_without_claiming_verification() -> None:
    client = FakeGroqClient()
    result = AnswerService(client=client).generate_answer(
        "When is the deadline?",
        [make_chunk()],
    )

    system_prompt = client.calls[0]["messages"][0]["content"]
    assert result.source_category == "official_srm_ap"
    assert result.collection_name == "official_srm_ap"
    assert "Do not claim independent or official verification" in system_prompt
    assert "officially verified" not in result.answer.lower()


def test_missing_location_is_not_invented_in_citation() -> None:
    result = AnswerService(client=FakeGroqClient()).generate_answer(
        "Question?",
        [make_chunk(source_locations=())],
    )

    assert result.citations[0].page_number is None
    assert result.citations[0].paragraph_number is None
    assert result.answer.endswith("- academic-calendar.pdf")
    assert "p. None" not in result.answer


def test_mixed_source_categories_are_rejected_before_groq_call() -> None:
    client = FakeGroqClient()

    with pytest.raises(AnswerGenerationError, match="different source categories"):
        AnswerService(client=client).generate_answer(
            "Question?",
            [
                make_chunk(source_category="official_srm_ap"),
                make_chunk(
                    filename="test.pdf",
                    source_category="supplementary_testing",
                ),
            ],
        )
    assert client.calls == []
