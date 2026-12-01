"""Request and response models for the chatbot API."""

from typing import Literal

from pydantic import BaseModel, Field

SourceCategory = Literal[
    "official_srm_ap",
    "official_vit_ap",
    "supplementary_testing",
]
IngestionSourceCategory = SourceCategory
ResponseType = Literal[
    "General conversation",
    "General AI answer",
    "Official SRM AP document answer",
    "Official VIT AP document answer",
    "Supplementary document answer",
]


class ChatHistoryMessage(BaseModel):
    """One bounded, in-session chat turn supplied for conversational context."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)
    response_type: ResponseType | None = None


class IngestionSummaryResponse(BaseModel):
    """Public ingestion summary without local filesystem paths."""

    filename: str
    file_type: Literal["pdf", "docx"]
    source_category: IngestionSourceCategory
    extracted_segment_count: int
    generated_chunk_count: int
    stored_chunk_count: int
    collection_name: IngestionSourceCategory
    status: Literal["completed"]


class ChatQueryRequest(BaseModel):
    """A question and the single source collection to search."""

    question: str = Field(min_length=1)
    source_category: SourceCategory
    conversation_history: list[ChatHistoryMessage] = Field(
        default_factory=list,
        max_length=20,
    )


class SourceCitationResponse(BaseModel):
    """Citation details retained from retrieved document metadata."""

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


class ChatQueryResponse(BaseModel):
    """Assistant answer, optional source citations, and its response category."""

    answer: str
    citations: list[SourceCitationResponse]
    source_category: SourceCategory | None
    collection_name: SourceCategory | None
    response_type: ResponseType | None = None
