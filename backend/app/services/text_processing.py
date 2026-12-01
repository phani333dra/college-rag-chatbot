"""Clean extracted document text and split it into source-aware chunks."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from backend.app.services.document_extraction import (
    DocumentExtractionResult,
    DocumentFileType,
)


@dataclass(frozen=True)
class SourceLocation:
    """A location in the original supported document format."""

    page_number: int | None = None
    paragraph_number: int | None = None
    line_number: int | None = None
    row_number: int | None = None
    record_number: int | None = None
    json_path: str | None = None
    section: str | None = None


@dataclass(frozen=True)
class TextChunk:
    """A piece of cleaned document text with its source metadata."""

    filename: str
    file_type: DocumentFileType
    chunk_index: int
    text: str
    word_count: int
    source_locations: tuple[SourceLocation, ...]
    dataset_owner: str | None = None
    dataset_name: str | None = None
    source_filename: str | None = None
    source_platform: str | None = None
    repository_url: str | None = None
    institution: str | None = None


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters from extracted text."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_characters = []
    for character in normalized:
        if character == "\n" or character == "\t":
            cleaned_characters.append(character)
        elif unicodedata.category(character) == "Cc":
            cleaned_characters.append(" ")
        else:
            cleaned_characters.append(character)

    lines = []
    for line in "".join(cleaned_characters).split("\n"):
        lines.append(re.sub(r"[^\S\n]+", " ", line).strip())

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def chunk_document(
    document: DocumentExtractionResult,
    chunk_size: int = 500,
    overlap: int = 75,
) -> list[TextChunk]:
    """Split an extracted document into ordered, overlapping word chunks."""
    _validate_chunk_configuration(chunk_size, overlap)

    text_parts = []
    source_ranges: list[tuple[int, int, SourceLocation]] = []
    current_length = 0

    for segment in document.segments:
        segment_text = clean_text(segment.text)
        if not segment_text:
            continue

        if text_parts:
            text_parts.append("\n")
            current_length += 1

        segment_start = current_length
        text_parts.append(segment_text)
        current_length += len(segment_text)
        source_ranges.append(
            (
                segment_start,
                current_length,
                SourceLocation(
                    page_number=segment.page_number,
                    paragraph_number=segment.paragraph_number,
                    line_number=segment.line_number,
                    row_number=segment.row_number,
                    record_number=segment.record_number,
                    json_path=segment.json_path,
                    section=segment.section,
                ),
            )
        )

    document_text = "".join(text_parts)
    if not document_text:
        return []

    words = list(re.finditer(r"\S+", document_text))
    word_locations = []
    source_index = 0
    for word in words:
        while word.start() >= source_ranges[source_index][1]:
            source_index += 1
        word_locations.append(source_ranges[source_index][2])

    chunks = []
    step = chunk_size - overlap
    for chunk_index, start in enumerate(range(0, len(words), step), start=1):
        end = min(start + chunk_size, len(words))
        chunk_text = document_text[words[start].start() : words[end - 1].end()]
        locations = []
        for location in word_locations[start:end]:
            if location not in locations:
                locations.append(location)

        chunks.append(
            TextChunk(
                filename=document.filename,
                file_type=document.file_type,
                chunk_index=chunk_index,
                text=chunk_text,
                word_count=end - start,
                source_locations=tuple(locations),
                dataset_owner=document.dataset_owner,
                dataset_name=document.dataset_name,
                source_filename=document.source_filename,
                source_platform=document.source_platform,
                repository_url=document.repository_url,
                institution=document.institution,
            )
        )

        if end == len(words):
            break

    return chunks


def _validate_chunk_configuration(chunk_size: int, overlap: int) -> None:
    """Reject invalid chunk settings before attempting to split text."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("overlap must be a non-negative integer.")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")
