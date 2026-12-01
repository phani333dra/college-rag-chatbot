"""Tests for cleaning and chunking extracted document text."""

from typing import Literal

import pytest

from backend.app.services.document_extraction import (
    DocumentExtractionResult,
    ExtractedSegment,
)
from backend.app.services.text_processing import (
    SourceLocation,
    chunk_document,
    clean_text,
)


def make_document(
    segments: list[ExtractedSegment],
    filename: str = "sample.pdf",
    file_type: Literal["pdf", "docx"] = "pdf",
) -> DocumentExtractionResult:
    """Build an extraction result without relying on real source documents."""
    full_text = "\n".join(segment.text for segment in segments)
    return DocumentExtractionResult(
        filename=filename,
        file_type=file_type,
        segments=segments,
        full_text=full_text,
        character_count=len(full_text),
    )


def test_clean_text_normalizes_spacing_and_blank_lines() -> None:
    text = "  Heading  \r\n\r\n\r\nBody\twith   spaces.\n  123!  "

    assert clean_text(text) == "Heading\n\nBody with spaces.\n123!"


def test_clean_text_removes_controls_without_merging_words() -> None:
    assert clean_text("Meaning\x00ful text\x01with punctuation!") == (
        "Meaning ful text with punctuation!"
    )


def test_clean_text_preserves_empty_text() -> None:
    assert clean_text(" \n\t \n ") == ""


def test_empty_document_returns_no_chunks() -> None:
    document = make_document([])

    assert chunk_document(document) == []


def test_short_document_is_returned_as_one_chunk() -> None:
    document = make_document(
        [ExtractedSegment("Short document text.", page_number=1)]
    )

    chunks = chunk_document(document, chunk_size=10, overlap=2)

    assert len(chunks) == 1
    assert chunks[0].text == "Short document text."
    assert chunks[0].word_count == 3
    assert chunks[0].filename == "sample.pdf"
    assert chunks[0].file_type == "pdf"
    assert chunks[0].chunk_index == 1
    assert chunks[0].source_locations == (SourceLocation(page_number=1),)


def test_long_document_chunks_cover_all_words_in_order() -> None:
    words = [f"word{number}" for number in range(12)]
    document = make_document([ExtractedSegment(" ".join(words), page_number=1)])

    chunks = chunk_document(document, chunk_size=5, overlap=2)

    assert [chunk.text.split() for chunk in chunks] == [
        words[0:5],
        words[3:8],
        words[6:11],
        words[9:12],
    ]
    assert [chunk.chunk_index for chunk in chunks] == [1, 2, 3, 4]
    assert [chunk.word_count for chunk in chunks] == [5, 5, 5, 3]


def test_chunks_have_configured_word_overlap() -> None:
    document = make_document(
        [ExtractedSegment("one two three four five six seven", page_number=2)]
    )

    chunks = chunk_document(document, chunk_size=4, overlap=2)

    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "three four five six",
        "five six seven",
    ]


def test_source_locations_are_preserved_across_multiple_segments() -> None:
    document = make_document(
        [
            ExtractedSegment("First page has text.", page_number=1),
            ExtractedSegment("Second page also has text.", page_number=2),
        ],
        filename="pages.pdf",
    )

    chunks = chunk_document(document, chunk_size=5, overlap=0)

    assert [chunk.filename for chunk in chunks] == ["pages.pdf"] * 2
    assert [chunk.source_locations for chunk in chunks] == [
        (SourceLocation(page_number=1), SourceLocation(page_number=2)),
        (SourceLocation(page_number=2),),
    ]


def test_docx_paragraph_locations_are_preserved() -> None:
    document = make_document(
        [
            ExtractedSegment("First paragraph.", paragraph_number=1),
            ExtractedSegment("Third paragraph.", paragraph_number=3),
        ],
        filename="notes.docx",
        file_type="docx",
    )

    chunks = chunk_document(document, chunk_size=2, overlap=0)

    assert all(chunk.file_type == "docx" for chunk in chunks)
    assert [chunk.source_locations for chunk in chunks] == [
        (SourceLocation(paragraph_number=1),),
        (SourceLocation(paragraph_number=3),),
    ]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (4, -1),
        (4, 4),
        (True, 0),
        (4, False),
        (2.5, 0),
    ],
)
def test_invalid_chunk_configuration_is_rejected(
    chunk_size: int, overlap: int
) -> None:
    document = make_document([ExtractedSegment("Some text.", page_number=1)])

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=chunk_size, overlap=overlap)
