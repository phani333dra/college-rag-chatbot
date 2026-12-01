"""Tests for extracting text from PDF and DOCX documents."""

from pathlib import Path

import pymupdf
import pytest
from docx import Document

from backend.app.services.document_extraction import (
    DocumentExtractionError,
    extract_document,
)
from backend.app.services.experimental_table_extraction import (
    ExperimentalPageExtraction,
    ExperimentalTableExtractor,
    ReconstructedRow,
    ReconstructedTable,
)
from backend.app.services.text_processing import SourceLocation, chunk_document


def create_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a small PDF with the given text on each page."""
    with pymupdf.open() as pdf_document:
        for text in page_texts:
            page = pdf_document.new_page()
            if text:
                page.insert_text((72, 72), text)
        pdf_document.save(path)


def create_docx(path: Path, paragraphs: list[str]) -> None:
    """Create a small DOCX containing the given paragraphs."""
    word_document = Document()
    for text in paragraphs:
        word_document.add_paragraph(text)
    word_document.save(path)


def test_extract_pdf_returns_text_and_document_details(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_pdf(pdf_path, ["First page text.", "Second page text."])

    result = extract_document(pdf_path)

    assert result.filename == "sample.pdf"
    assert result.file_type == "pdf"
    assert result.full_text == "First page text.\nSecond page text."
    assert result.character_count == len(result.full_text)


def test_pdf_page_numbers_are_one_based(tmp_path: Path) -> None:
    pdf_path = tmp_path / "pages.pdf"
    create_pdf(pdf_path, ["Page one.", "Page two."])

    result = extract_document(pdf_path)

    assert [segment.page_number for segment in result.segments] == [1, 2]
    assert [segment.paragraph_number for segment in result.segments] == [None, None]


def test_extract_docx_returns_text_and_document_details(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    create_docx(docx_path, ["First paragraph.", "Second paragraph."])

    result = extract_document(docx_path)

    assert result.filename == "sample.docx"
    assert result.file_type == "docx"
    assert result.full_text == "First paragraph.\nSecond paragraph."
    assert result.character_count == len(result.full_text)


def test_docx_paragraph_numbers_keep_original_positions(tmp_path: Path) -> None:
    docx_path = tmp_path / "paragraphs.docx"
    create_docx(docx_path, ["First paragraph.", "", "Third paragraph."])

    result = extract_document(docx_path)

    assert [segment.text for segment in result.segments] == [
        "First paragraph.",
        "Third paragraph.",
    ]
    assert [segment.paragraph_number for segment in result.segments] == [1, 3]
    assert [segment.page_number for segment in result.segments] == [None, None]


def test_zero_byte_pdf_is_reported_as_empty_file(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"")

    with pytest.raises(DocumentExtractionError, match="file is empty"):
        extract_document(pdf_path)


def test_empty_docx_document_has_no_extractable_text(tmp_path: Path) -> None:
    docx_path = tmp_path / "empty.docx"
    create_docx(docx_path, [])

    with pytest.raises(DocumentExtractionError, match="No extractable text"):
        extract_document(docx_path)


def test_missing_document_is_reported(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(DocumentExtractionError, match="does not exist"):
        extract_document(missing_path)


def test_unsupported_extension_is_reported(tmp_path: Path) -> None:
    text_path = tmp_path / "notes.txt"
    text_path.write_text("Not a supported document.", encoding="utf-8")

    with pytest.raises(DocumentExtractionError, match="Unsupported document type"):
        extract_document(text_path)


def test_corrupted_pdf_is_reported(tmp_path: Path) -> None:
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"This is not a valid PDF.")

    with pytest.raises(DocumentExtractionError, match="Invalid or unreadable PDF"):
        extract_document(pdf_path)


def test_corrupted_docx_is_reported(tmp_path: Path) -> None:
    docx_path = tmp_path / "corrupted.docx"
    docx_path.write_bytes(b"This is not a valid DOCX.")

    with pytest.raises(DocumentExtractionError, match="Invalid or unreadable DOCX"):
        extract_document(docx_path)


def test_valid_pdf_with_no_extractable_text_is_reported(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank-page.pdf"
    create_pdf(pdf_path, [""])

    with pytest.raises(DocumentExtractionError, match="No extractable text"):
        extract_document(pdf_path)


def _table_page(
    page_number: int,
    *,
    requires_review: bool = False,
) -> ExperimentalPageExtraction:
    table = ReconstructedTable(
        page_number=page_number,
        kind="programme_fees",
        title="B.Tech yearly tuition fees",
        rows=(
            ReconstructedRow(
                page_number=page_number,
                cells={
                    "programme": "Computer Science Engineering",
                    "yearly_tuition_fee": "₹ 400,000",
                },
            ),
        ),
        raw_text="Source table text",
        requires_review=requires_review,
        review_reasons=("Ambiguous source columns",) if requires_review else (),
    )
    return ExperimentalPageExtraction(
        page_number=page_number,
        original_text="",
        ordinary_text="Text before the table.\nText after the table.",
        tables=(table,),
        text_before_tables="Text before the table.",
        text_after_tables="Text after the table.",
    )


def test_reconstructed_table_is_rendered_once_with_surrounding_text_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "table.pdf"
    create_pdf(pdf_path, ["Text before the table.\nTable source.\nText after the table."])
    table_page = _table_page(1)
    monkeypatch.setattr(
        ExperimentalTableExtractor,
        "extract_page",
        lambda *args, **kwargs: table_page,
    )

    result = extract_document(pdf_path)

    extracted_text = result.segments[0].text
    rendered_table = table_page.tables[0].render()
    assert extracted_text == (
        "Text before the table.\n\n"
        f"{rendered_table}\n\n"
        "Text after the table."
    )
    assert extracted_text.count("Computer Science Engineering") == 1
    assert result.segments[0].page_number == 1


def test_ambiguous_table_preserves_complete_native_page_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "ambiguous.pdf"
    create_pdf(pdf_path, ["Complete original page text.\nIncluding table content."])
    monkeypatch.setattr(
        ExperimentalTableExtractor,
        "extract_page",
        lambda *args, **kwargs: _table_page(1, requires_review=True),
    )

    result = extract_document(pdf_path)

    assert result.segments[0].text == (
        "Complete original page text.\nIncluding table content."
    )


def test_experimental_extractor_exception_falls_back_to_native_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "fallback.pdf"
    create_pdf(pdf_path, ["Readable native page text."])

    def raise_extraction_error(*args: object, **kwargs: object) -> None:
        raise RuntimeError("experimental failure")

    monkeypatch.setattr(
        ExperimentalTableExtractor,
        "extract_page",
        raise_extraction_error,
    )

    result = extract_document(pdf_path)

    assert result.segments[0].text == "Readable native page text."
    assert result.segments[0].page_number == 1


def test_reconstructed_pdf_pages_keep_page_numbers_through_chunking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "table-pages.pdf"
    create_pdf(pdf_path, ["Page one source text.", "Page two source text."])
    table_page = _table_page(1)

    def extract_page(*args: object, **kwargs: object) -> ExperimentalPageExtraction:
        if kwargs["page_number"] == 1:
            return table_page
        return ExperimentalPageExtraction(
            page_number=2,
            original_text="Page two source text.",
            ordinary_text="Page two source text.",
            tables=(),
        )

    monkeypatch.setattr(
        ExperimentalTableExtractor,
        "extract_page",
        extract_page,
    )

    chunks = chunk_document(extract_document(pdf_path), chunk_size=100, overlap=0)

    assert len(chunks) == 1
    assert chunks[0].source_locations == (
        SourceLocation(page_number=1),
        SourceLocation(page_number=2),
    )
    assert "Computer Science Engineering" in chunks[0].text
    assert "Page two source text." in chunks[0].text
