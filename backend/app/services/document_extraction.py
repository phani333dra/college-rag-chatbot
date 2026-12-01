"""Extract text and source locations from PDF and DOCX documents."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import pymupdf
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError

from backend.app.services.experimental_table_extraction import (
    CoordinateWord,
    ExperimentalTableExtractor,
)

DocumentFileType = Literal["pdf", "docx", "txt", "csv", "json", "jsonl"]
_LOGGER = logging.getLogger(__name__)


class DocumentExtractionError(Exception):
    """Raised when a document cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class ExtractedSegment:
    """Text extracted from a source location in a supported document."""

    text: str
    page_number: int | None = None
    paragraph_number: int | None = None
    line_number: int | None = None
    row_number: int | None = None
    record_number: int | None = None
    json_path: str | None = None
    section: str | None = None


@dataclass(frozen=True)
class DocumentExtractionResult:
    """Text and basic source information returned for one document."""

    filename: str
    file_type: DocumentFileType
    segments: list[ExtractedSegment]
    full_text: str
    character_count: int
    dataset_owner: str | None = None
    dataset_name: str | None = None
    source_filename: str | None = None
    source_platform: str | None = None
    repository_url: str | None = None
    institution: str | None = None


def extract_document(document_path: str | Path) -> DocumentExtractionResult:
    """Extract text from a PDF or DOCX file without splitting it into chunks."""
    path = Path(document_path)
    if not path.exists():
        raise DocumentExtractionError(f"Document does not exist: {path}")
    if not path.is_file():
        raise DocumentExtractionError(f"Document path is not a file: {path}")

    extension = path.suffix.lower()
    if extension not in {".pdf", ".docx"}:
        raise DocumentExtractionError(
            f"Unsupported document type '{path.suffix}'. Supported types are .pdf and .docx."
        )

    try:
        if path.stat().st_size == 0:
            raise DocumentExtractionError(f"Document file is empty: {path.name}")
    except OSError as error:
        raise DocumentExtractionError(f"Unable to read document: {path.name}") from error

    if extension == ".pdf":
        segments = _extract_pdf(path)
        file_type: DocumentFileType = "pdf"
    else:
        segments = _extract_docx(path)
        file_type = "docx"

    full_text = "\n".join(segment.text for segment in segments)
    if not full_text.strip():
        raise DocumentExtractionError(
            f"No extractable text found in document: {path.name}"
        )

    return DocumentExtractionResult(
        filename=path.name,
        file_type=file_type,
        segments=segments,
        full_text=full_text,
        character_count=len(full_text),
    )


def _extract_pdf(path: Path) -> list[ExtractedSegment]:
    """Extract non-blank text from each PDF page, using 1-based page numbers."""
    try:
        with pymupdf.open(path) as pdf_document:
            if pdf_document.needs_pass:
                raise DocumentExtractionError(
                    f"PDF is password protected and cannot be read: {path.name}"
                )
            segments = []
            segments = []
            for page_number, page in enumerate(pdf_document, start=1):
                try:
                    text = page.get_text("text").strip()
                except (RuntimeError, ValueError) as error:
                    raise DocumentExtractionError(
                        f"Unable to extract text from PDF page {page_number}: {path.name}"
                    ) from error

                if text:
                    extracted_text = text
                    try:
                        table_extractor = ExperimentalTableExtractor()
                        words = [
                            CoordinateWord(
                                x0=float(word[0]),
                                y0=float(word[1]),
                                x1=float(word[2]),
                                y1=float(word[3]),
                                text=str(word[4]),
                            )
                            for word in page.get_text("words", sort=True)
                        ]
                        table_page = table_extractor.extract_page(
                            words,
                            page_number=page_number,
                            page_width=float(page.rect.width),
                            original_text=text,
                        )
                        if table_page.tables and not any(
                            table.requires_review for table in table_page.tables
                        ):
                            reconstructed_text = table_page.ordered_text.strip()
                            if reconstructed_text:
                                extracted_text = reconstructed_text
                    except Exception as error:
                        _LOGGER.warning(
                            "Experimental PDF table extraction failed on page %s "
                            "(%s); using native text.",
                            page_number,
                            type(error).__name__,
                        )

                    segments.append(
                        ExtractedSegment(
                            text=extracted_text,
                            page_number=page_number,
                        )
                    )
            return segments
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as error:
        raise DocumentExtractionError(f"Invalid or unreadable PDF: {path.name}") from error


def _extract_docx(path: Path) -> list[ExtractedSegment]:
    """Extract non-blank DOCX paragraphs, preserving their 1-based positions."""
    try:
        word_document = Document(path)
    except (BadZipFile, PackageNotFoundError, XMLSyntaxError) as error:
        raise DocumentExtractionError(
            f"Invalid or unreadable DOCX document: {path.name}"
        ) from error

    segments = []
    for paragraph_number, paragraph in enumerate(word_document.paragraphs, start=1):
        text = paragraph.text.strip()
        if text:
            segments.append(
                ExtractedSegment(text=text, paragraph_number=paragraph_number)
            )
    return segments
