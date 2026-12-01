"""Tests for the end-to-end document ingestion coordinator."""

from pathlib import Path
from typing import Any, Literal

import pymupdf
import pytest
from docx import Document

from backend.app.services.document_extraction import (
    DocumentExtractionError,
    DocumentExtractionResult,
    ExtractedSegment,
)
from backend.app.services.embedding_service import EmbeddedChunk, EmbeddingError
from backend.app.services.ingestion_service import (
    IngestionError,
    IngestionService,
    IngestionSummary,
)
from backend.app.services.text_processing import (
    SourceLocation,
    TextChunk,
)
from backend.app.services.vector_store import VectorStoreError


def create_pdf(path: Path, pages: list[str]) -> None:
    """Create a small PDF for an ingestion integration test."""
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        pdf.save(path)


def create_docx(path: Path, paragraphs: list[str]) -> None:
    """Create a small DOCX for an ingestion integration test."""
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(path)


class FakeEmbeddingService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[list[TextChunk]] = []

    def embed_chunks(self, chunks: list[TextChunk]) -> list[EmbeddedChunk]:
        self.calls.append(chunks)
        if self.error is not None:
            raise self.error
        return [
            EmbeddedChunk(
                chunk_id=f"{chunk.filename}::{chunk.file_type}::chunk-{chunk.chunk_index}",
                filename=chunk.filename,
                file_type=chunk.file_type,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                source_locations=chunk.source_locations,
                embedding=(1.0, 0.0),
                source_filename=chunk.source_filename,
                institution=chunk.institution,
            )
            for chunk in chunks
        ]


class FakeVectorStore:
    def __init__(
        self,
        error: Exception | None = None,
        stored_count: int | None = None,
    ) -> None:
        self.error = error
        self.stored_count = stored_count
        self.calls: list[tuple[list[EmbeddedChunk], str]] = []
        self.embedding_service = FakeEmbeddingService()

    def add_chunks(
        self,
        chunks: list[EmbeddedChunk],
        source_category: str,
    ) -> int:
        self.calls.append((chunks, source_category))
        if self.error is not None:
            raise self.error
        return self.stored_count if self.stored_count is not None else len(chunks)


def make_extraction_result(
    segments: list[ExtractedSegment],
    *,
    filename: str = "sample.pdf",
    file_type: Literal["pdf", "docx"] = "pdf",
) -> DocumentExtractionResult:
    full_text = "\n".join(segment.text for segment in segments)
    return DocumentExtractionResult(
        filename=filename,
        file_type=file_type,
        segments=segments,
        full_text=full_text,
        character_count=len(full_text),
    )


def test_successful_pdf_ingestion_returns_summary_and_preserves_page_source(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "policy.pdf"
    create_pdf(pdf_path, ["Admissions details.", "Tuition details."])
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()
    service = IngestionService(
        vector_store=vector_store,
        embedding_service=embedding_service,
        chunk_size=2,
        overlap=0,
    )

    summary = service.ingest_document(pdf_path, "official_srm_ap")

    assert summary == IngestionSummary(
        filename="policy.pdf",
        file_type="pdf",
        source_category="official_srm_ap",
        extracted_segment_count=2,
        generated_chunk_count=2,
        stored_chunk_count=2,
        collection_name="official_srm_ap",
        status="completed",
    )
    stored_chunks, category = vector_store.calls[0]
    assert category == "official_srm_ap"
    assert [chunk.source_locations for chunk in stored_chunks] == [
        (SourceLocation(page_number=1),),
        (SourceLocation(page_number=2),),
    ]


def test_successful_docx_ingestion_preserves_paragraph_source(
    tmp_path: Path,
) -> None:
    docx_path = tmp_path / "guide.docx"
    create_docx(docx_path, ["First paragraph.", "", "Third paragraph."])
    vector_store = FakeVectorStore()
    service = IngestionService(
        vector_store=vector_store,
        embedding_service=FakeEmbeddingService(),
        chunk_size=2,
        overlap=0,
    )

    summary = service.ingest_document(docx_path, "supplementary_testing")

    assert summary.file_type == "docx"
    assert summary.source_category == "supplementary_testing"
    assert summary.collection_name == "supplementary_testing"
    stored_chunks, _ = vector_store.calls[0]
    assert [location for chunk in stored_chunks for location in chunk.source_locations] == [
        SourceLocation(paragraph_number=1),
        SourceLocation(paragraph_number=3),
    ]


def test_services_run_in_required_order() -> None:
    events = []
    document = make_extraction_result(
        [ExtractedSegment("Source content.", page_number=1)]
    )
    chunk = TextChunk(
        filename="sample.pdf",
        file_type="pdf",
        chunk_index=1,
        text="Source content.",
        word_count=2,
        source_locations=(SourceLocation(page_number=1),),
    )

    def extractor(path: str | Path) -> DocumentExtractionResult:
        events.append("extract")
        return document

    def chunker(
        extracted: DocumentExtractionResult, **kwargs: Any
    ) -> list[TextChunk]:
        events.append("chunk")
        return [chunk]

    class OrderedEmbedder(FakeEmbeddingService):
        def embed_chunks(self, chunks: list[TextChunk]) -> list[EmbeddedChunk]:
            events.append("embed")
            return super().embed_chunks(chunks)

    class OrderedStore(FakeVectorStore):
        def add_chunks(self, chunks: list[EmbeddedChunk], source_category: str) -> int:
            events.append("store")
            return super().add_chunks(chunks, source_category)

    service = IngestionService(
        vector_store=OrderedStore(),
        embedding_service=OrderedEmbedder(),
        extractor=extractor,
        chunker=chunker,
    )

    service.ingest_document("ignored.pdf", "official_srm_ap")

    assert events == ["extract", "chunk", "embed", "store"]


@pytest.mark.parametrize(
    ("source_category", "expected_collection"),
    [
        ("official_srm_ap", "official_srm_ap"),
        ("supplementary_testing", "supplementary_testing"),
    ],
)
def test_source_category_routes_to_only_matching_collection(
    source_category: str,
    expected_collection: str,
) -> None:
    store = FakeVectorStore()
    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbeddingService(),
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("Text.", page_number=1)]
        ),
    )

    summary = service.ingest_document("untrusted-name.pdf", source_category)

    assert store.calls[0][1] == expected_collection
    assert summary.collection_name == expected_collection


def test_vit_ingestion_preserves_institution_filename_and_page_provenance() -> None:
    store = FakeVectorStore()
    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbeddingService(),
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("VIT AP policy text.", page_number=7)],
            filename="sanitized_policy.pdf",
        ),
    )

    summary = service.ingest_document(
        "sanitized_policy.pdf",
        "official_vit_ap",
        source_filename="VIT AP policy + rules.pdf",
    )

    stored_chunks, source_category = store.calls[0]
    assert summary.source_category == "official_vit_ap"
    assert source_category == "official_vit_ap"
    assert stored_chunks[0].institution == "VIT-AP University"
    assert stored_chunks[0].source_filename == "VIT AP policy + rules.pdf"
    assert stored_chunks[0].source_locations == (SourceLocation(page_number=7),)


def test_missing_source_category_fails_before_extraction() -> None:
    def extractor(path: str | Path) -> DocumentExtractionResult:
        pytest.fail("Extraction must not run without an explicit source category.")

    service = IngestionService(
        vector_store=FakeVectorStore(),
        embedding_service=FakeEmbeddingService(),
        extractor=extractor,
    )

    with pytest.raises(IngestionError, match="source_category is required"):
        service.ingest_document("official-looking-name.pdf")


def test_invalid_source_category_is_rejected() -> None:
    service = IngestionService(
        vector_store=FakeVectorStore(),
        embedding_service=FakeEmbeddingService(),
        extractor=lambda path: pytest.fail("Invalid category must be rejected first."),
    )

    with pytest.raises(IngestionError, match="valid source_category"):
        service.ingest_document("document.pdf", "official")


def test_extraction_failure_is_reported_without_storage() -> None:
    store = FakeVectorStore()

    def fail_extraction(path: str | Path) -> DocumentExtractionResult:
        raise DocumentExtractionError("invalid document")

    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbeddingService(),
        extractor=fail_extraction,
    )

    with pytest.raises(IngestionError, match="extraction failed"):
        service.ingest_document("broken.pdf", "official_srm_ap")
    assert store.calls == []


def test_chunking_failure_is_reported_without_storage() -> None:
    store = FakeVectorStore()

    def fail_chunking(document: DocumentExtractionResult, **kwargs: Any) -> list[TextChunk]:
        raise ValueError("chunker failed")

    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbeddingService(),
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("Text.", page_number=1)]
        ),
        chunker=fail_chunking,
    )

    with pytest.raises(IngestionError, match="chunking failed"):
        service.ingest_document("document.pdf", "official_srm_ap")
    assert store.calls == []


def test_embedding_failure_is_reported_without_storage() -> None:
    store = FakeVectorStore()
    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbeddingService(EmbeddingError("model failed")),
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("Text.", page_number=1)]
        ),
    )

    with pytest.raises(IngestionError, match="embedding failed"):
        service.ingest_document("document.pdf", "official_srm_ap")
    assert store.calls == []


def test_storage_failure_is_reported() -> None:
    service = IngestionService(
        vector_store=FakeVectorStore(VectorStoreError("database unavailable")),
        embedding_service=FakeEmbeddingService(),
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("Text.", page_number=1)]
        ),
    )

    with pytest.raises(IngestionError, match="vector storage failed"):
        service.ingest_document("document.pdf", "official_srm_ap")


def test_empty_document_fails_and_is_not_stored(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.pdf"
    create_pdf(empty_path, [""])
    store = FakeVectorStore()
    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbeddingService(),
    )

    with pytest.raises(IngestionError, match="extraction failed"):
        service.ingest_document(empty_path, "official_srm_ap")
    assert store.calls == []


def test_empty_chunk_output_is_not_embedded_or_stored() -> None:
    embedder = FakeEmbeddingService()
    store = FakeVectorStore()
    service = IngestionService(
        vector_store=store,
        embedding_service=embedder,
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("Text.", page_number=1)]
        ),
        chunker=lambda document, **kwargs: [],
    )

    with pytest.raises(IngestionError, match="chunking failed"):
        service.ingest_document("document.pdf", "official_srm_ap")
    assert embedder.calls == []
    assert store.calls == []


def test_storage_count_mismatch_does_not_report_success() -> None:
    service = IngestionService(
        vector_store=FakeVectorStore(stored_count=0),
        embedding_service=FakeEmbeddingService(),
        extractor=lambda path: make_extraction_result(
            [ExtractedSegment("Text.", page_number=1)]
        ),
    )

    with pytest.raises(IngestionError, match="vector storage failed"):
        service.ingest_document("document.pdf", "official_srm_ap")
