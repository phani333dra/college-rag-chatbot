"""Coordinate document extraction, chunking, embedding, and vector storage."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal

from backend.app.services.document_extraction import (
    DocumentExtractionResult,
    DocumentFileType,
    extract_document,
)
from backend.app.services.embedding_service import (
    EmbeddedChunk,
    EmbeddingService,
)
from backend.app.services.text_processing import TextChunk, chunk_document
from backend.app.services.vector_store import (
    COLLECTION_NAMES,
    SourceCategory,
    VectorStore,
)


class IngestionError(Exception):
    """Raised when a document cannot complete the full ingestion workflow."""


@dataclass(frozen=True)
class IngestionSummary:
    """Counts and destination for a successfully ingested document."""

    filename: str
    file_type: DocumentFileType
    source_category: SourceCategory
    extracted_segment_count: int
    generated_chunk_count: int
    stored_chunk_count: int
    collection_name: str
    status: Literal["completed"]


class IngestionService:
    """Run the existing document services in their required processing order."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        embedding_service: EmbeddingService | None = None,
        storage_path: str | Path = "data/chroma",
        chunk_size: int = 500,
        overlap: int = 75,
        extractor: Callable[[str | Path], DocumentExtractionResult] | None = None,
        chunker: Callable[..., list[TextChunk]] | None = None,
    ) -> None:
        if vector_store is not None and embedding_service is None:
            embedding_service = vector_store.embedding_service
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore(
            storage_path=storage_path,
            embedding_service=self.embedding_service,
        )
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.extractor = extractor or extract_document
        self.chunker = chunker or chunk_document

    def ingest_document(
        self,
        document_path: str | Path,
        source_category: SourceCategory | str | None = None,
        extracted_document: DocumentExtractionResult | None = None,
        source_filename: str | None = None,
    ) -> IngestionSummary:
        """Ingest one document into exactly its explicitly selected collection."""
        if source_category not in COLLECTION_NAMES:
            raise IngestionError(
                "A valid source_category is required: 'official_srm_ap', "
                "'official_vit_ap', or 'supplementary_testing'."
            )
        if source_filename is not None and (
            not isinstance(source_filename, str) or not source_filename.strip()
        ):
            raise IngestionError("source_filename must be a non-empty string.")

        try:
            document = extracted_document or self.extractor(document_path)
            if source_category == "official_vit_ap":
                document = replace(document, institution="VIT-AP University")
            if source_filename is not None:
                document = replace(document, source_filename=source_filename)
        except Exception as error:
            raise IngestionError("Document extraction failed.") from error

        try:
            chunks = self.chunker(
                document,
                chunk_size=self.chunk_size,
                overlap=self.overlap,
            )
            if not chunks:
                raise ValueError("The document produced no text chunks.")
        except Exception as error:
            raise IngestionError("Document text chunking failed.") from error

        try:
            embedded_chunks = self.embedding_service.embed_chunks(chunks)
            if len(embedded_chunks) != len(chunks) or not embedded_chunks:
                raise ValueError(
                    "Embedding output must contain one result for every text chunk."
                )
            if not all(isinstance(chunk, EmbeddedChunk) for chunk in embedded_chunks):
                raise ValueError("Embedding output contains an invalid chunk result.")
        except Exception as error:
            raise IngestionError("Document embedding failed.") from error

        try:
            stored_chunk_count = self.vector_store.add_chunks(
                embedded_chunks,
                source_category=source_category,
            )
            if stored_chunk_count != len(embedded_chunks):
                raise ValueError(
                    "The vector store did not store every generated embedding."
                )
        except Exception as error:
            raise IngestionError("Document vector storage failed.") from error

        return IngestionSummary(
            filename=document.filename,
            file_type=document.file_type,
            source_category=source_category,
            extracted_segment_count=len(document.segments),
            generated_chunk_count=len(chunks),
            stored_chunk_count=stored_chunk_count,
            collection_name=source_category,
            status="completed",
        )
