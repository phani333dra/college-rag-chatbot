"""Persist and search source-separated document embeddings with ChromaDB."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.config import Settings

from backend.app.services.embedding_service import EmbeddedChunk, EmbeddingService
from backend.app.services.text_processing import SourceLocation, TextChunk

SourceCategory = Literal[
    "official_srm_ap",
    "official_vit_ap",
    "supplementary_testing",
]
COLLECTION_NAMES = (
    "official_srm_ap",
    "official_vit_ap",
    "supplementary_testing",
)


class VectorStoreError(Exception):
    """Raised when vector storage or similarity search cannot be completed."""


@dataclass(frozen=True)
class VectorSearchResult:
    """A stored chunk match, including its provenance and cosine scores."""

    chunk_id: str
    text: str
    metadata: dict[str, object]
    distance: float
    similarity: float


class VectorStore:
    """Maintain isolated persistent collections for official and test sources."""

    def __init__(
        self,
        storage_path: str | Path = "data/chroma",
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.storage_path = Path(storage_path)
        self.embedding_service = embedding_service or EmbeddingService()
        try:
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.storage_path),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collections = {
                name: self._client.get_or_create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine"},
                )
                for name in COLLECTION_NAMES
            }
        except Exception as error:
            raise VectorStoreError(
                f"Unable to initialize ChromaDB storage at '{self.storage_path}'."
            ) from error

    def add_chunks(
        self,
        chunks: Sequence[EmbeddedChunk],
        source_category: SourceCategory,
    ) -> int:
        """Upsert chunks into only the explicitly selected source collection."""
        collection = self._get_collection(source_category)
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise VectorStoreError("chunks must be a non-empty sequence of EmbeddedChunk values.")
        if not chunks:
            raise VectorStoreError("At least one embedded chunk is required.")

        records: dict[str, tuple[str, list[float], dict[str, object]]] = {}
        for position, chunk in enumerate(chunks, start=1):
            if not isinstance(chunk, EmbeddedChunk):
                raise VectorStoreError(f"Chunk {position} is not an EmbeddedChunk.")
            if not isinstance(chunk.chunk_id, str) or not chunk.chunk_id.strip():
                raise VectorStoreError(f"Chunk {position} has an invalid chunk ID.")
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise VectorStoreError(f"Chunk {position} has no text.")
            if chunk.file_type not in {"pdf", "docx", "txt", "csv", "json", "jsonl"}:
                raise VectorStoreError(f"Chunk {position} has an unsupported file type.")
            if (chunk.dataset_owner is None) != (chunk.dataset_name is None):
                raise VectorStoreError(
                    f"Chunk {position} must include both dataset owner and dataset name."
                )
            has_dataset_provenance = any(
                value is not None
                for value in (
                    chunk.dataset_owner,
                    chunk.dataset_name,
                    chunk.source_platform,
                    chunk.repository_url,
                )
            )
            has_source_identity = (
                chunk.source_filename is not None or chunk.institution is not None
            )
            if (
                (
                    has_dataset_provenance
                    and source_category != "supplementary_testing"
                )
                or (
                    has_source_identity
                    and source_category
                    not in {"official_vit_ap", "supplementary_testing"}
                )
            ):
                raise VectorStoreError(
                    "External dataset chunks may only be stored in supplementary_testing."
                )
            if chunk.source_platform is not None and chunk.source_platform not in {
                "kaggle",
                "huggingface",
            }:
                raise VectorStoreError(
                    f"Chunk {position} has an unsupported source platform."
                )

            try:
                embedding = [float(value) for value in chunk.embedding]
            except (TypeError, ValueError) as error:
                raise VectorStoreError(
                    f"Chunk {position} has an invalid embedding vector."
                ) from error
            if not embedding or not all(math.isfinite(value) for value in embedding):
                raise VectorStoreError(
                    f"Chunk {position} embedding must contain finite values."
                )

            locations: list[dict[str, object]] = []
            for location in chunk.source_locations:
                if not isinstance(location, SourceLocation):
                    raise VectorStoreError(
                        f"Chunk {position} has invalid source location metadata."
                    )
                serialized_location: dict[str, object] = {
                    "page_number": location.page_number,
                    "paragraph_number": location.paragraph_number,
                }
                for field_name in (
                    "line_number",
                    "row_number",
                    "record_number",
                    "json_path",
                    "section",
                ):
                    value = getattr(location, field_name)
                    if value is not None:
                        serialized_location[field_name] = value
                locations.append(serialized_location)

            metadata: dict[str, object] = {
                "filename": chunk.filename,
                "file_type": chunk.file_type,
                "chunk_index": chunk.chunk_index,
                "source_locations": json.dumps(locations),
                "source_category": source_category,
            }
            if chunk.dataset_owner is not None and chunk.dataset_name is not None:
                metadata["dataset_owner"] = chunk.dataset_owner
                metadata["dataset_name"] = chunk.dataset_name
            if chunk.source_filename is not None:
                metadata["source_filename"] = chunk.source_filename
            for field_name in ("source_platform", "repository_url", "institution"):
                value = getattr(chunk, field_name)
                if value is not None:
                    if not isinstance(value, str) or not value.strip():
                        raise VectorStoreError(
                            f"Chunk {position} has invalid {field_name} metadata."
                        )
                    metadata[field_name] = value
            records[chunk.chunk_id] = (chunk.text, embedding, metadata)

        try:
            collection.upsert(
                ids=list(records),
                documents=[record[0] for record in records.values()],
                embeddings=[record[1] for record in records.values()],
                metadatas=[record[2] for record in records.values()],
            )
        except Exception as error:
            raise VectorStoreError(
                f"Unable to store chunks in the '{source_category}' collection."
            ) from error
        return len(records)

    def search(
        self,
        query: str,
        collection_name: str,
        n_results: int = 5,
    ) -> list[VectorSearchResult]:
        """Embed a query and search only the named collection."""
        collection = self._get_collection(collection_name)
        if not isinstance(query, str) or not query.strip():
            raise VectorStoreError("query must be a non-empty string.")
        if isinstance(n_results, bool) or not isinstance(n_results, int) or n_results <= 0:
            raise VectorStoreError("n_results must be a positive integer.")

        query_chunk = TextChunk(
            filename="__query__",
            file_type="pdf",
            chunk_index=0,
            text=query.strip(),
            word_count=len(query.split()),
            source_locations=(),
        )
        try:
            embedded_query = self.embedding_service.embed_chunks([query_chunk])[0]
            response = collection.query(
                query_embeddings=[list(embedded_query.embedding)],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as error:
            raise VectorStoreError(
                f"Unable to search the '{collection_name}' collection."
            ) from error

        result_ids = response["ids"][0]
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]
        results = []
        for chunk_id, text, stored_metadata, distance in zip(
            result_ids, documents, metadatas, distances, strict=True
        ):
            if text is None or stored_metadata is None or distance is None:
                continue
            metadata = dict(stored_metadata)
            try:
                location_data = json.loads(metadata.pop("source_locations"))
                if not isinstance(location_data, list) or not all(
                    isinstance(location, dict) for location in location_data
                ):
                    raise TypeError("source locations must be dictionaries")
                source_locations = [dict(location) for location in location_data]
            except (KeyError, TypeError, ValueError) as error:
                raise VectorStoreError(
                    "Stored source location metadata is invalid."
                ) from error
            metadata["source_locations"] = source_locations
            distance_value = float(distance)
            results.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=metadata,
                    distance=distance_value,
                    similarity=1.0 - distance_value,
                )
            )
        return results

    def count(self, collection_name: str) -> int:
        """Return the number of indexed chunks in one selected collection."""
        collection = self._get_collection(collection_name)
        try:
            return collection.count()
        except Exception as error:
            raise VectorStoreError(
                f"Unable to count chunks in the '{collection_name}' collection."
            ) from error

    def _get_collection(self, collection_name: str):
        """Return one explicitly selected collection; never search multiple."""
        if collection_name not in COLLECTION_NAMES:
            raise VectorStoreError(
                "collection_name must be 'official_srm_ap', 'official_vit_ap', "
                "or 'supplementary_testing'."
            )
        return self._collections[collection_name]
