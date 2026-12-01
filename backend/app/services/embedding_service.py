"""Generate normalized Sentence Transformers embeddings for document chunks."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.app.services.text_processing import SourceLocation, TextChunk

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingError(Exception):
    """Raised when an embedding model cannot produce valid chunk vectors."""


@dataclass(frozen=True)
class EmbeddedChunk:
    """A text chunk and its vector, ready for a later vector-storage step."""

    chunk_id: str
    filename: str
    file_type: Literal["pdf", "docx", "txt", "csv", "json", "jsonl"]
    chunk_index: int
    text: str
    source_locations: tuple[SourceLocation, ...]
    embedding: tuple[float, ...]
    dataset_owner: str | None = None
    dataset_name: str | None = None
    source_filename: str | None = None
    source_platform: str | None = None
    repository_url: str | None = None
    institution: str | None = None


class EmbeddingService:
    """Load one embedding model on demand and reuse it across calls."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        normalize_embeddings: bool = True,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(normalize_embeddings, bool):
            raise ValueError("normalize_embeddings must be a boolean.")

        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._model: SentenceTransformer | None = None

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[EmbeddedChunk]:
        """Create one finite, normalized vector for each supplied text chunk."""
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise EmbeddingError("chunks must be a non-empty sequence of TextChunk values.")
        if not chunks:
            raise EmbeddingError("At least one text chunk is required.")

        for position, chunk in enumerate(chunks, start=1):
            if not isinstance(chunk, TextChunk):
                raise EmbeddingError(f"Chunk {position} is not a TextChunk.")
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise EmbeddingError(f"Chunk {position} has no valid text to embed.")

        model = self._get_model()
        try:
            encoded = model.encode(
                [chunk.text for chunk in chunks],
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
        except Exception as error:
            raise EmbeddingError("Failed to encode text chunks.") from error

        try:
            vectors = np.asarray(encoded, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise EmbeddingError("The embedding model returned invalid vector data.") from error

        if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0:
            raise EmbeddingError(
                "The embedding model returned an unexpected number of vectors or dimensions."
            )
        if not np.isfinite(vectors).all():
            raise EmbeddingError("The embedding model returned non-finite vector values.")

        results = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            embedding = tuple(float(value) for value in vector)
            if self.normalize_embeddings:
                # Normalize locally as a safeguard for model implementations or mocks.
                magnitude = float(np.linalg.norm(vector))
                if not isfinite(magnitude) or magnitude == 0:
                    raise EmbeddingError(
                        "The embedding model returned a vector that cannot be normalized."
                    )
                embedding = tuple(value / magnitude for value in embedding)

            results.append(
                EmbeddedChunk(
                    chunk_id=_build_chunk_id(chunk),
                    filename=chunk.filename,
                    file_type=chunk.file_type,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    source_locations=chunk.source_locations,
                    embedding=embedding,
                    dataset_owner=chunk.dataset_owner,
                    dataset_name=chunk.dataset_name,
                    source_filename=chunk.source_filename,
                    source_platform=chunk.source_platform,
                    repository_url=chunk.repository_url,
                    institution=chunk.institution,
                )
            )

        return results

    def _get_model(self) -> SentenceTransformer:
        """Create the model the first time it is needed and then reuse it."""
        if self._model is None:
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as error:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}'."
                ) from error
        return self._model


def _build_chunk_id(chunk: TextChunk) -> str:
    if chunk.dataset_owner is not None and chunk.dataset_name is not None:
        source_filename = chunk.source_filename or chunk.filename
        source_platform = chunk.source_platform or "kaggle"
        return (
            f"{source_platform}::{chunk.dataset_owner}/{chunk.dataset_name}::"
            f"{source_filename}::{chunk.file_type}::chunk-{chunk.chunk_index}"
        )
    return f"{chunk.filename}::{chunk.file_type}::chunk-{chunk.chunk_index}"
