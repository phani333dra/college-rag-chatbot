"""Tests for Sentence Transformers embedding generation."""

from typing import Any

import numpy as np
import pytest

from backend.app.services.embedding_service import (
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    EmbeddingError,
    EmbeddingService,
)
from backend.app.services.text_processing import SourceLocation, TextChunk


def make_chunk(
    text: str | None = "Example text.",
    *,
    filename: str = "handbook.pdf",
    file_type: str = "pdf",
    chunk_index: int = 1,
    source_locations: tuple[SourceLocation, ...] = (SourceLocation(page_number=2),),
) -> TextChunk:
    """Build an existing TextChunk value without document or model I/O."""
    return TextChunk(
        filename=filename,
        file_type=file_type,
        chunk_index=chunk_index,
        text=text,
        word_count=len(text.split()) if isinstance(text, str) else 0,
        source_locations=source_locations,
    )


class FakeModel:
    def __init__(self, vectors: Any = None, error: Exception | None = None) -> None:
        self.vectors = vectors
        self.error = error
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        self.calls.append((texts, kwargs))
        if self.error is not None:
            raise self.error
        if self.vectors is not None:
            return self.vectors
        return np.array([[3.0, 4.0] for _ in texts])


def test_successful_embedding_uses_default_model_and_normalizes(monkeypatch) -> None:
    model = FakeModel()
    loaded_models = []

    def fake_sentence_transformer(model_name: str) -> FakeModel:
        loaded_models.append(model_name)
        return model

    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        fake_sentence_transformer,
    )

    result = EmbeddingService().embed_chunks([make_chunk()])

    assert loaded_models == [DEFAULT_MODEL_NAME]
    assert len(result) == 1
    assert isinstance(result[0], EmbeddedChunk)
    assert result[0].embedding == pytest.approx((0.6, 0.8))
    assert model.calls[0][1]["normalize_embeddings"] is True


def test_multiple_chunks_get_one_vector_each(monkeypatch) -> None:
    model = FakeModel()
    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        lambda model_name: model,
    )
    chunks = [make_chunk("First."), make_chunk("Second.", chunk_index=2)]

    results = EmbeddingService().embed_chunks(chunks)

    assert len(results) == 2
    assert [result.embedding for result in results] == [
        pytest.approx((0.6, 0.8)),
        pytest.approx((0.6, 0.8)),
    ]
    assert model.calls[0][0] == ["First.", "Second."]


def test_chunk_identity_and_source_metadata_are_preserved(monkeypatch) -> None:
    model = FakeModel()
    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        lambda model_name: model,
    )
    locations = (
        SourceLocation(page_number=4),
        SourceLocation(paragraph_number=7),
    )
    chunk = make_chunk(
        "Policy text.",
        filename="source.docx",
        file_type="docx",
        chunk_index=3,
        source_locations=locations,
    )

    result = EmbeddingService("custom-model").embed_chunks([chunk])[0]

    assert result.chunk_id == "source.docx::docx::chunk-3"
    assert result.filename == "source.docx"
    assert result.file_type == "docx"
    assert result.chunk_index == 3
    assert result.text == "Policy text."
    assert result.source_locations == locations


def test_empty_input_is_rejected() -> None:
    with pytest.raises(EmbeddingError, match="At least one text chunk"):
        EmbeddingService().embed_chunks([])


@pytest.mark.parametrize(
    "chunks",
    [
        None,
        "not a sequence of chunks",
        [object()],
        [make_chunk(" \n\t ")],
        [make_chunk(text=None)],
    ],
)
def test_invalid_input_is_rejected(chunks) -> None:
    with pytest.raises(EmbeddingError):
        EmbeddingService().embed_chunks(chunks)


def test_model_loading_failure_is_reported(monkeypatch) -> None:
    def fail_to_load(model_name: str) -> None:
        raise OSError("model files unavailable")

    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        fail_to_load,
    )

    with pytest.raises(EmbeddingError, match="Failed to load embedding model"):
        EmbeddingService().embed_chunks([make_chunk()])


def test_encoding_failure_is_reported(monkeypatch) -> None:
    model = FakeModel(error=RuntimeError("encoder failed"))
    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        lambda model_name: model,
    )

    with pytest.raises(EmbeddingError, match="Failed to encode text chunks"):
        EmbeddingService().embed_chunks([make_chunk()])


def test_vector_dimensions_and_finite_values_are_validated(monkeypatch) -> None:
    model = FakeModel(vectors=[[1.0, float("nan")]])
    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        lambda model_name: model,
    )

    with pytest.raises(EmbeddingError, match="non-finite"):
        EmbeddingService().embed_chunks([make_chunk()])


def test_unexpected_vector_dimensions_are_rejected(monkeypatch) -> None:
    model = FakeModel(vectors=[1.0, 2.0])
    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        lambda model_name: model,
    )

    with pytest.raises(EmbeddingError, match="unexpected number of vectors"):
        EmbeddingService().embed_chunks([make_chunk()])


def test_model_is_loaded_once_and_reused(monkeypatch) -> None:
    model = FakeModel()
    loaded_models = []

    def fake_sentence_transformer(model_name: str) -> FakeModel:
        loaded_models.append(model_name)
        return model

    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        fake_sentence_transformer,
    )
    service = EmbeddingService()

    service.embed_chunks([make_chunk()])
    service.embed_chunks([make_chunk("Another chunk.", chunk_index=2)])

    assert loaded_models == [DEFAULT_MODEL_NAME]
    assert len(model.calls) == 2


def test_model_name_and_normalization_are_configurable(monkeypatch) -> None:
    model = FakeModel()
    loaded_models = []

    def fake_sentence_transformer(model_name: str) -> FakeModel:
        loaded_models.append(model_name)
        return model

    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        fake_sentence_transformer,
    )

    result = EmbeddingService(
        model_name="custom-model",
        normalize_embeddings=False,
    ).embed_chunks([make_chunk()])

    assert loaded_models == ["custom-model"]
    assert result[0].embedding == (3.0, 4.0)
    assert model.calls[0][1]["normalize_embeddings"] is False
