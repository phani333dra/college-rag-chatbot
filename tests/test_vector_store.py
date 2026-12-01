"""Tests for persistent, source-separated ChromaDB storage."""

from pathlib import Path

import pytest

from backend.app.services.embedding_service import EmbeddedChunk, EmbeddingService
from backend.app.services.text_processing import SourceLocation
from backend.app.services.vector_store import (
    COLLECTION_NAMES,
    VectorSearchResult,
    VectorStore,
    VectorStoreError,
)


class FakeEmbeddingService:
    def __init__(self, vector: tuple[float, ...] = (1.0, 0.0)) -> None:
        self.vector = vector
        self.queries: list[str] = []

    def embed_chunks(self, chunks):
        self.queries.extend(chunk.text for chunk in chunks)
        query = chunks[0]
        return [
            EmbeddedChunk(
                chunk_id="query",
                filename=query.filename,
                file_type=query.file_type,
                chunk_index=query.chunk_index,
                text=query.text,
                source_locations=query.source_locations,
                embedding=self.vector,
            )
        ]


def make_embedded_chunk(
    chunk_id: str = "handbook.pdf::pdf::chunk-1",
    *,
    text: str = "Enrollment policy information.",
    filename: str = "handbook.pdf",
    file_type: str = "pdf",
    chunk_index: int = 1,
    source_locations: tuple[SourceLocation, ...] = (
        SourceLocation(page_number=3),
    ),
    embedding: tuple[float, ...] = (1.0, 0.0),
    source_filename: str | None = None,
    institution: str | None = None,
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk_id=chunk_id,
        filename=filename,
        file_type=file_type,
        chunk_index=chunk_index,
        text=text,
        source_locations=source_locations,
        embedding=embedding,
        source_filename=source_filename,
        institution=institution,
    )


def test_initializes_all_separate_collections(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "vectors", FakeEmbeddingService())

    assert set(store._collections) == set(COLLECTION_NAMES)
    assert store._collections["official_srm_ap"].name == "official_srm_ap"
    assert store._collections["official_vit_ap"].name == "official_vit_ap"
    assert store._collections["supplementary_testing"].name == "supplementary_testing"
    assert store._collections["official_vit_ap"].count() == 0


def test_storage_persists_after_reopening_client(tmp_path: Path) -> None:
    storage_path = tmp_path / "persistent"
    store = VectorStore(storage_path, FakeEmbeddingService())
    store.add_chunks([make_embedded_chunk()], "official_srm_ap")

    reopened = VectorStore(storage_path, FakeEmbeddingService())
    results = reopened.search("enrollment policy", "official_srm_ap")

    assert [result.chunk_id for result in results] == [
        "handbook.pdf::pdf::chunk-1"
    ]


def test_add_and_search_preserve_metadata_and_scores(tmp_path: Path) -> None:
    locations = (
        SourceLocation(page_number=3),
        SourceLocation(paragraph_number=8),
    )
    store = VectorStore(tmp_path, FakeEmbeddingService())
    chunk = make_embedded_chunk(
        filename="rules.docx",
        file_type="docx",
        chunk_index=4,
        source_locations=locations,
    )

    assert store.add_chunks([chunk], "official_srm_ap") == 1
    results = store.search("enrollment policy", "official_srm_ap")

    assert len(results) == 1
    result = results[0]
    assert isinstance(result, VectorSearchResult)
    assert result.text == chunk.text
    assert result.metadata == {
        "filename": "rules.docx",
        "file_type": "docx",
        "chunk_index": 4,
        "source_category": "official_srm_ap",
        "source_locations": [
            {"page_number": 3, "paragraph_number": None},
            {"page_number": None, "paragraph_number": 8},
        ],
    }
    assert result.distance == pytest.approx(0.0, abs=1e-6)
    assert result.similarity == pytest.approx(1.0, abs=1e-6)


def test_add_chunks_accepts_a_batch_and_orders_by_similarity(tmp_path: Path) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())
    chunks = [
        make_embedded_chunk(chunk_id="close", text="Relevant.", embedding=(1.0, 0.0)),
        make_embedded_chunk(chunk_id="far", text="Less relevant.", embedding=(0.0, 1.0)),
    ]

    assert store.add_chunks(chunks, "official_srm_ap") == 2
    results = store.search("policy", "official_srm_ap", n_results=2)

    assert [result.chunk_id for result in results] == ["close", "far"]
    assert results[0].similarity > results[1].similarity


def test_duplicate_ids_upsert_without_creating_duplicates(tmp_path: Path) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())
    original = make_embedded_chunk()
    replacement = make_embedded_chunk(text="Updated policy text.")

    assert store.add_chunks([original], "official_srm_ap") == 1
    assert store.add_chunks([replacement], "official_srm_ap") == 1
    results = store.search("policy", "official_srm_ap")

    assert len(results) == 1
    assert results[0].text == "Updated policy text."


@pytest.mark.parametrize("chunks", [[], None, "not chunks", [object()]])
def test_invalid_or_empty_insertions_are_rejected(tmp_path: Path, chunks) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())

    with pytest.raises(VectorStoreError):
        store.add_chunks(chunks, "official_srm_ap")


def test_invalid_source_category_is_rejected(tmp_path: Path) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())

    with pytest.raises(VectorStoreError, match="collection_name"):
        store.add_chunks([make_embedded_chunk()], "unclassified")


def test_collection_isolation_prevents_cross_source_results(tmp_path: Path) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())
    official = make_embedded_chunk(chunk_id="same-id", text="Official policy.")
    vit = make_embedded_chunk(
        chunk_id="same-id",
        text="VIT AP policy.",
        source_filename="original policy.pdf",
        institution="VIT-AP University",
    )
    supplementary = make_embedded_chunk(
        chunk_id="same-id",
        text="Supplementary sample policy.",
    )
    store.add_chunks([official], "official_srm_ap")
    store.add_chunks([vit], "official_vit_ap")
    store.add_chunks([supplementary], "supplementary_testing")

    official_results = store.search("policy", "official_srm_ap")
    vit_results = store.search("policy", "official_vit_ap")
    supplementary_results = store.search("policy", "supplementary_testing")

    assert [result.text for result in official_results] == ["Official policy."]
    assert [result.text for result in vit_results] == ["VIT AP policy."]
    assert [result.text for result in supplementary_results] == [
        "Supplementary sample policy."
    ]
    assert official_results[0].metadata["source_category"] == "official_srm_ap"
    assert vit_results[0].metadata["source_category"] == "official_vit_ap"
    assert vit_results[0].metadata["source_filename"] == "original policy.pdf"
    assert vit_results[0].metadata["institution"] == "VIT-AP University"
    assert vit_results[0].metadata["source_locations"] == [
        {"page_number": 3, "paragraph_number": None},
    ]
    assert supplementary_results[0].metadata["source_category"] == "supplementary_testing"


def test_count_reads_only_the_requested_collection(tmp_path: Path) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())
    store.add_chunks(
        [
            make_embedded_chunk(
                source_filename="original vit.pdf",
                institution="VIT-AP University",
            )
        ],
        "official_vit_ap",
    )

    assert store.count("official_vit_ap") == 1
    assert store.count("official_srm_ap") == 0
    assert store.count("supplementary_testing") == 0


@pytest.mark.parametrize(
    ("query", "collection_name", "n_results"),
    [
        ("  ", "official_srm_ap", 1),
        ("policy", "unknown", 1),
        ("policy", "official_srm_ap", 0),
        ("policy", "official_srm_ap", True),
    ],
)
def test_invalid_search_inputs_are_rejected(
    tmp_path: Path,
    query: str,
    collection_name: str,
    n_results: int,
) -> None:
    store = VectorStore(tmp_path, FakeEmbeddingService())

    with pytest.raises(VectorStoreError):
        store.search(query, collection_name, n_results)


def test_query_uses_injected_embedding_service(tmp_path: Path) -> None:
    embedding_service = FakeEmbeddingService()
    store = VectorStore(tmp_path, embedding_service)
    store.add_chunks([make_embedded_chunk()], "official_srm_ap")

    results = store.search("  enrollment requirements  ", "official_srm_ap")

    assert embedding_service.queries == ["enrollment requirements"]
    assert len(results) == 1


def test_query_reuses_sentence_transformer_embedding_service(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from backend.app.services import embedding_service as embedding_module

    class FakeModel:
        def __init__(self) -> None:
            self.encoded_texts = []

        def encode(self, texts, **kwargs):
            self.encoded_texts.extend(texts)
            return [[1.0, 0.0] for _ in texts]

    model = FakeModel()
    model_loads = []

    def fake_sentence_transformer(model_name: str) -> FakeModel:
        model_loads.append(model_name)
        return model

    monkeypatch.setattr(embedding_module, "SentenceTransformer", fake_sentence_transformer)
    embedding_service = EmbeddingService()
    store = VectorStore(tmp_path, embedding_service)
    store.add_chunks([make_embedded_chunk()], "official_srm_ap")

    result = store.search("enrollment policy", "official_srm_ap")

    assert result[0].chunk_id == "handbook.pdf::pdf::chunk-1"
    assert model_loads == ["all-MiniLM-L6-v2"]
    assert model.encoded_texts == ["enrollment policy"]
