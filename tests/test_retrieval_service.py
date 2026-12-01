"""Tests for source-aware semantic retrieval."""

from pathlib import Path

import pytest

from backend.app.services.embedding_service import (
    EmbeddedChunk,
    EmbeddingError,
    EmbeddingService,
)
from backend.app.services.retrieval_service import (
    EmptyCollectionError,
    RetrievedChunk,
    RetrievalError,
    RetrievalService,
)
from backend.app.services.text_processing import SourceLocation
from backend.app.services.vector_store import VectorSearchResult, VectorStoreError


def make_result(
    *,
    chunk_id: str = "handbook.pdf::pdf::chunk-2",
    text: str = "Official registration requirements.",
    filename: str = "handbook.pdf",
    file_type: str = "pdf",
    chunk_index: int = 2,
    source_locations: list[dict[str, int | None]] | None = None,
    similarity: float = 0.91,
    distance: float = 0.09,
    source_category: str = "official_srm_ap",
    source_filename: str | None = None,
    institution: str | None = None,
) -> VectorSearchResult:
    if source_locations is None:
        source_locations = [{"page_number": 6, "paragraph_number": None}]
    metadata = {
        "filename": filename,
        "file_type": file_type,
        "chunk_index": chunk_index,
        "source_category": source_category,
        "source_locations": source_locations,
    }
    if source_filename is not None:
        metadata["source_filename"] = source_filename
    if institution is not None:
        metadata["institution"] = institution
    return VectorSearchResult(
        chunk_id=chunk_id,
        text=text,
        metadata=metadata,
        distance=distance,
        similarity=similarity,
    )


class FakeVectorStore:
    def __init__(
        self,
        results: list[VectorSearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.calls: list[tuple[str, str, int]] = []
        self.count_calls: list[str] = []

    def search(
        self,
        query: str,
        collection_name: str,
        n_results: int,
    ) -> list[VectorSearchResult]:
        self.calls.append((query, collection_name, n_results))
        if self.error is not None:
            raise self.error
        return self.results[:n_results]

    def count(self, collection_name: str) -> int:
        self.count_calls.append(collection_name)
        return len(self.results)


def test_successful_retrieval_returns_chunk_and_source_metadata() -> None:
    store = FakeVectorStore([make_result()])

    results = RetrievalService(store).retrieve(
        "  What are registration requirements? ",
        "official_srm_ap",
    )

    assert results == [
        RetrievedChunk(
            chunk_id="handbook.pdf::pdf::chunk-2",
            text="Official registration requirements.",
            filename="handbook.pdf",
            file_type="pdf",
            chunk_index=2,
            source_locations=(SourceLocation(page_number=6),),
            similarity=0.91,
            distance=0.09,
            source_category="official_srm_ap",
        )
    ]
    assert store.calls == [
        ("What are registration requirements?", "official_srm_ap", 5)
    ]


def test_retrieval_selects_only_the_requested_collection() -> None:
    store = FakeVectorStore([make_result(source_category="supplementary_testing")])

    result = RetrievalService(store).retrieve(
        "Sample question",
        "supplementary_testing",
    )

    assert store.calls[0][1] == "supplementary_testing"
    assert result[0].source_category == "supplementary_testing"


def test_vit_retrieval_checks_and_searches_only_vit_collection() -> None:
    store = FakeVectorStore(
        [
            make_result(
                source_category="official_vit_ap",
                source_filename="VIT-AP Prospectus.pdf",
                institution="VIT-AP University",
            )
        ]
    )

    results = RetrievalService(store).retrieve(
        "What programmes are listed?",
        "official_vit_ap",
    )

    assert store.count_calls == ["official_vit_ap"]
    assert store.calls == [
        ("What programmes are listed?", "official_vit_ap", 5)
    ]
    assert results[0].source_category == "official_vit_ap"
    assert results[0].source_filename == "VIT-AP Prospectus.pdf"
    assert results[0].institution == "VIT-AP University"
    assert results[0].source_locations == (SourceLocation(page_number=6),)


def test_empty_vit_collection_fails_before_search() -> None:
    store = FakeVectorStore()

    with pytest.raises(EmptyCollectionError, match="collection is empty"):
        RetrievalService(store).retrieve(
            "What programmes are listed?",
            "official_vit_ap",
        )

    assert store.count_calls == ["official_vit_ap"]
    assert store.calls == []


def test_policy_retrieval_is_hard_routed_to_official_collection() -> None:
    store = FakeVectorStore([make_result()])

    RetrievalService(store).retrieve_policy("What is the enrollment policy?")

    assert store.calls == [
        ("What is the enrollment policy?", "official_srm_ap", 8)
    ]


@pytest.mark.parametrize(
    ("question", "page_number", "rank", "evidence"),
    [
        (
            "What is the annual tuition fee for CSE with AI/ML?",
            9,
            6,
            "AI/ML yearly tuition fee: ₹4,00,000",
        ),
        (
            "What is the Category A scholarship for CSE with AI/ML?",
            13,
            8,
            "CSE with AI/ML Category A: 90%, ₹40,000",
        ),
        (
            "What is the annual tuition fee for Product Engineering with AI?",
            9,
            3,
            "Product Engineering with AI yearly tuition fee: ₹4,60,000",
        ),
        (
            "What is the Category A scholarship for the specialised CSE programmes?",
            14,
            2,
            "Specialised CSE Category A: 90%, ₹36,000",
        ),
    ],
)
def test_default_policy_limit_includes_expected_admission_booklet_page(
    question: str,
    page_number: int,
    rank: int,
    evidence: str,
) -> None:
    filename = "Admission-Booklet-AY-2026-2027-Domestic.pdf"
    results = [
        make_result(
            chunk_id=f"{filename}::pdf::chunk-{index}",
            text=f"Unrelated official document excerpt {index}.",
            filename=filename,
            chunk_index=index,
            source_locations=[{"page_number": 40 + index, "paragraph_number": None}],
        )
        for index in range(1, 9)
    ]
    results[rank - 1] = make_result(
        chunk_id=f"{filename}::pdf::chunk-{rank}",
        text=evidence,
        filename=filename,
        chunk_index=rank,
        source_locations=[{"page_number": page_number, "paragraph_number": None}],
    )
    store = FakeVectorStore(results)

    retrieved = RetrievalService(store).retrieve_policy(question)

    expected_calls = [(question, "official_srm_ap", 8)]
    if "scholarship" in question.casefold():
        expected_calls.append(
            (
                "scholarship Category A concession percentage yearly tuition fee "
                "programme",
                "official_srm_ap",
                8,
            )
        )
    assert store.calls == expected_calls
    matching = [
        chunk
        for chunk in retrieved
        if chunk.filename == filename
        and any(location.page_number == page_number for location in chunk.source_locations)
        and evidence in chunk.text
    ]
    assert len(matching) == 1
    assert matching[0].source_category == "official_srm_ap"


def test_policy_retrieval_preserves_explicit_top_k_override() -> None:
    store = FakeVectorStore([make_result()])

    RetrievalService(store).retrieve_policy(
        "What is the enrollment policy?",
        top_k=3,
    )

    assert store.calls == [
        ("What is the enrollment policy?", "official_srm_ap", 3)
    ]


def test_regular_fee_query_ranks_exact_regular_row_before_scholarship_row() -> None:
    regular_row = (
        "Yearly Tuition Fees: programme: CSE with AI/ML; "
        "yearly_tuition_fee: ₹4,00,000"
    )
    scholarship_row = (
        "scholarship_category: Category A; concession: 90%; "
        "programme_group: CSE with AI/ML; yearly_tuition_fee: ₹40,000"
    )
    store = FakeVectorStore(
        [
            make_result(
                chunk_id="scholarship-row",
                text=scholarship_row,
                chunk_index=2,
                source_locations=[{"page_number": 13, "paragraph_number": None}],
                similarity=0.95,
                distance=0.05,
            ),
            make_result(
                chunk_id="regular-row",
                text=regular_row,
                chunk_index=1,
                source_locations=[{"page_number": 9, "paragraph_number": None}],
                similarity=0.8,
                distance=0.2,
            ),
        ]
    )

    retrieved = RetrievalService(store).retrieve_policy(
        "What is the annual tuition fee for CSE with AI/ML?"
    )

    assert retrieved[0].chunk_id == "regular-row"
    assert retrieved[0].text == regular_row
    assert [location.page_number for location in retrieved[0].source_locations] == [9]


def test_eligibility_queries_retrieve_requirements_from_multiple_pages() -> None:
    question = (
        "What are the eligibility criteria for admission to the B.Tech programme?"
    )
    page_chunks = {
        "minimum marks": make_result(
            chunk_id="eligibility-page-55",
            text=(
                "B.Tech eligibility: minimum marks in Class 10 and Class 12 "
                "are required for admission."
            ),
            chunk_index=55,
            source_locations=[{"page_number": 55, "paragraph_number": None}],
        ),
        "required subjects": make_result(
            chunk_id="eligibility-page-56",
            text=(
                "Physics and Mathematics are required. Accepted third subjects "
                "include Chemistry and Computer Science."
            ),
            chunk_index=56,
            source_locations=[{"page_number": 56, "paragraph_number": None}],
        ),
        "international qualifications": make_result(
            chunk_id="eligibility-page-57",
            text=(
                "B.Tech international qualifications include GCE A-Level and "
                "equivalent qualifications."
            ),
            chunk_index=57,
            source_locations=[{"page_number": 57, "paragraph_number": None}],
        ),
    }

    class MultiQueryStore:
        def __init__(self) -> None:
            self.calls = []

        def search(self, query, collection_name, n_results):
            self.calls.append((query, collection_name, n_results))
            matching = next(
                (
                    result
                    for marker, result in page_chunks.items()
                    if marker in query.casefold()
                ),
                None,
            )
            if matching is None and query == question:
                matching = page_chunks["minimum marks"]
            return [matching] if matching is not None else []

    store = MultiQueryStore()

    retrieved = RetrievalService(store).retrieve_policy(question)

    assert len(store.calls) == 4
    assert all(call[1:] == ("official_srm_ap", 8) for call in store.calls)
    assert {chunk.chunk_id for chunk in retrieved} == {
        "eligibility-page-55",
        "eligibility-page-56",
        "eligibility-page-57",
    }
    assert {
        location.page_number
        for chunk in retrieved
        for location in chunk.source_locations
    } == {55, 56, 57}


def test_semantically_returned_chunk_with_no_question_terms_is_rejected() -> None:
    store = FakeVectorStore(
        [
            make_result(
                chunk_id="irrelevant",
                text="Hostel dining facilities and campus life.",
                similarity=0.99,
                distance=0.01,
            ),
            make_result(
                chunk_id="relevant",
                text="B.Tech eligibility requires the stated minimum marks.",
                similarity=0.75,
                distance=0.25,
            ),
        ]
    )

    retrieved = RetrievalService(store).retrieve_policy(
        "B.Tech eligibility minimum marks"
    )

    assert [chunk.chunk_id for chunk in retrieved] == ["relevant"]


def test_category_a_b_c_scholarship_queries_remain_in_one_collection() -> None:
    question = "What are scholarship Categories A, B and C for B.Tech?"
    variants = RetrievalService._policy_query_variants(question)
    results_by_query = {
        query: [
            make_result(
                chunk_id=f"category-{category}",
                text=(
                    f"programme: B.Tech; scholarship_category: Category {category}; "
                    f"concession: {concession}; "
                    f"yearly_tuition_fee: {yearly_fee}"
                ),
                chunk_index=ord(category) - ord("A") + 1,
                source_locations=[
                    {"page_number": 13, "paragraph_number": None}
                ],
            )
        ]
        for category, concession, yearly_fee, query in zip(
            ("A", "B", "C"),
            ("90%", "75%", "50%"),
            ("fee-A", "fee-B", "fee-C"),
            variants,
            strict=True,
        )
    }

    class CategoryStore:
        def __init__(self) -> None:
            self.calls = []

        def search(self, query, collection_name, n_results):
            self.calls.append((query, collection_name, n_results))
            return results_by_query.get(query, [])

    store = CategoryStore()
    retrieved = RetrievalService(store).retrieve_policy(question)

    assert len(variants) == 3
    assert len(store.calls) == 4
    assert all(call[1] == "official_srm_ap" for call in store.calls)
    assert {
        chunk.chunk_id: (chunk.text.split("concession: ")[1].split(";")[0],
                         chunk.text.split("yearly_tuition_fee: ")[1])
        for chunk in retrieved
    } == {
        "category-A": ("90%", "fee-A"),
        "category-B": ("75%", "fee-B"),
        "category-C": ("50%", "fee-C"),
    }


def test_policy_retrieval_rejects_non_official_result_metadata() -> None:
    store = FakeVectorStore(
        [make_result(source_category="supplementary_testing")]
    )

    with pytest.raises(RetrievalError, match="does not match"):
        RetrievalService(store).retrieve_policy("What is the enrollment policy?")


def test_top_k_is_forwarded_to_vector_store_and_limits_results() -> None:
    store = FakeVectorStore(
        [
            make_result(chunk_id="first"),
            make_result(chunk_id="second", similarity=0.8, distance=0.2),
            make_result(chunk_id="third", similarity=0.7, distance=0.3),
        ]
    )

    results = RetrievalService(store).retrieve(
        "Question",
        "official_srm_ap",
        top_k=2,
    )

    assert [result.chunk_id for result in results] == ["first", "second"]
    assert store.calls == [("Question", "official_srm_ap", 2)]


@pytest.mark.parametrize("question", ["", " \t "])
def test_empty_question_is_rejected(question: str) -> None:
    with pytest.raises(RetrievalError, match="non-empty"):
        RetrievalService(FakeVectorStore()).retrieve(question, "official_srm_ap")


def test_invalid_collection_is_rejected_without_search() -> None:
    store = FakeVectorStore()

    with pytest.raises(RetrievalError, match="collection_name"):
        RetrievalService(store).retrieve("Question", "all_collections")
    assert store.calls == []


@pytest.mark.parametrize("top_k", [0, -1, True, 2.5])
def test_invalid_top_k_is_rejected(top_k) -> None:
    store = FakeVectorStore()

    with pytest.raises(RetrievalError, match="top_k"):
        RetrievalService(store).retrieve("Question", "official_srm_ap", top_k)
    assert store.calls == []


def test_no_matching_results_raises_clear_error() -> None:
    with pytest.raises(RetrievalError, match="No matching chunks"):
        RetrievalService(FakeVectorStore()).retrieve(
            "Question",
            "official_srm_ap",
        )


def test_embedding_failure_is_reported_clearly() -> None:
    store = FakeVectorStore(
        error=VectorStoreError(
            "Unable to search",
        )
    )
    store.error.__cause__ = EmbeddingError("model failed")

    with pytest.raises(RetrievalError, match="question embedding"):
        RetrievalService(store).retrieve("Question", "official_srm_ap")


def test_vector_store_failure_is_reported_clearly() -> None:
    store = FakeVectorStore(error=VectorStoreError("database unavailable"))

    with pytest.raises(RetrievalError, match="Vector search failed"):
        RetrievalService(store).retrieve("Question", "official_srm_ap")


def test_page_and_paragraph_metadata_are_preserved() -> None:
    store = FakeVectorStore(
        [
            make_result(
                filename="handbook.docx",
                file_type="docx",
                source_locations=[
                    {"page_number": 4, "paragraph_number": None},
                    {"page_number": None, "paragraph_number": 9},
                ],
            )
        ]
    )

    result = RetrievalService(store).retrieve(
        "Question",
        "official_srm_ap",
    )[0]

    assert result.filename == "handbook.docx"
    assert result.file_type == "docx"
    assert result.source_locations == (
        SourceLocation(page_number=4),
        SourceLocation(paragraph_number=9),
    )


def test_query_embedding_uses_vector_store_embedding_service(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from backend.app.services import embedding_service as embedding_module
    from backend.app.services.vector_store import VectorStore

    class FakeModel:
        def __init__(self) -> None:
            self.encoded_texts = []

        def encode(self, texts, **kwargs):
            self.encoded_texts.extend(texts)
            return [[1.0, 0.0] for _ in texts]

    model = FakeModel()
    model_names = []

    def load_model(model_name: str) -> FakeModel:
        model_names.append(model_name)
        return model

    monkeypatch.setattr(embedding_module, "SentenceTransformer", load_model)
    embedding_service = EmbeddingService()
    vector_store = VectorStore(tmp_path, embedding_service)
    vector_store.add_chunks(
        [
            EmbeddedChunk(
                chunk_id="official-chunk",
                filename="handbook.pdf",
                file_type="pdf",
                chunk_index=1,
                text="Registration policy.",
                source_locations=(SourceLocation(page_number=2),),
                embedding=(1.0, 0.0),
            )
        ],
        "official_srm_ap",
    )

    results = RetrievalService(vector_store).retrieve_policy(
        "How do I register?"
    )

    assert results[0].chunk_id == "official-chunk"
    assert model_names == ["all-MiniLM-L6-v2"]
    assert model.encoded_texts == ["How do I register?"]
