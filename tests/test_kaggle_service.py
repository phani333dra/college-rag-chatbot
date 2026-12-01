import inspect
import json
import zipfile
from pathlib import Path

import pytest

from backend.app.services import kaggle_service
from backend.app.services.answer_service import AnswerService
from backend.app.services.document_extraction import (
    DocumentExtractionResult,
    ExtractedSegment,
)
from backend.app.services.embedding_service import EmbeddedChunk, EmbeddingService
from backend.app.services.ingestion_service import IngestionService, IngestionSummary
from backend.app.services.kaggle_service import (
    KaggleIntegrationError,
    KaggleService,
    _extract_zip_safely,
    _parse_dataset_identifier,
)
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.text_processing import SourceLocation, TextChunk, chunk_document
from backend.app.services.vector_store import VectorStore, VectorStoreError


class FakeIngestionService:
    def __init__(self) -> None:
        self.calls = []

    def ingest_document(self, document_path, source_category, extracted_document):
        self.calls.append(
            (Path(document_path), source_category, extracted_document)
        )
        return IngestionSummary(
            filename=extracted_document.filename,
            file_type=extracted_document.file_type,
            source_category=source_category,
            extracted_segment_count=len(extracted_document.segments),
            generated_chunk_count=1,
            stored_chunk_count=1,
            collection_name=source_category,
            status="completed",
        )


class FakeKaggleApi:
    def __init__(self, dataset_files: dict[str, str] | None = None) -> None:
        self.dataset_files = dataset_files or {"records.csv": "name,score\nAda,10\n"}
        self.calls = []

    def authenticate(self) -> None:
        self.authenticated = True

    def dataset_download_files(self, dataset, path, quiet, unzip):
        self.calls.append((dataset, path, quiet, unzip))
        archive_path = Path(path) / "dataset.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            for filename, contents in self.dataset_files.items():
                archive.writestr(filename, contents)


@pytest.mark.parametrize(
    "identifier",
    ["owner/dataset", "my-owner/data_set-01", "owner123/dataset.v2"],
)
def test_accepts_safe_dataset_identifiers(identifier: str) -> None:
    owner, dataset = _parse_dataset_identifier(identifier)

    assert f"{owner}/{dataset}" == identifier


@pytest.mark.parametrize(
    "identifier",
    [
        "../dataset",
        "owner/../../escape",
        r"owner\dataset",
        "owner/dataset/extra",
        "/dataset",
        "owner/",
        "con/dataset",
        "owner/CON.txt",
        "owner/dataset.",
        "owner:token/dataset",
    ],
)
def test_rejects_unsafe_dataset_identifiers(identifier: str) -> None:
    with pytest.raises(KaggleIntegrationError, match="owner/dataset"):
        _parse_dataset_identifier(identifier)


def test_text_parser_preserves_line_and_markdown_section(tmp_path: Path) -> None:
    path = tmp_path / "guide.txt"
    path.write_text("# Enrollment\nApply online.\n\nFees:\nCheck the portal.\n", encoding="utf-8")

    document = KaggleService(FakeIngestionService()).parse_file(
        path,
        "owner/dataset",
        source_filename="nested/guide.txt",
    )

    assert document is not None
    assert document.file_type == "txt"
    assert document.dataset_owner == "owner"
    assert document.dataset_name == "dataset"
    assert document.source_filename == "nested/guide.txt"
    assert document.segments == [
        ExtractedSegment(text="# Enrollment", line_number=1, section="Enrollment"),
        ExtractedSegment(text="Apply online.", line_number=2, section="Enrollment"),
        ExtractedSegment(text="Fees:", line_number=4, section="Fees"),
        ExtractedSegment(text="Check the portal.", line_number=5, section="Fees"),
    ]


def test_text_chunking_preserves_kaggle_line_and_section_provenance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "guide.txt"
    path.write_text("# Enrollment\nApply online today.\n", encoding="utf-8")
    document = KaggleService(FakeIngestionService()).parse_file(path, "owner/dataset")

    assert document is not None
    chunks = chunk_document(document, chunk_size=20, overlap=0)

    assert chunks[0].source_locations == (
        SourceLocation(line_number=1, section="Enrollment"),
        SourceLocation(line_number=2, section="Enrollment"),
    )


def test_embedding_preserves_dataset_provenance_and_namespaces_chunk_ids(
    monkeypatch,
) -> None:
    class FakeModel:
        def encode(self, texts, **kwargs):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        "backend.app.services.embedding_service.SentenceTransformer",
        lambda model_name: FakeModel(),
    )
    chunks = [
        TextChunk(
            filename="records.csv",
            file_type="csv",
            chunk_index=1,
            text="course: CSE",
            word_count=2,
            source_locations=(SourceLocation(row_number=2),),
            dataset_owner=owner,
            dataset_name=dataset,
            source_filename="records.csv",
        )
        for owner, dataset in (("owner_a", "dataset"), ("owner_b", "dataset"))
    ]

    embedded_chunks = EmbeddingService().embed_chunks(chunks)

    assert embedded_chunks[0].chunk_id == (
        "kaggle::owner_a/dataset::records.csv::csv::chunk-1"
    )
    assert embedded_chunks[1].chunk_id == (
        "kaggle::owner_b/dataset::records.csv::csv::chunk-1"
    )
    assert embedded_chunks[0].source_locations == chunks[0].source_locations
    assert embedded_chunks[0].dataset_owner == "owner_a"
    assert embedded_chunks[0].dataset_name == "dataset"


def test_csv_parser_preserves_headers_and_physical_row_numbers(tmp_path: Path) -> None:
    path = tmp_path / "items.csv"
    path.write_text("course,fee\nCSE,1200\n, \nECE,1500\n", encoding="utf-8")

    document = KaggleService(FakeIngestionService()).parse_file(path, "owner/dataset")

    assert document is not None
    assert document.file_type == "csv"
    assert [segment.text for segment in document.segments] == [
        "course: CSE | fee: 1200",
        "course: ECE | fee: 1500",
    ]
    assert [segment.row_number for segment in document.segments] == [2, 4]


def test_json_parser_preserves_record_numbers_and_json_paths(tmp_path: Path) -> None:
    path = tmp_path / "records.json"
    path.write_text(
        json.dumps(
            [
                {"student": {"name": "Ada", "active": True}},
                {"student": {"name": "Lin"}},
            ]
        ),
        encoding="utf-8",
    )

    document = KaggleService(FakeIngestionService()).parse_file(path, "owner/dataset")

    assert document is not None
    assert document.file_type == "json"
    assert [segment.record_number for segment in document.segments] == [1, 1, 2]
    assert [segment.json_path for segment in document.segments] == [
        "$[0].student.name",
        "$[0].student.active",
        "$[1].student.name",
    ]
    assert document.segments[0].text == '$[0].student.name: "Ada"'


def test_jsonl_parser_preserves_physical_lines_records_and_paths(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"event":"open"}\n\n{"event":"close"}\n', encoding="utf-8")

    document = KaggleService(FakeIngestionService()).parse_file(path, "owner/dataset")

    assert document is not None
    assert document.file_type == "jsonl"
    assert [segment.record_number for segment in document.segments] == [1, 2]
    assert [segment.line_number for segment in document.segments] == [1, 3]
    assert [segment.json_path for segment in document.segments] == [
        "$.event",
        "$.event",
    ]


def test_pdf_parser_reuses_existing_extractor_and_adds_dataset_provenance(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "policy.pdf"
    path.write_bytes(b"fixture")
    extracted = DocumentExtractionResult(
        filename=path.name,
        file_type="pdf",
        segments=[ExtractedSegment(text="Page text.", page_number=2)],
        full_text="Page text.",
        character_count=10,
    )
    calls = []

    def fake_extract_document(actual_path):
        calls.append(actual_path)
        return extracted

    monkeypatch.setattr(kaggle_service, "extract_document", fake_extract_document)

    result = KaggleService(FakeIngestionService()).parse_file(
        path,
        "owner/dataset",
        "folder/policy.pdf",
    )

    assert calls == [path]
    assert result is not None
    assert result.file_type == "pdf"
    assert result.segments[0].page_number == 2
    assert result.dataset_owner == "owner"
    assert result.dataset_name == "dataset"
    assert result.source_filename == "folder/policy.pdf"
    assert result.source_platform == "kaggle"


def test_huggingface_repository_provenance_is_validated_and_preserved(
    tmp_path: Path,
) -> None:
    path = tmp_path / "faq.csv"
    path.write_text("question,answer\nHow?,This.\n", encoding="utf-8")
    repository_url = "https://huggingface.co/datasets/tootooba/SMU_FAQDataset"

    document = KaggleService(FakeIngestionService()).parse_file(
        path,
        "tootooba/SMU_FAQDataset",
        source_filename="smu_faq_dataset/faq_data_cleaned.csv",
        source_platform="huggingface",
        repository_url=repository_url,
        institution="Saint Mary's University, Canada",
    )

    assert document is not None
    assert document.dataset_owner == "tootooba"
    assert document.dataset_name == "SMU_FAQDataset"
    assert document.source_platform == "huggingface"
    assert document.repository_url == repository_url
    assert document.institution == "Saint Mary's University, Canada"


def test_huggingface_repository_url_must_match_repository_identity(
    tmp_path: Path,
) -> None:
    path = tmp_path / "faq.csv"
    path.write_text("question,answer\nHow?,This.\n", encoding="utf-8")

    with pytest.raises(KaggleIntegrationError, match="repository_url"):
        KaggleService(FakeIngestionService()).parse_file(
            path,
            "tootooba/SMU_FAQDataset",
            source_platform="huggingface",
            repository_url="https://huggingface.co/datasets/another-owner/other-dataset",
        )


def test_unsupported_file_is_reported_as_skipped(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(b"not parsed")

    assert KaggleService(FakeIngestionService()).parse_file(path, "owner/dataset") is None


def test_zip_path_traversal_is_rejected(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    destination = tmp_path / "extracted"
    destination.mkdir()
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.csv", "name\nAda\n")

    with pytest.raises(KaggleIntegrationError, match="unsafe path"):
        _extract_zip_safely(archive_path, destination)
    assert not (tmp_path / "escape.csv").exists()


def test_download_and_ingestion_routes_only_to_supplementary_collection(
    tmp_path: Path,
) -> None:
    api = FakeKaggleApi(
        {
            "records.csv": "name,score\nAda,10\n",
            "readme.md": "# sample",
        }
    )
    ingestion = FakeIngestionService()
    service = KaggleService(
        ingestion_service=ingestion,
        data_directory=tmp_path / "kaggle",
        kaggle_api_factory=lambda: api,
    )

    summary = service.download_and_ingest("owner/dataset")

    assert summary.status == "completed"
    assert summary.collection_name == "supplementary_testing"
    assert summary.dataset_owner == "owner"
    assert summary.dataset_name == "dataset"
    assert summary.stored_chunk_count == 1
    assert summary.skipped_files == ("readme.md",)
    assert len(ingestion.calls) == 1
    _, source_category, document = ingestion.calls[0]
    assert source_category == "supplementary_testing"
    assert document.source_filename == "records.csv"
    assert document.dataset_owner == "owner"
    assert document.dataset_name == "dataset"
    assert api.calls[0][0] == "owner/dataset"
    assert api.calls[0][2:] == (True, False)
    assert (tmp_path / "kaggle" / "owner" / "dataset" / ".kaggle-ingested.json").is_file()
    assert (tmp_path / "kaggle" / "owner" / "dataset" / "content" / "records.csv").is_file()
    assert "collection" not in inspect.signature(service.download_and_ingest).parameters


def test_successful_dataset_is_not_downloaded_or_ingested_twice(tmp_path: Path) -> None:
    api = FakeKaggleApi()
    ingestion = FakeIngestionService()
    service = KaggleService(
        ingestion_service=ingestion,
        data_directory=tmp_path / "kaggle",
        kaggle_api_factory=lambda: api,
    )

    service.download_and_ingest("owner/dataset")
    second_result = service.download_and_ingest("owner/dataset")

    assert second_result.status == "already_ingested"
    assert len(api.calls) == 1
    assert len(ingestion.calls) == 1


def test_download_failure_does_not_expose_provider_error_or_token(tmp_path: Path) -> None:
    class BrokenApi:
        def authenticate(self):
            raise RuntimeError("private token value: secret-token")

    service = KaggleService(
        ingestion_service=FakeIngestionService(),
        data_directory=tmp_path / "kaggle",
        kaggle_api_factory=BrokenApi,
    )

    with pytest.raises(KaggleIntegrationError, match="Kaggle download failed") as error:
        service.download_and_ingest("owner/dataset")

    assert "secret-token" not in str(error.value)


def test_ingestion_failure_is_not_reported_as_success(tmp_path: Path) -> None:
    class BrokenIngestionService(FakeIngestionService):
        def ingest_document(self, document_path, source_category, extracted_document):
            raise RuntimeError("embedding failed")

    service = KaggleService(
        ingestion_service=BrokenIngestionService(),
        data_directory=tmp_path / "kaggle",
        kaggle_api_factory=lambda: FakeKaggleApi(),
    )

    with pytest.raises(KaggleIntegrationError, match="Ingestion failed"):
        service.download_and_ingest("owner/dataset")
    assert not (tmp_path / "kaggle" / "owner" / "dataset").exists()


def test_official_srm_ingestion_interface_remains_unchanged() -> None:
    class FakeEmbedding:
        def embed_chunks(self, chunks):
            return [
                EmbeddedChunk(
                    chunk_id="official::pdf::chunk-1",
                    filename=chunks[0].filename,
                    file_type=chunks[0].file_type,
                    chunk_index=chunks[0].chunk_index,
                    text=chunks[0].text,
                    source_locations=chunks[0].source_locations,
                    embedding=(1.0, 0.0),
                )
            ]

    class FakeStore:
        def __init__(self):
            self.calls = []

        def add_chunks(self, chunks, source_category):
            self.calls.append((chunks, source_category))
            return len(chunks)

    document = DocumentExtractionResult(
        filename="handbook.pdf",
        file_type="pdf",
        segments=[ExtractedSegment(text="Official policy.", page_number=1)],
        full_text="Official policy.",
        character_count=16,
    )
    chunk = TextChunk(
        filename="handbook.pdf",
        file_type="pdf",
        chunk_index=1,
        text="Official policy.",
        word_count=2,
        source_locations=(SourceLocation(page_number=1),),
    )
    store = FakeStore()
    service = IngestionService(
        vector_store=store,
        embedding_service=FakeEmbedding(),
        extractor=lambda _: document,
        chunker=lambda *args, **kwargs: [chunk],
    )

    result = service.ingest_document("handbook.pdf", source_category="official_srm_ap")

    assert result.status == "completed"
    assert result.collection_name == "official_srm_ap"
    assert store.calls[0][1] == "official_srm_ap"


def test_kaggle_provenance_round_trips_through_vector_storage_and_retrieval(
    tmp_path: Path,
) -> None:
    class FakeEmbedding:
        def embed_chunks(self, chunks):
            return [
                EmbeddedChunk(
                    chunk_id="kaggle::owner/dataset::courses.csv::csv::chunk-1",
                    filename="courses.csv",
                    file_type="csv",
                    chunk_index=1,
                    text="course: CSE | fee: 1200",
                    source_locations=(
                        SourceLocation(
                            row_number=2,
                            record_number=1,
                            json_path="$.courses[0]",
                        ),
                    ),
                    embedding=(1.0, 0.0),
                    dataset_owner="owner",
                    dataset_name="dataset",
                    source_filename="tables/courses.csv",
                )
            ]

    embedding = FakeEmbedding()
    store = VectorStore(tmp_path / "vectors", embedding)
    embedded = embedding.embed_chunks(
        [
            TextChunk(
                filename="courses.csv",
                file_type="csv",
                chunk_index=1,
                text="course: CSE | fee: 1200",
                word_count=5,
                source_locations=(
                    SourceLocation(
                        row_number=2,
                        record_number=1,
                        json_path="$.courses[0]",
                    ),
                ),
                dataset_owner="owner",
                dataset_name="dataset",
                source_filename="tables/courses.csv",
            )
        ]
    )
    store.add_chunks(embedded, "supplementary_testing")

    retrieved = RetrievalService(store).retrieve(
        "course fee",
        "supplementary_testing",
    )[0]

    assert retrieved.file_type == "csv"
    assert retrieved.dataset_owner == "owner"
    assert retrieved.dataset_name == "dataset"
    assert retrieved.source_filename == "tables/courses.csv"
    assert retrieved.source_locations == (
        SourceLocation(row_number=2, record_number=1, json_path="$.courses[0]"),
    )
    citations = AnswerService._build_citations([retrieved])
    answer = AnswerService._append_citations(
        "Supplementary test answer.",
        citations,
        "supplementary_testing",
    )
    assert "Kaggle dataset owner/dataset" in answer
    assert "file tables/courses.csv" in answer
    assert "format csv" in answer
    assert "row 2" in answer
    assert "record 1" in answer
    assert "JSON path $.courses[0]" in answer


def test_huggingface_provenance_round_trips_and_isolated_supplementary(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from backend.app.services import embedding_service as embedding_module

    class FakeModel:
        def encode(self, texts, **kwargs):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformer",
        lambda model_name: FakeModel(),
    )
    path = tmp_path / "faq.csv"
    path.write_text(
        "question,answer\nWhat is the library?,The library is open weekdays.\n",
        encoding="utf-8",
    )
    repository_url = "https://huggingface.co/datasets/tootooba/SMU_FAQDataset"
    document = KaggleService(FakeIngestionService()).parse_file(
        path,
        "tootooba/SMU_FAQDataset",
        source_filename="smu_faq_dataset/faq_data_cleaned.csv",
        source_platform="huggingface",
        repository_url=repository_url,
        institution="Saint Mary's University, Canada",
    )
    assert document is not None

    embedding_service = EmbeddingService()
    store = VectorStore(tmp_path / "vectors", embedding_service)
    chunks = chunk_document(document)
    embedded_chunks = embedding_service.embed_chunks(chunks)
    store.add_chunks(embedded_chunks, "supplementary_testing")

    assert store._collections["official_srm_ap"].count() == 0
    with pytest.raises(VectorStoreError, match="supplementary_testing"):
        store.add_chunks(embedded_chunks, "official_srm_ap")
    assert store._collections["official_srm_ap"].count() == 0

    retrieved = RetrievalService(store).retrieve(
        "library hours",
        "supplementary_testing",
    )[0]
    assert retrieved.dataset_owner == "tootooba"
    assert retrieved.dataset_name == "SMU_FAQDataset"
    assert retrieved.source_platform == "huggingface"
    assert retrieved.repository_url == repository_url
    assert retrieved.institution == "Saint Mary's University, Canada"
    assert "question: What is the library?" in retrieved.text
    assert "answer: The library is open weekdays." in retrieved.text

    citations = AnswerService._build_citations([retrieved])
    answer = AnswerService._append_citations(
        "Supplementary test answer.",
        citations,
        "supplementary_testing",
    )
    assert "Hugging Face dataset tootooba/SMU_FAQDataset" in answer
    assert repository_url in answer
    assert "Saint Mary's University, Canada" in answer
    assert "Kaggle dataset" not in answer


def test_vector_store_rejects_kaggle_provenance_in_official_collection(
    tmp_path: Path,
) -> None:
    class FakeEmbedding:
        def embed_chunks(self, chunks):
            return []

    store = VectorStore(tmp_path / "vectors", FakeEmbedding())
    chunk = EmbeddedChunk(
        chunk_id="kaggle::owner/dataset::courses.csv::csv::chunk-1",
        filename="courses.csv",
        file_type="csv",
        chunk_index=1,
        text="course: CSE",
        source_locations=(SourceLocation(row_number=2),),
        embedding=(1.0, 0.0),
        dataset_owner="owner",
        dataset_name="dataset",
        source_filename="courses.csv",
    )

    with pytest.raises(VectorStoreError, match="only be stored"):
        store.add_chunks([chunk], "official_srm_ap")
