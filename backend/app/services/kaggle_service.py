"""Download Kaggle datasets and ingest them as supplementary knowledge only."""

import argparse
import csv
import json
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Callable, Literal
from urllib.parse import urlsplit

from backend.app.services.document_extraction import (
    DocumentExtractionError,
    DocumentExtractionResult,
    DocumentFileType,
    ExtractedSegment,
    extract_document,
)
from backend.app.services.ingestion_service import IngestionService, IngestionSummary

_COMPONENT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
_JSON_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".json", ".jsonl"}
_MAX_ARCHIVE_FILES = 5000
_MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
_INGESTED_MARKER = ".kaggle-ingested.json"


class KaggleIntegrationError(Exception):
    """Raised when a Kaggle dataset cannot be safely downloaded or ingested."""


@dataclass(frozen=True)
class KaggleIngestionSummary:
    """A safe, path-free summary of one supplementary dataset ingestion."""

    dataset_identifier: str
    dataset_owner: str
    dataset_name: str
    processed_files: tuple[IngestionSummary, ...]
    skipped_files: tuple[str, ...]
    status: Literal["completed", "already_ingested"]
    collection_name: Literal["supplementary_testing"] = "supplementary_testing"

    @property
    def stored_chunk_count(self) -> int:
        return sum(item.stored_chunk_count for item in self.processed_files)


class KaggleService:
    """Download, parse, and ingest Kaggle data into supplementary_testing only."""

    def __init__(
        self,
        ingestion_service: IngestionService | None = None,
        data_directory: str | Path = "data/kaggle",
        kaggle_api_factory: Callable[[], object] | None = None,
    ) -> None:
        self._ingestion_service = ingestion_service
        self.data_directory = Path(data_directory)
        self.kaggle_api_factory = kaggle_api_factory

    def download_and_ingest(self, dataset_identifier: str) -> KaggleIngestionSummary:
        """Download a public Kaggle dataset and ingest supported files."""
        owner, dataset_name = _parse_dataset_identifier(dataset_identifier)
        dataset_identifier = f"{owner}/{dataset_name}"
        try:
            data_root = self.data_directory.resolve()
            owner_directory = data_root / owner
            owner_directory.mkdir(parents=True, exist_ok=True)
            if owner_directory.is_symlink():
                raise KaggleIntegrationError(
                    "The Kaggle owner directory must not be a symbolic link."
                )
            owner_directory.resolve().relative_to(data_root)
        except KaggleIntegrationError:
            raise
        except ValueError as error:
            raise KaggleIntegrationError(
                "The Kaggle owner directory resolves outside configured data storage."
            ) from error
        except OSError as error:
            raise KaggleIntegrationError("Unable to prepare Kaggle data storage.") from error

        dataset_directory = owner_directory / dataset_name
        if dataset_directory.is_symlink():
            raise KaggleIntegrationError("The dataset destination must not be a symbolic link.")
        if dataset_directory.exists():
            if (dataset_directory / _INGESTED_MARKER).is_file():
                return KaggleIngestionSummary(
                    dataset_identifier=dataset_identifier,
                    dataset_owner=owner,
                    dataset_name=dataset_name,
                    processed_files=(),
                    skipped_files=(),
                    status="already_ingested",
                )
            raise KaggleIntegrationError(
                "The dataset directory already exists without a successful ingestion marker."
            )

        staging_path: Path | None = None
        try:
            staging_path = Path(
                tempfile.mkdtemp(prefix=".kaggle-download-", dir=owner_directory)
            )
            archive_path = self._download_archive(dataset_identifier, staging_path)
            content_directory = staging_path / "content"
            content_directory.mkdir()
            _extract_zip_safely(archive_path, content_directory)
            processed_files, skipped_files = self._ingest_files(
                content_directory,
                dataset_identifier,
                owner,
                dataset_name,
            )
            if not processed_files:
                raise KaggleIntegrationError(
                    "The dataset contains no supported files with extractable text."
                )
            marker = {
                "dataset_identifier": dataset_identifier,
                "collection_name": "supplementary_testing",
                "processed_files": len(processed_files),
                "skipped_files": len(skipped_files),
            }
            (staging_path / _INGESTED_MARKER).write_text(
                json.dumps(marker, indent=2),
                encoding="utf-8",
            )
            staging_path.rename(dataset_directory)
            staging_path = None
            return KaggleIngestionSummary(
                dataset_identifier=dataset_identifier,
                dataset_owner=owner,
                dataset_name=dataset_name,
                processed_files=tuple(processed_files),
                skipped_files=tuple(skipped_files),
                status="completed",
            )
        except KaggleIntegrationError:
            raise
        except Exception as error:
            raise KaggleIntegrationError(
                "Kaggle dataset download or ingestion failed. Check the dataset identifier, "
                "Kaggle configuration, and supported file contents."
            ) from error
        finally:
            if staging_path is not None:
                try:
                    shutil.rmtree(staging_path)
                except OSError as error:
                    if sys.exc_info()[0] is None:
                        raise KaggleIntegrationError(
                            "Unable to clean temporary Kaggle staging files."
                        ) from error

    def parse_file(
        self,
        path: str | Path,
        dataset_identifier: str,
        source_filename: str | None = None,
        *,
        source_platform: Literal["kaggle", "huggingface"] = "kaggle",
        repository_url: str | None = None,
        institution: str | None = None,
    ) -> DocumentExtractionResult | None:
        """Parse one supported file with dataset and source-location provenance."""
        owner, dataset_name = _parse_dataset_identifier(dataset_identifier)
        _validate_repository_provenance(
            source_platform,
            repository_url,
            institution,
            owner,
            dataset_name,
        )
        file_path = Path(path)
        extension = file_path.suffix.lower()
        if extension not in _SUPPORTED_EXTENSIONS:
            return None

        relative_filename = source_filename or file_path.name
        if extension == ".pdf":
            try:
                document = extract_document(file_path)
            except DocumentExtractionError as error:
                raise KaggleIntegrationError(
                    f"Unable to extract PDF source '{relative_filename}'."
                ) from error
        elif extension == ".txt":
            document = _parse_text(file_path)
        elif extension == ".csv":
            document = _parse_csv(file_path)
        elif extension == ".json":
            document = _parse_json(file_path)
        else:
            document = _parse_jsonl(file_path)

        return replace(
            document,
            dataset_owner=owner,
            dataset_name=dataset_name,
            source_filename=relative_filename,
            source_platform=source_platform,
            repository_url=repository_url,
            institution=institution,
        )

    def _download_archive(self, dataset_identifier: str, download_directory: Path) -> Path:
        try:
            if self.kaggle_api_factory is None:
                from kaggle.api.kaggle_api_extended import KaggleApi

                api = KaggleApi()
            else:
                api = self.kaggle_api_factory()
        except ImportError as error:
            raise KaggleIntegrationError(
                "The optional Kaggle package is not installed. Install requirements-kaggle.txt "
                "in the project environment before using this command."
            ) from error
        except Exception as error:
            raise KaggleIntegrationError("Unable to initialize the Kaggle API client.") from error

        try:
            api.authenticate()
            api.dataset_download_files(
                dataset_identifier,
                path=str(download_directory),
                quiet=True,
                unzip=False,
            )
        except Exception as error:
            raise KaggleIntegrationError(
                "Kaggle download failed. Verify local Kaggle authentication and dataset access."
            ) from error

        archives = sorted(
            path for path in download_directory.glob("*.zip") if path.is_file()
        )
        if len(archives) != 1:
            raise KaggleIntegrationError(
                "Kaggle did not produce exactly one dataset archive."
            )
        return archives[0]

    def _ingest_files(
        self,
        content_directory: Path,
        dataset_identifier: str,
        owner: str,
        dataset_name: str,
    ) -> tuple[list[IngestionSummary], list[str]]:
        processed_files: list[IngestionSummary] = []
        skipped_files: list[str] = []
        for path in sorted(content_directory.rglob("*")):
            if not path.is_file():
                continue
            relative_filename = path.relative_to(content_directory).as_posix()
            if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
                skipped_files.append(relative_filename)
                continue

            try:
                extracted_document = self.parse_file(
                    path,
                    dataset_identifier,
                    source_filename=relative_filename,
                    source_platform="kaggle",
                )
                if extracted_document is None:
                    skipped_files.append(relative_filename)
                    continue
                result = self._get_ingestion_service().ingest_document(
                    path,
                    source_category="supplementary_testing",
                    extracted_document=extracted_document,
                )
            except Exception as error:
                raise KaggleIntegrationError(
                    f"Ingestion failed for dataset file '{relative_filename}'. "
                    "Already processed chunks use stable dataset-scoped IDs and can be safely "
                    "upserted on retry."
                ) from error

            if (
                result.source_category != "supplementary_testing"
                or result.collection_name != "supplementary_testing"
            ):
                raise KaggleIntegrationError(
                    "Kaggle ingestion did not remain in the supplementary_testing collection."
                )
            processed_files.append(result)
        return processed_files, skipped_files

    def _get_ingestion_service(self) -> IngestionService:
        if self._ingestion_service is None:
            self._ingestion_service = IngestionService()
        return self._ingestion_service


def _parse_dataset_identifier(dataset_identifier: str) -> tuple[str, str]:
    if not isinstance(dataset_identifier, str):
        raise KaggleIntegrationError("Dataset identifier must use owner/dataset format.")
    parts = dataset_identifier.split("/")
    if len(parts) != 2 or any(not _valid_path_component(part) for part in parts):
        raise KaggleIntegrationError(
            "Dataset identifier must use a safe owner/dataset format."
        )
    return parts[0], parts[1]


def _validate_repository_provenance(
    source_platform: str,
    repository_url: str | None,
    institution: str | None,
    repository_owner: str,
    repository_name: str,
) -> None:
    if source_platform not in {"kaggle", "huggingface"}:
        raise KaggleIntegrationError(
            "source_platform must be 'kaggle' or 'huggingface'."
        )
    if repository_url is not None:
        if not isinstance(repository_url, str) or not repository_url.strip():
            raise KaggleIntegrationError("repository_url must be a non-empty URL.")
        parsed_url = urlsplit(repository_url)
        expected_host = (
            "huggingface.co" if source_platform == "huggingface" else "kaggle.com"
        )
        expected_path = f"/datasets/{repository_owner}/{repository_name}"
        if (
            parsed_url.scheme != "https"
            or parsed_url.hostname != expected_host
            or parsed_url.path.rstrip("/") != expected_path
            or parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise KaggleIntegrationError(
                f"repository_url must be an HTTPS URL on {expected_host}."
            )
    if institution is not None and (
        not isinstance(institution, str) or not institution.strip()
    ):
        raise KaggleIntegrationError("institution must be a non-empty string.")


def _valid_path_component(value: str) -> bool:
    if (
        not value
        or value in {".", ".."}
        or not _COMPONENT_PATTERN.fullmatch(value)
        or value.endswith(".")
    ):
        return False
    reserved_names = {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{number}" for number in range(1, 10)),
        *(f"lpt{number}" for number in range(1, 10)),
    }
    return value.split(".", maxsplit=1)[0].casefold() not in reserved_names


def _extract_zip_safely(archive_path: Path, destination: Path) -> None:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            if len(entries) > _MAX_ARCHIVE_FILES:
                raise KaggleIntegrationError("Dataset archive contains too many files.")
            if sum(entry.file_size for entry in entries) > _MAX_UNCOMPRESSED_BYTES:
                raise KaggleIntegrationError(
                    "Dataset archive exceeds the safe expanded-size limit."
                )

            seen_paths: set[str] = set()
            destination_root = destination.resolve()
            for entry in entries:
                relative_path = _safe_archive_path(entry.filename)
                normalized = relative_path.as_posix().casefold()
                if normalized in seen_paths:
                    raise KaggleIntegrationError(
                        "Dataset archive contains duplicate file paths."
                    )
                seen_paths.add(normalized)
                mode = entry.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise KaggleIntegrationError(
                        "Dataset archive contains a symbolic link."
                    )

                output_path = destination / Path(*relative_path.parts)
                try:
                    output_path.resolve().relative_to(destination_root)
                except ValueError as error:
                    raise KaggleIntegrationError(
                        "Dataset archive contains an unsafe path."
                    ) from error
                if entry.is_dir():
                    output_path.mkdir(parents=True, exist_ok=True)
                    continue
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, output_path.open("xb") as target:
                    shutil.copyfileobj(source, target)
    except KaggleIntegrationError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise KaggleIntegrationError("Unable to safely extract the Kaggle dataset archive.") from error


def _safe_archive_path(filename: str) -> PurePosixPath:
    if (
        not filename
        or "\\" in filename
        or filename.startswith("/")
        or ":" in filename
    ):
        raise KaggleIntegrationError("Dataset archive contains an unsafe path.")
    normalized_name = filename.rstrip("/")
    path = PurePosixPath(normalized_name)
    parts = normalized_name.split("/")
    reserved_names = {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{number}" for number in range(1, 10)),
        *(f"lpt{number}" for number in range(1, 10)),
    }
    if path.is_absolute() or any(
        part in {"", ".", ".."}
        or part.endswith((" ", "."))
        or any(character in '<>"|?*' or ord(character) < 32 for character in part)
        or part.split(".", maxsplit=1)[0].casefold() in reserved_names
        for part in parts
    ):
        raise KaggleIntegrationError("Dataset archive contains an unsafe path.")
    return path


def _read_text_file(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise KaggleIntegrationError(f"Unable to read dataset file '{path.name}'.") from error
    if not text.strip():
        raise DocumentExtractionError(f"Dataset file is empty: {path.name}")
    return text


def _build_document(
    path: Path,
    file_type: DocumentFileType,
    segments: list[ExtractedSegment],
) -> DocumentExtractionResult:
    full_text = "\n".join(segment.text for segment in segments)
    if not full_text.strip():
        raise DocumentExtractionError(f"No extractable text found in dataset file: {path.name}")
    return DocumentExtractionResult(
        filename=path.name,
        file_type=file_type,
        segments=segments,
        full_text=full_text,
        character_count=len(full_text),
    )


def _parse_text(path: Path) -> DocumentExtractionResult:
    text = _read_text_file(path)
    segments = []
    current_section: str | None = None
    for line_number, line in enumerate(text.splitlines(), start=1):
        content = line.strip()
        if not content:
            continue
        if content.startswith("#"):
            current_section = content.lstrip("#").strip() or current_section
        elif content.endswith(":"):
            current_section = content[:-1].strip() or current_section
        segments.append(
            ExtractedSegment(
                text=content,
                line_number=line_number,
                section=current_section,
            )
        )
    return _build_document(path, "txt", segments)


def _parse_csv(path: Path) -> DocumentExtractionResult:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or not any(name for name in reader.fieldnames):
                raise DocumentExtractionError(f"CSV file has no header row: {path.name}")
            segments = []
            for row_number, row in enumerate(reader, start=2):
                fields = [
                    f"{key}: {value.strip()}"
                    for key, value in row.items()
                    if key is not None and value is not None and value.strip()
                ]
                extra_values = row.get(None)
                if extra_values:
                    fields.append("additional_fields: " + ", ".join(extra_values))
                if fields:
                    segments.append(
                        ExtractedSegment(
                            text=" | ".join(fields),
                            row_number=row_number,
                        )
                    )
    except DocumentExtractionError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise KaggleIntegrationError(f"Unable to read CSV dataset file '{path.name}'.") from error
    return _build_document(path, "csv", segments)


def _parse_json(path: Path) -> DocumentExtractionResult:
    text = _read_text_file(path)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise KaggleIntegrationError(f"Invalid JSON dataset file '{path.name}'.") from error
    segments = []
    if isinstance(value, list):
        for record_number, record in enumerate(value, start=1):
            _append_json_segments(record, f"$[{record_number - 1}]", record_number, segments)
    else:
        _append_json_segments(value, "$", 1, segments)
    return _build_document(path, "json", segments)


def _parse_jsonl(path: Path) -> DocumentExtractionResult:
    text = _read_text_file(path)
    segments = []
    record_number = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        record_number += 1
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise KaggleIntegrationError(
                f"Invalid JSONL record on line {line_number} in '{path.name}'."
            ) from error
        _append_json_segments(
            value,
            "$",
            record_number,
            segments,
            line_number=line_number,
        )
    return _build_document(path, "jsonl", segments)


def _append_json_segments(
    value: object,
    json_path: str,
    record_number: int,
    segments: list[ExtractedSegment],
    *,
    line_number: int | None = None,
) -> None:
    if isinstance(value, dict) and value:
        for key, child in value.items():
            if _JSON_KEY_PATTERN.fullmatch(str(key)):
                child_path = f"{json_path}.{key}"
            else:
                child_path = f"{json_path}[{json.dumps(str(key), ensure_ascii=False)}]"
            _append_json_segments(
                child,
                child_path,
                record_number,
                segments,
                line_number=line_number,
            )
        return
    if isinstance(value, list) and value:
        for index, child in enumerate(value):
            _append_json_segments(
                child,
                f"{json_path}[{index}]",
                record_number,
                segments,
                line_number=line_number,
            )
        return
    segments.append(
        ExtractedSegment(
            text=f"{json_path}: {json.dumps(value, ensure_ascii=False)}",
            line_number=line_number,
            record_number=record_number,
            json_path=json_path,
        )
    )


def main(argv: list[str] | None = None) -> int:
    """Download and ingest a Kaggle dataset from the command line."""
    parser = argparse.ArgumentParser(
        description="Download a Kaggle dataset into the supplementary RAG collection."
    )
    parser.add_argument("dataset_identifier", help="Kaggle dataset in owner/dataset format")
    arguments = parser.parse_args(argv)
    try:
        summary = KaggleService().download_and_ingest(arguments.dataset_identifier)
    except KaggleIntegrationError as error:
        print(f"Kaggle ingestion failed: {error}", file=sys.stderr)
        return 1

    print(
        f"Dataset {summary.dataset_identifier}: {summary.status}; "
        f"{len(summary.processed_files)} supported files ingested, "
        f"{len(summary.skipped_files)} unsupported files skipped, "
        f"{summary.stored_chunk_count} chunks stored in {summary.collection_name}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
