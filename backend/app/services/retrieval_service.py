"""Retrieve relevant, provenance-preserving chunks from one source collection."""

import re
from dataclasses import dataclass
from typing import Literal

from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.text_processing import SourceLocation
from backend.app.services.vector_store import (
    COLLECTION_NAMES,
    SourceCategory,
    VectorSearchResult,
    VectorStore,
    VectorStoreError,
)


class RetrievalError(Exception):
    """Raised when a question cannot be answered from the selected collection."""


class EmptyCollectionError(RetrievalError):
    """Raised when the selected VIT AP collection has no indexed documents."""


_QUERY_STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "at",
    "be",
    "for",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}
_TOKEN_ALIASES = {
    "annual": "yearly",
    "fees": "fee",
    "program": "programme",
    "programs": "programme",
    "programmes": "programme",
}


@dataclass(frozen=True)
class RetrievedChunk:
    """A relevant stored chunk with its original source and similarity score."""

    chunk_id: str
    text: str
    filename: str
    file_type: Literal["pdf", "docx", "txt", "csv", "json", "jsonl"]
    chunk_index: int
    source_locations: tuple[SourceLocation, ...]
    similarity: float
    distance: float
    source_category: SourceCategory
    dataset_owner: str | None = None
    dataset_name: str | None = None
    source_filename: str | None = None
    source_platform: str | None = None
    repository_url: str | None = None
    institution: str | None = None


class RetrievalService:
    """Search exactly one explicitly selected ChromaDB collection per request."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        collection_name: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Embed and search a question through the vector store's existing service."""
        self._validate_request(question, collection_name, top_k)
        if collection_name == "official_vit_ap":
            try:
                collection_count = self.vector_store.count(collection_name)
            except VectorStoreError as error:
                raise RetrievalError(
                    "Unable to inspect the official VIT AP collection."
                ) from error
            if collection_count == 0:
                raise EmptyCollectionError(
                    "The official VIT AP collection is empty."
                )
        return self._search(question.strip(), collection_name, top_k)

    def retrieve_policy(
        self,
        question: str,
        top_k: int = 8,
    ) -> list[RetrievedChunk]:
        """Retrieve institutional-policy evidence only from official SRM AP data."""
        self._validate_request(question, "official_srm_ap", top_k)
        normalized_question = question.strip()
        return self._search(
            normalized_question,
            "official_srm_ap",
            top_k,
            query_variants=self._policy_query_variants(normalized_question),
        )

    def _search(
        self,
        question: str,
        collection_name: SourceCategory,
        top_k: int,
        query_variants: tuple[str, ...] = (),
    ) -> list[RetrievedChunk]:
        queries = (question, *query_variants)
        matches_by_query: list[tuple[VectorSearchResult, int]] = []
        try:
            for query_index, search_query in enumerate(queries):
                matches = self.vector_store.search(
                    search_query,
                    collection_name=collection_name,
                    n_results=top_k,
                )
                for match in matches:
                    matches_by_query.append((match, query_index))
        except VectorStoreError as error:
            if isinstance(error.__cause__, EmbeddingError):
                raise RetrievalError("Failed to generate the question embedding.") from error
            raise RetrievalError(
                f"Vector search failed for the '{collection_name}' collection."
            ) from error
        except Exception as error:
            raise RetrievalError("Vector search failed.") from error

        candidates: dict[str, tuple[RetrievedChunk, int]] = {}
        for match, query_index in matches_by_query:
            chunk = self._to_retrieved_chunk(match, collection_name)
            existing = candidates.get(chunk.chunk_id)
            if existing is None or (query_index == 0 and existing[1] != 0):
                candidates[chunk.chunk_id] = (chunk, query_index)

        if not candidates:
            raise RetrievalError(
                f"No matching chunks found in the '{collection_name}' collection."
            )

        return self._rank_candidates(
            question,
            list(candidates.values()),
            top_k=top_k,
            relevance_terms=set().union(
                *(self._query_terms(query) for query in queries)
            ),
        )

    @classmethod
    def _rank_candidates(
        cls,
        question: str,
        candidates: list[tuple[RetrievedChunk, int]],
        *,
        top_k: int,
        relevance_terms: set[str],
    ) -> list[RetrievedChunk]:
        """Prefer lexical matches; retain semantic order for equally relevant chunks."""
        scored = [
            (
                chunk,
                query_index,
                len(relevance_terms.intersection(cls._query_terms(chunk.text))),
            )
            for chunk, query_index in candidates
        ]
        if any(term_count for _, _, term_count in scored):
            scored = [
                candidate for candidate in scored if candidate[2] > 0
            ]

        fee_question_without_scholarship = bool(
            re.search(r"\b(?:tuition|fees?)\b", question, re.IGNORECASE)
            and not re.search(
                r"\b(?:scholarships?|concession|category)\b",
                question,
                re.IGNORECASE,
            )
        )

        def rank_key(
            candidate: tuple[RetrievedChunk, int, int],
        ) -> tuple[int, int, int, float]:
            chunk, query_index, term_count = candidate
            is_scholarship_schedule = int(
                fee_question_without_scholarship
                and bool(
                    re.search(
                        r"\b(?:scholarship_category|scholarship|concession|"
                        r"category\s+[a-e])\b",
                        chunk.text,
                        re.IGNORECASE,
                    )
                )
            )
            return (
                is_scholarship_schedule,
                -term_count,
                query_index,
                -chunk.similarity,
            )

        scored.sort(key=rank_key)
        return [chunk for chunk, _, _ in scored[:top_k]]

    @staticmethod
    def _query_terms(text: str) -> set[str]:
        """Normalize comparable terms without discarding programme identifiers."""
        terms = set()
        for token in re.findall(r"[a-z0-9]+", text.casefold()):
            if token in _QUERY_STOP_WORDS:
                continue
            token = _TOKEN_ALIASES.get(token, token)
            terms.add(token)
        return terms

    @staticmethod
    def _policy_query_variants(question: str) -> tuple[str, ...]:
        """Expand only clear eligibility or scholarship questions for recall."""
        if re.search(
            r"\b(?:eligibility|eligible|qualifications?|admission criteria)\b",
            question,
            re.IGNORECASE,
        ):
            return (
                "B.Tech programme admission eligibility qualifying examination "
                "minimum marks",
                "B.Tech programme eligibility required subjects accepted "
                "subject combinations",
                "B.Tech programme eligibility international qualifications "
                "GCE A-Level IB equivalents",
            )

        if re.search(r"\bscholarships?\b", question, re.IGNORECASE):
            category_list = re.search(
                r"\bcategor(?:y|ies)\s+(.+?)(?:\bscholarships?\b|"
                r"\bconcession\b|[?.]|$)",
                question,
                re.IGNORECASE,
            )
            categories = (
                re.findall(
                    r"(?<![a-z])[a-e](?![a-z])",
                    category_list.group(1),
                    re.IGNORECASE,
                )
                if category_list is not None
                else []
            )
            if categories:
                return tuple(
                    f"scholarship Category {category.upper()} concession "
                    "percentage yearly tuition fee programme"
                    for category in dict.fromkeys(categories)
                )
            return (
                "programme scholarship category concession percentage "
                "yearly tuition fee",
            )

        return ()

    @staticmethod
    def _validate_request(
        question: str,
        collection_name: str,
        top_k: int,
    ) -> None:
        if not isinstance(question, str) or not question.strip():
            raise RetrievalError("question must be a non-empty string.")
        if collection_name not in COLLECTION_NAMES:
            raise RetrievalError(
                "collection_name must be 'official_srm_ap', 'official_vit_ap', "
                "or 'supplementary_testing'."
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise RetrievalError("top_k must be a positive integer.")

    @staticmethod
    def _to_retrieved_chunk(
        match: VectorSearchResult,
        selected_collection: SourceCategory,
    ) -> RetrievedChunk:
        metadata = match.metadata
        if metadata.get("source_category") != selected_collection:
            raise RetrievalError(
                "Search result source category does not match the selected collection."
            )

        try:
            filename = metadata["filename"]
            file_type = metadata["file_type"]
            chunk_index = metadata["chunk_index"]
            stored_locations = metadata["source_locations"]
            if not isinstance(filename, str):
                raise TypeError("filename must be a string")
            if file_type not in {"pdf", "docx", "txt", "csv", "json", "jsonl"}:
                raise TypeError("file_type is unsupported")
            if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
                raise TypeError("chunk_index must be an integer")
            if not isinstance(stored_locations, list):
                raise TypeError("source_locations must be a list")

            source_locations = []
            for location in stored_locations:
                if not isinstance(location, dict):
                    raise TypeError("source location must be a dictionary")
                page_number = location.get("page_number")
                paragraph_number = location.get("paragraph_number")
                line_number = location.get("line_number")
                row_number = location.get("row_number")
                record_number = location.get("record_number")
                json_path = location.get("json_path")
                section = location.get("section")
                if page_number is not None and (
                    isinstance(page_number, bool) or not isinstance(page_number, int)
                ):
                    raise TypeError("page_number must be an integer or None")
                if paragraph_number is not None and (
                    isinstance(paragraph_number, bool)
                    or not isinstance(paragraph_number, int)
                ):
                    raise TypeError("paragraph_number must be an integer or None")
                for field_name, value in (
                    ("line_number", line_number),
                    ("row_number", row_number),
                    ("record_number", record_number),
                ):
                    if value is not None and (
                        isinstance(value, bool) or not isinstance(value, int)
                    ):
                        raise TypeError(f"{field_name} must be an integer or None")
                if json_path is not None and not isinstance(json_path, str):
                    raise TypeError("json_path must be a string or None")
                if section is not None and not isinstance(section, str):
                    raise TypeError("section must be a string or None")
                source_locations.append(
                    SourceLocation(
                        page_number=page_number,
                        paragraph_number=paragraph_number,
                        line_number=line_number,
                        row_number=row_number,
                        record_number=record_number,
                        json_path=json_path,
                        section=section,
                    )
                )
            dataset_owner = metadata.get("dataset_owner")
            dataset_name = metadata.get("dataset_name")
            source_filename = metadata.get("source_filename")
            source_platform = metadata.get("source_platform")
            repository_url = metadata.get("repository_url")
            institution = metadata.get("institution")
            for name, value in (
                ("dataset_owner", dataset_owner),
                ("dataset_name", dataset_name),
                ("source_filename", source_filename),
                ("source_platform", source_platform),
                ("repository_url", repository_url),
                ("institution", institution),
            ):
                if value is not None and not isinstance(value, str):
                    raise TypeError(f"{name} must be a string or None")
            if source_platform is not None and source_platform not in {
                "kaggle",
                "huggingface",
            }:
                raise TypeError("source_platform is unsupported")
        except (KeyError, TypeError) as error:
            raise RetrievalError("Search result metadata is invalid or incomplete.") from error

        return RetrievedChunk(
            chunk_id=match.chunk_id,
            text=match.text,
            filename=filename,
            file_type=file_type,
            chunk_index=chunk_index,
            source_locations=tuple(source_locations),
            similarity=match.similarity,
            distance=match.distance,
            source_category=selected_collection,
            dataset_owner=dataset_owner,
            dataset_name=dataset_name,
            source_filename=source_filename,
            source_platform=source_platform,
            repository_url=repository_url,
            institution=institution,
        )
