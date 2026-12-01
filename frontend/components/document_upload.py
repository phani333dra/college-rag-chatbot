"""Document upload UI and HTTP client for the FastAPI ingestion endpoint."""

from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import streamlit as st

from frontend.components.chat_interface import (
    FrontendAPIError,
    post_backend_request,
    source_category_from_label,
)

UPLOAD_PATH = "/documents/upload"
MAX_UPLOAD_SIZE = 10 * 1024 * 1024
UPLOAD_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
SOURCE_OPTIONS = (
    "Official SRM AP documents",
    "Supplementary testing documents",
    "Official VIT AP documents",
)


@dataclass(frozen=True)
class UploadOutcome:
    filename: str
    summary: dict[str, Any] | None = None
    error: str | None = None


def _default_source_index(source_category: str) -> int:
    return {
        "official_srm_ap": 0,
        "supplementary_testing": 1,
        "official_vit_ap": 2,
    }.get(source_category, 0)


def upload_document(
    filename: str,
    content: bytes,
    source_category: str,
    *,
    backend_url: str | None = None,
    post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Send a PDF or DOCX using the backend's multipart form fields."""
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    file_extension = f".{extension}"
    if file_extension not in UPLOAD_MIME_TYPES:
        raise ValueError("Choose a PDF or DOCX document.")
    if not content:
        raise ValueError("The selected document is empty.")
    if source_category not in {
        "official_srm_ap",
        "official_vit_ap",
        "supplementary_testing",
    }:
        raise ValueError("Choose a valid source category.")

    return post_backend_request(
        UPLOAD_PATH,
        files={
            "file": (
                filename,
                content,
                UPLOAD_MIME_TYPES[file_extension],
            )
        },
        data={"source_category": source_category},
        backend_url=backend_url,
        post=post,
    )


def upload_documents(
    files: Sequence[tuple[str, int, bytes]],
    source_category: str,
    *,
    backend_url: str | None = None,
    post: Callable[..., Any] | None = None,
) -> list[UploadOutcome]:
    """Upload each selected file independently and preserve every outcome."""
    outcomes = []
    for filename, size, content in files:
        try:
            if size > MAX_UPLOAD_SIZE:
                raise ValueError("The selected file exceeds the 10 MB limit.")
            summary = upload_document(
                filename,
                content,
                source_category,
                backend_url=backend_url,
                post=post,
            )
        except (FrontendAPIError, ValueError) as error:
            outcomes.append(UploadOutcome(filename=filename, error=str(error)))
        else:
            outcomes.append(UploadOutcome(filename=filename, summary=summary))
    return outcomes


def render_document_upload(default_source_category: str) -> None:
    """Render upload controls, progress state, result summary, and errors."""
    st.title("Upload documents")
    st.write(
        "Add PDF or DOCX documents to one explicitly selected collection. "
        "The selected source category is preserved during ingestion."
    )

    source_label = st.radio(
        "Document source",
        options=list(SOURCE_OPTIONS),
        index=_default_source_index(default_source_category),
        help="Classification is explicit; filenames do not determine source authority.",
    )
    source_category = source_category_from_label(source_label)
    if source_category == "supplementary_testing":
        st.warning(
            "Supplementary/testing documents are stored separately and must not be "
            "used as official SRM AP policy evidence."
        )
    elif source_category == "official_vit_ap":
        st.info(
            "Only verified official VIT AP materials should be assigned to this collection."
        )
    else:
        st.info("Only verified official SRM AP materials should be assigned to this collection.")

    uploaded_files = st.file_uploader(
        "Choose a PDF or DOCX",
        type=["pdf", "docx"],
        help="Maximum upload size: 10 MB.",
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.caption("Select one or more documents to see their filenames and sizes.")
        return

    for uploaded_file in uploaded_files:
        st.write(f"**File:** {uploaded_file.name}")
        st.write(f"**Size:** {uploaded_file.size / 1024:.1f} KB")

    if st.button("Upload and process selected files", type="primary"):
        files_to_upload = []
        outcomes_by_index = {}
        for index, uploaded_file in enumerate(uploaded_files):
            if uploaded_file.size > MAX_UPLOAD_SIZE:
                outcomes_by_index[index] = UploadOutcome(
                    filename=uploaded_file.name,
                    error="The selected file exceeds the 10 MB limit.",
                )
                continue
            try:
                content = uploaded_file.getvalue()
            except (OSError, ValueError) as error:
                outcomes_by_index[index] = UploadOutcome(
                    filename=uploaded_file.name,
                    error=f"Could not read file ({type(error).__name__}).",
                )
                continue
            files_to_upload.append(
                (index, uploaded_file.name, uploaded_file.size, content)
            )

        if files_to_upload:
            with st.spinner("Uploading and processing selected files..."):
                outcomes = upload_documents(
                    [(name, size, content) for _, name, size, content in files_to_upload],
                    source_category,
                )
            for (index, _, _, _), outcome in zip(
                files_to_upload,
                outcomes,
                strict=True,
            ):
                outcomes_by_index[index] = outcome

        for index, uploaded_file in enumerate(uploaded_files):
            outcome = outcomes_by_index[index]
            with st.container(border=True):
                if outcome.error is not None:
                    st.error(f"{outcome.filename}: {outcome.error}")
                    continue
                if outcome.summary is None:
                    st.error(
                        f"{outcome.filename}: the backend returned no ingestion summary."
                    )
                    continue
                summary = outcome.summary
                st.success(f"{outcome.filename}: document ingested successfully.")
                st.subheader("Ingestion summary")
                st.write(f"**Filename:** {summary.get('filename', outcome.filename)}")
                st.write(f"**File type:** {summary.get('file_type', 'unknown').upper()}")
                st.write(
                    f"**Source category:** "
                    f"{summary.get('source_category', source_category)}"
                )
                st.write(
                    f"**Collection:** {summary.get('collection_name', source_category)}"
                )
                st.write(
                    f"**Extracted segments:** "
                    f"{summary.get('extracted_segment_count', 0)}"
                )
                st.write(
                    f"**Generated chunks:** {summary.get('generated_chunk_count', 0)}"
                )
                st.write(
                    f"**Stored chunks:** {summary.get('stored_chunk_count', 0)}"
                )
                st.write(f"**Status:** {summary.get('status', 'unknown')}")
