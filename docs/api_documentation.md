# REST API Specification & Contract

> **Status and evidence:** This document is a proposed API contract, not an implemented API inventory. Only `/` and `/health` exist in the FastAPI scaffold (`backend/app/main.py`); the `/api/*` endpoints below are planned and have not been tested. All sample payloads and responses are illustrative placeholders, not evidence about SRM AP policy. Never use generic or fictional example values as official university facts.

## 1. Overview & General Standards

The **planned College AI Chatbot Backend API** exposes a RESTful interface over HTTP.
- **Base URL:** `http://localhost:8000/api`
- **Content Type:** `application/json` (except file uploads which use `multipart/form-data`)
- **Documentation UI:** Available at `/docs` (Swagger UI) and `/redoc` (ReDoc)
- **Approved providers:** ChromaDB with `all-MiniLM-L6-v2` embeddings, Groq API for generation, and SQLite for application metadata/chat history.
- **Source authority:** Official SRM AP documents are the only evidence for SRM AP policy. Kaggle datasets are supplementary/testing material, stored and indexed separately. Policy queries default to the official source only. A supplementary-only response must be explicitly labeled as non-official and must not state or imply university policy.
- **Security:** Groq and Kaggle credentials are server-side configuration only. Never return credentials in API responses or write them to logs.
- **Kaggle workflow:** No public Kaggle endpoint is specified in this contract. Kaggle dataset download is a controlled administrative/import workflow using the Kaggle API; credentials stay server-side and imported data is isolated from official SRM AP documents and collections.

### 1.1 Standard Error Response Envelope
All $4xx$ and $5xx$ error responses follow a standardized JSON format:

```json
{
  "success": false,
  "error": {
    "code": "DUPLICATE_DOCUMENT",
    "message": "A document with identical content already exists.",
    "details": {
      "existing_document_id": 4,
      "filename": "fee_structure_2026.pdf"
    }
  },
  "timestamp": "2026-11-12T22:45:00Z"
}
```

### 1.2 Standard Success Response Envelope
Single-resource and action endpoints return an envelope containing data and metadata:

```json
{
  "success": true,
  "data": { ... },
  "message": "Operation completed successfully."
}
```

---

## 2. API Endpoints Specification

### 2.1 Document Management

#### 2.1.1 Upload Official SRM AP Document
- **Endpoint:** `POST /api/documents/upload`
- **Description:** Planned endpoint for uploading an authorized, provenance-verified official SRM AP PDF or DOCX. Computes a SHA-256 checksum, extracts and chunks text with provenance, creates `all-MiniLM-L6-v2` embeddings, writes to the official ChromaDB collection, and records metadata/chunks in SQLite. This operation is not implemented.
- **Content-Type:** `multipart/form-data`
- **Request Parameters:**
  - `file`: `UploadFile` (Required, binary stream. Planned supported extensions: `.pdf` and `.docx`. Max size: $25\text{ MB}$; limit requires validation.)
  - `source_class`: fixed to `official_srm_ap` for this endpoint; do not allow clients to label arbitrary files as official without an authorization/provenance check.
- **Responses:**
  - **`201 Created`**: Document successfully parsed and indexed.
    ```json
    {
      "success": true,
      "data": {
        "id": 1,
        "filename": "example_official_document.pdf",
        "file_type": ".pdf",
        "file_path": "data/uploads/official_srm_ap/example_official_document.pdf",
        "processing_status": "COMPLETED",
        "total_pages": 14,
        "total_chunks": 48,
        "created_at": "2026-11-12T22:50:00Z"
      },
      "message": "Document successfully uploaded and indexed."
    }
    ```
    This response is illustrative only; example values do not identify an actual SRM AP document.
  - **`400 Bad Request`**: Unsupported file type, empty file, or corrupt file stream.
    ```json
    {
      "success": false,
      "error": {
        "code": "INVALID_FILE_TYPE",
        "message": "Unsupported file extension. Only .pdf and .docx are accepted."
      }
    }
    ```
  - **`409 Conflict`**: File with identical content (SHA-256 match) already exists.
    ```json
    {
      "success": false,
      "error": {
        "code": "DOCUMENT_ALREADY_EXISTS",
        "message": "Document already uploaded.",
        "details": { "existing_id": 1, "filename": "example_document.pdf" }
      }
    }
    ```

---

#### 2.1.2 List Documents
- **Endpoint:** `GET /api/documents`
- **Description:** Retrieves a list of all uploaded documents along with processing statuses, page counts, chunk counts, and timestamps.
- **Query Parameters:**
  - `status` (optional, string): Filter by status (`PENDING`, `PROCESSING`, `COMPLETED`, `FAILED`).
  - `limit` (optional, integer, default: `50`): Maximum records to return.
  - `offset` (optional, integer, default: `0`): Pagination offset.
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "data": {
        "total": 3,
        "items": [
          {
            "id": 1,
            "filename": "example_document.pdf",
            "file_type": ".pdf",
            "processing_status": "COMPLETED",
            "total_pages": 14,
            "total_chunks": 48,
            "created_at": "2026-11-12T22:50:00Z",
            "updated_at": "2026-11-12T22:50:05Z"
          },
          {
            "id": 2,
            "filename": "Hostel_Rules_2026.docx",
            "file_type": ".docx",
            "processing_status": "COMPLETED",
            "total_pages": 5,
            "total_chunks": 18,
            "created_at": "2026-11-12T22:51:00Z",
            "updated_at": "2026-11-12T22:51:02Z"
          }
        ]
      }
    }
    ```

---

#### 2.1.3 Get Document Details
- **Endpoint:** `GET /api/documents/{document_id}`
- **Description:** Planned retrieval of document metadata, source class, and provenance summaries; return a PDF page number or a DOCX section/paragraph locator as available.
- **Path Parameters:**
  - `document_id`: `integer` (Required, ID of the document)
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "data": {
        "id": 1,
        "filename": "example_document.pdf",
        "file_type": ".pdf",
        "file_path": "data/uploads/official_srm_ap/example_document.pdf",
        "file_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "processing_status": "COMPLETED",
        "total_pages": 14,
        "total_chunks": 48,
        "error_message": null,
        "created_at": "2026-11-12T22:50:00Z",
        "updated_at": "2026-11-12T22:50:05Z"
      }
    }
    ```
  - **`404 Not Found`**: Document ID does not exist.

---

#### 2.1.4 Delete Document
- **Endpoint:** `DELETE /api/documents/{document_id}`
- **Description:** Planned deletion. Marks the document unavailable, deletes its records from the matching ChromaDB source collection and SQLite (including chunks), then removes its file from the corresponding source directory. SQLite and ChromaDB do not share an atomic transaction; retry/reconciliation behavior must be implemented and tested.
- **Path Parameters:**
  - `document_id`: `integer` (Required)
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "message": "Document 1 and its 48 vector chunks successfully deleted.",
      "data": {
        "document_id": 1,
        "deleted_chunks_count": 48
      }
    }
    ```
  - **`404 Not Found`**: Document not found.

---

#### 2.1.5 Reprocess Document
- **Endpoint:** `POST /api/documents/{document_id}/reprocess`
- **Description:** Planned reprocessing in the document's existing source class. Removes old records from the matching ChromaDB collection, clears/rebuilds SQLite chunks, extracts and embeds again, and restores consistent source metadata. Source class cannot be promoted by reprocessing.
- **Path Parameters:**
  - `document_id`: `integer` (Required)
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "message": "Document reprocessed successfully.",
      "data": {
        "id": 1,
        "filename": "example_document.pdf",
        "processing_status": "COMPLETED",
        "total_pages": 14,
        "total_chunks": 48
      }
    }
    ```
  - **`404 Not Found`**: Document not found.

---

### 2.2 Chat & Retrieval Endpoints

#### 2.2.1 Ask a Question (RAG Chat)
- **Endpoint:** `POST /api/chat`
- **Description:** Planned chat endpoint. Embeds the question using `all-MiniLM-L6-v2`, retrieves Top-K chunks from the official SRM AP ChromaDB collection for policy queries, applies a calibrated relevance filter, constructs a grounded prompt with citations, calls Groq server-side, logs both turns in SQLite, and returns answer/source metadata. No retrieval or LLM call is currently implemented.
- **Request Body (`application/json`):**
  ```json
  {
    "session_id": "8a3e79b1-5e91-4cf4-9e7f-68f44d93021a",
    "message": "Example question about an institutional policy",
    "top_k": 4,
    "distance_threshold": 0.35,
    "source_scope": "official_srm_ap"
  }
  ```
  - `session_id` (optional, string): Existing chat session UUID. If omitted or null, a new session is automatically created.
  - `message` (required, string): Student question (1 to 1,000 characters).
  - `top_k` (optional, integer, default: `4`): Number of context chunks to retrieve.
  - `distance_threshold` (optional, float): Proposed ChromaDB cosine-distance threshold; calibrate on evaluation data before setting a default. Lower distances indicate closer matches.
  - `source_scope`: Server-enforced source scope. For SRM AP policy questions only `official_srm_ap` may be searched. Kaggle supplementary material is never policy evidence and must not be used to answer as if it were official.

The value `0.35` is a placeholder from the prior design and is not validated. Do not treat raw ChromaDB cosine distance as cosine similarity; if exposing `similarity_score`, define and test the conversion (`1 - distance`).
- **Responses:**
  - **`200 OK` (Information Found):**
    ```json
    {
      "success": true,
      "data": {
        "session_id": "8a3e79b1-5e91-4cf4-9e7f-68f44d93021a",
        "question": "Example question about an institutional policy",
        "answer": "Illustrative response shape only. An answer must be supported by retrieved official SRM AP source text.",
        "sources": [
          {
            "chunk_id": 14,
            "document_id": 1,
            "document_name": "verified_official_source.pdf",
            "page_number": 1,
            "source_locator": null,
            "similarity_score": 0.0,
            "snippet": "Retrieved source text excerpt; placeholder only."
          }
        ],
        "response_time": 1.45
      }
    }
    ```
  - **`200 OK` (Information Not Found in Context):**
    ```json
    {
      "success": true,
      "data": {
        "session_id": "8a3e79b1-5e91-4cf4-9e7f-68f44d93021a",
        "question": "Example question with no supporting official context",
        "answer": "The official SRM AP documents available to the assistant do not contain information that supports an answer to this question.",
        "sources": [],
        "response_time": 0.22
      }
    }
    ```
  - **`400 Bad Request`**: Empty query string.
  - **`503 Service Unavailable`**: Groq API is unreachable, times out, or rejects the configured request.

---

#### 2.2.2 List Chat Sessions
- **Endpoint:** `GET /api/chat/sessions`
- **Description:** Lists all conversation sessions sorted by most recent activity timestamp.
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "data": [
        {
          "id": "8a3e79b1-5e91-4cf4-9e7f-68f44d93021a",
          "title": "Example conversation",
          "created_at": "2026-11-12T22:52:00Z",
          "updated_at": "2026-11-12T22:52:30Z",
          "message_count": 2
        }
      ]
    }
    ```

---

#### 2.2.3 Create Chat Session
- **Endpoint:** `POST /api/chat/sessions`
- **Description:** Explicitly creates a new chat session.
- **Request Body (`application/json`):**
  ```json
  {
    "title": "Example conversation"
  }
  ```
- **Responses:**
  - **`201 Created`**:
    ```json
    {
      "success": true,
      "data": {
        "id": "9b4f8a22-6f02-4df5-af80-79f55e04132b",
        "title": "Example conversation",
        "created_at": "2026-11-12T22:53:00Z",
        "updated_at": "2026-11-12T22:53:00Z"
      }
    }
    ```

---

#### 2.2.4 Get Session Messages (History)
- **Endpoint:** `GET /api/chat/sessions/{session_id}/messages`
- **Description:** Retrieves the chronological conversation history of a session, including retrieved source attributions.
- **Path Parameters:**
  - `session_id`: `string` (UUID)
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "data": [
        {
          "id": 1,
          "role": "user",
          "content": "Example institutional question",
          "sources": null,
          "response_time": null,
          "created_at": "2026-11-12T22:52:00Z"
        },
        {
          "id": 2,
          "role": "assistant",
          "content": "Illustrative placeholder only; actual content must be supported by retrieved verified official text.",
          "sources": [
            {
              "document_id": 1,
              "document_name": "verified_official_document.pdf",
              "page_number": 1,
              "source_locator": null,
              "score": 0.8142
            }
          ],
          "response_time": 1.45,
          "created_at": "2026-11-12T22:52:02Z"
        }
      ]
    }
    ```
  - **`404 Not Found`**: Session not found.

---

#### 2.2.5 Delete Chat Session
- **Endpoint:** `DELETE /api/chat/sessions/{session_id}`
- **Description:** Deletes a chat session and cascades deletion to all messages within it.
- **Path Parameters:**
  - `session_id`: `string` (UUID)
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "message": "Chat session 8a3e79b1-5e91-4cf4-9e7f-68f44d93021a successfully deleted."
    }
    ```

---

### 2.3 System Endpoints

#### 2.3.1 Health Check
- **Endpoint:** `GET /api/health`
- **Description:** Planned readiness endpoint for API, SQLite, both ChromaDB source collections, embedding model, and Groq connectivity. The existing `/health` endpoint is only a static scaffold and does not perform these checks.
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "status": "healthy",
      "timestamp": "2026-11-12T22:55:00Z",
      "services": {
        "database": {
          "status": "connected",
          "type": "SQLite"
        },
        "vector_index": {
          "status": "loaded",
          "total_vectors": 66,
          "dimension": 384
        },
        "embedding_model": {
          "status": "loaded",
          "model_name": "all-MiniLM-L6-v2"
        },
        "llm": {
          "status": "connected",
          "provider": "Groq",
          "model": "configured model identifier"
        }
      }
    }
    ```

---

#### 2.3.2 System Statistics
- **Endpoint:** `GET /api/stats`
- **Description:** Provides administrative metrics regarding document ingestion, storage utilization, and query counts.
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "data": {
        "total_documents": 2,
        "total_chunks": 66,
        "total_chat_sessions": 5,
        "total_chat_messages": 18,
        "vector_index_size_bytes": 104857,
        "database_size_bytes": 245760,
        "embedding_dimension": 384,
        "llm_provider": "Groq",
        "llm_model": "configured model identifier"
      }
    }
    ```

---

#### 2.3.3 Reconcile ChromaDB Collections
- **Endpoint:** `POST /api/system/rebuild-index`
- **Description:** Proposed administrative recovery endpoint. Compares each ChromaDB source collection to authoritative SQLite chunks and repairs missing/orphaned records using the configured Sentence Transformers model. This endpoint is not implemented; define safeguards, dry-run/reporting behavior, and failure recovery before enabling writes.
- **Responses:**
  - **`200 OK`**:
    ```json
    {
      "success": true,
      "message": "Vector collections successfully reconciled with SQLite.",
      "data": {
        "total_chunks_reconciled": 0,
        "duration_seconds": 1.28
      }
    }
    ```
