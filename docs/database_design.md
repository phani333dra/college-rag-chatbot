# Database Design & Relational Schema Specification

> **Status and evidence:** This is the planned SQLite/ChromaDB schema, not a deployed database. No application models or database files have been implemented or tested. The only verified persistence-related runtime fact is that Python's standard-library `sqlite3` module is available in the existing Python 3.11 virtual environment.

## 1. Overview and Storage Strategy

The **College AI Chatbot** utilizes a dual-store persistence architecture:
1. **SQLite (via SQLAlchemy ORM, planned):** Stores document metadata, source classification, file hashes, processing status, extracted chunk text and page provenance, chat sessions, and message history. It is the authoritative relational record.
2. **ChromaDB (planned):** Stores persistent embeddings and searchable text/metadata in separate collections for official SRM AP documents and Kaggle supplementary/testing data. The selected embedding function is Sentence Transformers `all-MiniLM-L6-v2` (384 dimensions), called by the application; do not assume Chroma's default embedding function.

Downloaded Kaggle data and vectors must be physically/logically separated from official SRM AP material, for example under `data/kaggle_datasets/` and the `kaggle_supplementary` ChromaDB collection. Official files belong under `data/uploads/official_srm_ap/` and the `official_srm_ap` collection. Queries about SRM AP policy must use only the official collection. Supplementary content must never be cited as official policy.

### Why Embeddings are NOT Stored Directly as BLOBs in SQLite
- **Query Efficiency:** SQLite is a relational engine designed for B-Tree indexing and row lookups; it does not natively compute cosine similarities or k-nearest neighbor (k-NN) vector distance across thousands of multi-dimensional arrays.
- **Memory Overhead:** Storing float arrays inside SQLite blobs inflates database size, impairs caching, and slows down metadata queries.
- **Optimal Separation of Concerns:** ChromaDB provides persistent vector search and associated metadata, while SQLite provides relational integrity, chat history, and the authoritative application records.
- **Bridge Mechanism:** ChromaDB record IDs are strings. Generate a stable string ID for each chunk (for example, `chunk-{document_chunks.id}`) and store it in SQLite and ChromaDB metadata; do not rely on ChromaDB IDs being SQLite integer primary keys.

---

## 2. Entity Relationship Diagram (ERD)

### 2.1 Mermaid ER Diagram

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : "contains (1:N, cascade delete)"
    CHAT_SESSIONS ||--o{ CHAT_MESSAGES : "contains (1:N, cascade delete)"

    DOCUMENTS {
        INTEGER id PK "Auto-incrementing primary key"
        VARCHAR filename "Original file name (e.g. handbook.pdf)"
        VARCHAR source_class "official_srm_ap or kaggle_supplementary"
        VARCHAR file_type "File extension (.pdf or .docx)"
        VARCHAR file_path "Relative path on disk (data/uploads/...)"
        VARCHAR file_hash UK "SHA-256 checksum for deduplication"
        VARCHAR processing_status "PENDING, PROCESSING, COMPLETED, FAILED, DELETING"
        INTEGER total_pages "Total page count"
        INTEGER total_chunks "Total generated chunks count"
        TEXT error_message "Failure diagnostics if status is FAILED"
        DATETIME created_at "Timestamp of upload"
        DATETIME updated_at "Timestamp of last status transition"
    }

    DOCUMENT_CHUNKS {
        INTEGER id PK "SQLite chunk row ID; separate stable ChromaDB string ID"
        INTEGER document_id FK "Foreign key to documents.id (CASCADE)"
        INTEGER chunk_index "Zero-based order within document"
        INTEGER page_number "One-based PDF page; NULL for DOCX"
        VARCHAR source_locator "DOCX heading/paragraph locator or equivalent"
        TEXT chunk_text "Cleaned textual content"
        INTEGER char_count "Length of chunk text"
        INTEGER token_count_est "Estimated token count (~chars / 4)"
        DATETIME created_at "Timestamp of chunk creation"
    }

    CHAT_SESSIONS {
        VARCHAR id PK "UUID4 string identifier"
        VARCHAR title "Display title of the conversation"
        DATETIME created_at "Session creation timestamp"
        DATETIME updated_at "Last activity timestamp"
    }

    CHAT_MESSAGES {
        INTEGER id PK "Auto-incrementing primary key"
        VARCHAR session_id FK "Foreign key to chat_sessions.id (CASCADE)"
        VARCHAR role "Role enum: 'user' or 'assistant'"
        TEXT content "Message text content"
        TEXT sources_json "JSON serialized list of retrieved sources"
        FLOAT response_time "Generation latency in seconds"
        DATETIME created_at "Message creation timestamp"
    }
```

### 2.2 ASCII Diagram Representation

```
+-------------------------------------------------------------+
|                          DOCUMENTS                          |
+-------------------------------------------------------------+
| PK  id                 : INTEGER (AUTOINCREMENT)            |
|     filename           : VARCHAR(255)                       |
|     file_type          : VARCHAR(10)                        |
|     source_class       : VARCHAR(32) (official / Kaggle)    |
|     file_path          : VARCHAR(500)                       |
| UQ  file_hash          : VARCHAR(64)                        |
|     processing_status  : VARCHAR(20)                        |
|     total_pages        : INTEGER DEFAULT 0                  |
|     total_chunks       : INTEGER DEFAULT 0                  |
|     error_message      : TEXT NULL                          |
|     created_at         : DATETIME                           |
|     updated_at         : DATETIME                           |
+-------------------------------------------------------------+
                              |
                              | 1
                              |
                              | contains (ON DELETE CASCADE)
                              |
                              | N
                              v
+-------------------------------------------------------------+
|                       DOCUMENT_CHUNKS                       |
+-------------------------------------------------------------+
| PK  id                 : INTEGER (AUTOINCREMENT)            | <---> [Stable ChromaDB string ID in metadata]
| FK  document_id        : INTEGER -> documents(id)           |
|     chunk_index        : INTEGER                            |
|     page_number        : INTEGER NULL (PDF provenance)      |
|     source_locator     : VARCHAR (DOCX section/paragraph)    |
|     chunk_text         : TEXT                               |
|     char_count         : INTEGER                            |
|     token_count_est    : INTEGER                            |
|     created_at         : DATETIME                           |
+-------------------------------------------------------------+


+-------------------------------------------------------------+
|                        CHAT_SESSIONS                        |
+-------------------------------------------------------------+
| PK  id                 : VARCHAR(36) (UUID)                 |
|     title              : VARCHAR(255)                       |
|     created_at         : DATETIME                           |
|     updated_at         : DATETIME                           |
+-------------------------------------------------------------+
                              |
                              | 1
                              |
                              | contains (ON DELETE CASCADE)
                              |
                              | N
                              v
+-------------------------------------------------------------+
|                        CHAT_MESSAGES                        |
+-------------------------------------------------------------+
| PK  id                 : INTEGER (AUTOINCREMENT)            |
| FK  session_id         : VARCHAR(36) -> chat_sessions(id)   |
|     role               : VARCHAR(20) ('user' | 'assistant') |
|     content            : TEXT                               |
|     sources_json       : TEXT NULL (JSON serialized array)  |
|     response_time      : FLOAT NULL                         |
|     created_at         : DATETIME                           |
+-------------------------------------------------------------+
```

---

## 3. Detailed Table Schema Definitions

### 3.1 Table: `documents`
Stores physical and processing metadata for all documents uploaded by administrators or students.

| Column | Data Type | Nullable | Default | Constraints & Description |
| :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `NO` | Auto | Primary Key (Autoincrement) |
| `filename` | `VARCHAR(255)` | `NO` | None | Original uploaded filename (e.g. `Fee_Structure_2026.pdf`) |
| `file_type` | `VARCHAR(10)` | `NO` | None | Normalized extension: `.pdf` or `.docx` |
| `source_class` | `VARCHAR(32)` | `NO` | None | `official_srm_ap` or `kaggle_supplementary`; controls collection and citation authority |
| `file_path` | `VARCHAR(500)` | `NO` | None | Storage location below the source-specific data directory |
| `file_hash` | `VARCHAR(64)` | `NO` | None | SHA-256 hexadecimal hash; Unique constraint for deduplication |
| `processing_status`| `VARCHAR(20)` | `NO` | `'PENDING'` | Enum: `PENDING`, `PROCESSING`, `COMPLETED`, `FAILED`, `DELETING` |
| `total_pages` | `INTEGER` | `NO` | `0` | Number of detected pages in document |
| `total_chunks` | `INTEGER` | `NO` | `0` | Number of textual chunks generated and indexed |
| `error_message` | `TEXT` | `YES` | `NULL` | Detailed stack/error description if status = `FAILED` |
| `created_at` | `DATETIME` | `NO` | `utcnow()` | UTC timestamp when document was uploaded |
| `updated_at` | `DATETIME` | `NO` | `utcnow()` | UTC timestamp of last status or metadata modification |

**Indices:**
- `ix_documents_file_hash` ON `documents (file_hash)` (UNIQUE)
- `ix_documents_processing_status` ON `documents (processing_status)`

---

### 3.2 Table: `document_chunks`
Stores textual content segments extracted from documents. The integer `id` is the SQLite row key; a stable string derived from it is used as the ChromaDB record ID.

| Column | Data Type | Nullable | Default | Constraints & Description |
| :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `NO` | Auto | Primary Key (Autoincrement); used to derive a stable ChromaDB string ID, not itself the ChromaDB ID |
| `document_id` | `INTEGER` | `NO` | None | Foreign Key -> `documents(id)` with `ON DELETE CASCADE` |
| `chunk_index` | `INTEGER` | `NO` | None | Zero-based sequence number of the chunk within the document |
| `page_number` | `INTEGER` | `YES` | `NULL` | One-based PDF page number; nullable for DOCX because python-docx cannot determine physical pagination |
| `source_locator` | `VARCHAR(255)` | `YES` | `NULL` | DOCX heading/paragraph/table locator where page numbers are unavailable |
| `chunk_text` | `TEXT` | `NO` | None | Extracted, cleaned textual snippet fed into the LLM context |
| `char_count` | `INTEGER` | `NO` | `0` | Character count of `chunk_text` |
| `token_count_est`| `INTEGER` | `NO` | `0` | Approximation of token count ($\approx \text{char\_count} / 4$) |
| `created_at` | `DATETIME` | `NO` | `utcnow()` | UTC creation timestamp |

**Indices:**
- `ix_document_chunks_document_id` ON `document_chunks (document_id)`
- `ix_document_chunks_page_number` ON `document_chunks (document_id, page_number)`

---

### 3.3 Table: `chat_sessions`
Manages chat conversation threads, enabling students to organize different inquiry sessions (e.g., "Hostel Inquiries", "Fee Queries").

| Column | Data Type | Nullable | Default | Constraints & Description |
| :--- | :--- | :--- | :--- | :--- |
| `id` | `VARCHAR(36)` | `NO` | UUID4 | Primary Key (Unique string representation of UUID) |
| `title` | `VARCHAR(255)` | `NO` | `'New Chat'` | Conversation title, auto-generated from the first question |
| `created_at` | `DATETIME` | `NO` | `utcnow()` | UTC creation timestamp |
| `updated_at` | `DATETIME` | `NO` | `utcnow()` | UTC timestamp of the most recent message in the session |

**Indices:**
- `ix_chat_sessions_updated_at` ON `chat_sessions (updated_at DESC)`

---

### 3.4 Table: `chat_messages`
Stores individual conversational turns within a session, including user queries, assistant answers, and grounded provenance metadata.

| Column | Data Type | Nullable | Default | Constraints & Description |
| :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `NO` | Auto | Primary Key (Autoincrement) |
| `session_id` | `VARCHAR(36)` | `NO` | None | Foreign Key -> `chat_sessions(id)` with `ON DELETE CASCADE` |
| `role` | `VARCHAR(20)` | `NO` | None | Role identifier: `'user'` or `'assistant'` |
| `content` | `TEXT` | `NO` | None | Text content of the prompt or generated response |
| `sources_json` | `TEXT` | `YES` | `NULL` | JSON array of retrieved sources: `[{"document_name": "...", "page_number": 3, "score": 0.85}]` |
| `response_time` | `FLOAT` | `YES` | `NULL` | Total roundtrip RAG inference latency in seconds |
| `created_at` | `DATETIME` | `NO` | `utcnow()` | UTC timestamp of message creation |

**Indices:**
- `ix_chat_messages_session_id` ON `chat_messages (session_id, created_at ASC)`

---

## 4. SQLite Optimization & Concurrency Configuration

SQLite is run in embedded mode inside the FastAPI application. To ensure enterprise-grade stability and zero locking errors under concurrent frontend requests:

1. **Write-Ahead Logging (WAL) Mode:**
   ```sql
   PRAGMA journal_mode = WAL;
   ```
   WAL mode allows concurrent readers to proceed uninterrupted while a write transaction (such as document ingestion or message insertion) is in progress.
2. **Synchronous Mode:**
   ```sql
   PRAGMA synchronous = NORMAL;
   ```
   Provides excellent write performance while maintaining database integrity across normal process terminations.
3. **Foreign Key Enforcement:**
   ```sql
   PRAGMA foreign_keys = ON;
   ```
   Ensures that cascading deletes (`ON DELETE CASCADE`) are strictly executed by the SQLite engine, preventing orphaned chunk or message records.
4. **Busy Timeout:**
   ```sql
   PRAGMA busy_timeout = 5000;
   ```
   Instructs SQLite to wait up to 5,000 milliseconds for lock release before throwing an operational error.

---

## 5. Critical Database Operations & Lifecycle Workflows

### 5.1 Document Ingestion Transaction
```python
# Pseudo-transaction in repository
with db.begin():
    # 1. Insert document record
    doc = Document(
        filename=filename,
        file_type=ext,
        file_path=saved_path,
        file_hash=file_hash,
        processing_status="PROCESSING"
    )
    db.add(doc)
    db.flush() # populates doc.id

    # 2. Insert extracted chunks
    chunks = [
        DocumentChunk(
            document_id=doc.id,
            chunk_index=idx,
            page_number=item.page_number,
            source_locator=item.source_locator,
            chunk_text=item.text,
            char_count=len(item.text),
            token_count_est=len(item.text) // 4
        )
        for idx, item in enumerate(extracted_chunks)
    ]
    db.add_all(chunks)
    db.flush() # populates chunk.id for each chunk

    # 3. Add vectors to the source-specific ChromaDB collection
    chunk_ids = [c.id for c in chunks]
    vector_store.add_chunks(
        collection=source_class,
        ids=[f"chunk-{chunk_id}" for chunk_id in chunk_ids],
        embeddings=embeddings,
        metadatas=provenance_metadata,
    )

    # 4. Update document completion status
    doc.total_pages = total_pages
    doc.total_chunks = len(chunks)
    doc.processing_status = "COMPLETED"
```

### 5.2 Planned Document Deletion Workflow (Tombstoning & Recovery)
```python
# ChromaDB and SQLite deletion; pseudocode only, not implemented
# Step 1: Mark as DELETING in SQLite (atomic, prevents queries from retrieving it)
with db.begin():
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise DocumentNotFoundError(f"Document {doc_id} not found")
    doc.processing_status = "DELETING"

# Step 2: Query stable ChromaDB IDs and remove from the document's source collection
chunk_ids = [cid[0] for cid in db.query(DocumentChunk.id).filter(DocumentChunk.document_id == doc_id).all()]
if chunk_ids:
    vector_store.delete(ids=[f"chunk-{chunk_id}" for chunk_id in chunk_ids], collection=doc.source_class)

# Step 3: Delete from SQLite (cascading deletes document_chunks)
with db.begin():
    db.delete(doc)

# Step 4: Delete raw physical file from data/uploads/
if os.path.exists(doc.file_path):
    os.remove(doc.file_path)
```

### 5.3 Vector Retrieval to Text Resolution
```sql
-- Validate retrieved ChromaDB metadata against authoritative SQLite records
SELECT 
    c.id AS chunk_id,
    c.chunk_text,
    c.page_number,
    c.source_locator,
    d.source_class,
    d.filename,
    d.id AS document_id
FROM document_chunks c
JOIN documents d ON c.document_id = d.id
WHERE c.id IN (:chunk_id_1, :chunk_id_2, :chunk_id_3, :chunk_id_4)
  AND d.processing_status = 'COMPLETED';
```

The application must additionally confirm that each row's `source_class` matches the requested collection. For policy questions, only `official_srm_ap` is eligible. ChromaDB cosine distances are lower-is-better; if an API reports similarity, define and test the conversion (cosine similarity = `1 - cosine distance`) rather than comparing distance directly to a similarity threshold.
