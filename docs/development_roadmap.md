# Development Roadmap & Phase Completion Criteria

> **Status and evidence:** This roadmap includes both planned work and verified implementation status. The PDF/DOCX ingestion, chunking, embeddings, persistent ChromaDB, retrieval, Groq answer generation, FastAPI routes, and Streamlit frontend milestones have existing implementations and tests. Kaggle parsing, safe mocked-download handling, supplementary-only routing, and provenance support are implemented in `backend/app/services/kaggle_service.py`; live Kaggle authentication/downloads remain untested because Kaggle is optional. SQLite chat history and deployment remain future work. Do not treat unchecked criteria or example outputs as completed functionality.

## 1. Roadmap Overview

The **College AI Chatbot** is developed following a rigorous, iterative, 15-phase software engineering lifecycle (Phase 0 through Phase 14). Each phase has concrete technical objectives, explicit deliverables, verification tests, and strict gating criteria.

No phase is bypassed or marked complete until its deliverables pass verification tests.

```
[Phase 0: Planning & Arch] --> [Phase 1: Environment] --> [Phase 2: SQLite & Core]
                                                                     |
                                                                     v
[Phase 5: Embeddings]      <-- [Phase 4: Chunking]    <-- [Phase 3: Ingestion]
         |
         v
[Phase 6: ChromaDB Store]  --> [Phase 7: Groq Integration] --> [Phase 8: Unified RAG]
                                                                     |
                                                                     v
[Phase 11: Integration]    <-- [Phase 10: Streamlit]  <-- [Phase 9: FastAPI APIs]
         |
         v
[Phase 12: Testing/Eval]   --> [Phase 13: Improvements] --> [Phase 14: Deployment/Docs]
```

---

## 2. Phase-by-Phase Plan & Gating Criteria

### Phase 0: Project Planning and Architecture
- **Objective:** Establish complete technical architecture, data flows, database schemas, API contracts, traceability matrices, and directory structure prior to writing application code.
- **Deliverables:**
  - `docs/architecture.md`
  - `docs/database_design.md`
  - `docs/api_documentation.md`
  - `docs/frontend_backend_mapping.md`
  - `docs/development_roadmap.md`
  - `docs/progress_tracker.md`
- **Gating Checklist:**
  - [x] Architecture diagram and data flows fully specified.
  - [x] ChromaDB/SQLite consistency and recovery approach documented (planned, not implemented).
  - [x] Grounding and anti-hallucination guardrails documented.
  - [x] Complete REST API endpoints specified with request/response schemas.
  - [x] UI-to-API traceability draft reconciled with ChromaDB, Groq, official/Supplementary source separation, and current folder layout (`docs/frontend_backend_mapping.md`); planned mapping only, not implementation.
  - [ ] **User approval to proceed to Phase 1.**

---

### Phase 1: Environment Setup
- **Objective:** Inspect host environment, configure Python virtual environment, assemble `requirements.txt`, install dependencies, verify library compatibility, and initialize Git repository.
- **Deliverables:**
  - `requirements.txt`
  - `.gitignore`
  - `.env.example`
  - Initialized Git repository
  - Verification script covering Python 3.11, PyMuPDF, python-docx, Sentence Transformers, ChromaDB, Groq SDK, Kaggle API, FastAPI, Uvicorn, Streamlit, and SQLAlchemy.
- **Gating Checklist:**
  - [x] Python 3.11.9 virtual environment exists (audit verified); full target-stack compatibility is not verified.
  - [ ] Existing virtual environment activated and checked using its interpreter.
  - [ ] All packages in `requirements.txt` installed without conflicting dependencies.
  - [ ] Verification script passes all import tests.
  - [ ] Git repository initialized with appropriate `.gitignore`.

---

### Phase 2: Project Structure and Database Design
- **Objective:** Establish the modular folder structure and implement the SQLite database persistence layer using SQLAlchemy ORM models and repository patterns.
- **Deliverables:**
  - Directory skeleton created (`backend/`, `frontend/`, `data/`, `tests/`)
  - Extend the existing `backend/app/` package; do not replace the FastAPI entry point.
  - `backend/app/core/config.py` (Pydantic settings)
  - `backend/app/database/` (SQLite engine/session, models, and repository)
  - `backend/app/models/` and schemas for `Document`, `DocumentChunk`, `ChatSession`, and `ChatMessage`
  - `tests/test_database.py`
- **Gating Checklist:**
  - [ ] Tables created in SQLite with correct types, primary keys, foreign keys, and indexes.
  - [ ] Cascading deletion verified (`ON DELETE CASCADE` removes chunks when a document is deleted).
  - [ ] Pytest suite for database models and repository passes 100%.

---

### Phase 3: Official Document Ingestion
- **Objective:** Build PDF and DOCX parsers for verified official SRM AP documents with page-aware provenance, file validation, and SHA-256 deduplication. Keep official and supplementary inputs separate.
- **Deliverables:**
  - `backend/app/rag/extractor.py` (PyMuPDF and python-docx parsers)
  - `backend/app/services/document_service.py` (File validation, source classification, duplicate check, metadata extraction)
  - Kaggle API workflow in `backend/app/services/kaggle_service.py` for supplementary/testing data stored under `data/kaggle/`; it always targets `supplementary_testing`.
  - Synthetic test fixtures clearly labeled as test data; never presented as SRM AP policy
  - `tests/test_extractor.py`
- **Gating Checklist:**
  - [ ] PDF parser accurately extracts text along with 1-based page numbers.
  - [ ] DOCX parser extracts supported content and uses a documented provenance strategy (python-docx does not provide reliable physical page numbers).
  - [ ] Duplicate document uploads are intercepted via SHA-256 hash match.
  - [ ] Official SRM AP sources and supplementary/test sources cannot be confused.
  - [x] Kaggle client access is lazy and errors are sanitized; credentials are never logged or committed.
  - [x] Kaggle files and vectors are isolated from official SRM AP data and always use `supplementary_testing`.
  - [x] PDF, TXT, CSV, JSON, and JSONL parsing preserve available source provenance; unsupported formats are reported.
  - [ ] Kaggle API authentication and a real dataset download are verified in the user's configured environment.
  - [ ] Unit tests for both supported formats pass.

---

### Phase 4: Text Processing and Chunking
- **Objective:** Implement text sanitization and sliding-window chunking that preserves document provenance (document ID, filename, page number, chunk index).
- **Deliverables:**
  - `backend/app/rag/cleaner.py` (Whitespace normalization, control character stripping, hyphen unwrapping)
  - `backend/app/rag/chunker.py` (Sliding-window chunker with configurable chunk size and overlap)
  - `tests/test_cleaner.py`
  - `tests/test_chunker.py`
- **Gating Checklist:**
  - [ ] Text cleaner removes redundant newlines and non-printable characters.
  - [ ] Chunker produces sliding overlapping chunks without splitting across page boundaries without tracking.
  - [ ] Every chunk retains document ID, page number, and chunk index.
  - [ ] Unit tests pass with various edge-case inputs (empty strings, huge single paragraphs, short texts).

---

### Phase 5: Embedding Generation
- **Objective:** Implement dense vector embedding generation using `sentence-transformers` (`all-MiniLM-L6-v2`), and verify its dimensions and compatibility with ChromaDB's configured cosine distance.
- **Deliverables:**
  - `backend/app/rag/embedder.py` (Singleton model loader, text embedding, batch embedding, configuration-appropriate normalization)
  - `tests/test_embedder.py`
- **Gating Checklist:**
  - [ ] Model loads cleanly without GPU requirement.
  - [ ] Output vectors have dimension exactly 384.
  - [ ] Embedding vectors have the expected dimension and are compatible with the configured ChromaDB distance metric.
  - [ ] Batch embedding handles arbitrary list sizes smoothly.
  - [ ] Embedding unit tests pass.

---

### Phase 6: ChromaDB Vector Store
- **Objective:** Implement persistent ChromaDB collections using application-generated `all-MiniLM-L6-v2` embeddings. Separate official SRM AP documents from Kaggle supplementary/testing data and store provenance on every record.
- **Deliverables:**
  - `backend/app/rag/vector_store.py` (Persistent client, source-specific collections, add/delete/search, and recovery)
  - `tests/test_vector_store.py`
- **Gating Checklist:**
  - [ ] Embeddings, text, stable string IDs, and metadata persist across process restarts.
  - [ ] Official and Kaggle collections remain isolated.
  - [ ] Top-K cosine-distance ordering and any distance-to-similarity conversion are verified.
  - [ ] Add, delete, restart, and recovery behavior are tested against isolated temporary storage.
  - [ ] Unit tests pass.

---

### Phase 7: LLM Integration (Groq)
- **Objective:** Connect to the Groq API using a server-side credential, select/configure a supported model, define grounded prompts, and handle timeouts/provider failures. Never log or expose the key.
- **Deliverables:**
  - `backend/app/rag/llm.py` (Groq client, prompt formatting, connection health check, timeout handling)
  - `tests/test_llm.py`
- **Gating Checklist:**
  - [ ] Groq connectivity succeeds using a locally supplied secret without printing or persisting it in source control.
  - [ ] System prompt strictly enforces answering only from provided context.
  - [ ] Fallback response is generated when prompt context is empty or irrelevant.
  - [ ] Timeout and connection errors are gracefully caught and handled.

---

### Phase 8: Complete Unified RAG Pipeline
- **Objective:** Integrate official-document extraction, chunking, embedding, ChromaDB retrieval, relevance filtering, prompt assembly, Groq generation, and verified source metadata into a unified RAG service. Keep Kaggle content isolated and ineligible for policy claims.
- **Deliverables:**
  - `backend/app/rag/pipeline.py` (Unified RAG orchestrator)
  - `backend/app/services/rag_service.py`
  - `tests/test_rag_pipeline.py`
- **Gating Checklist:**
  - [ ] End-to-end question processing succeeds on indexed sample college documents.
  - [ ] Answers contain accurate facts matching the sample documents.
  - [ ] Sources list contains correct document names, page numbers, and similarity scores.
  - [ ] Out-of-context queries trigger the explicit unavailable message without hallucination.

---

### Phase 9: FastAPI Backend
- **Objective:** Implement all REST API endpoints with Pydantic request/response validation, dependency injection, and standardized error handling.
- **Deliverables:**
  - `backend/app/schemas/` (`document.py`, `chat.py`, `system.py`)
  - `backend/app/api/` route dependencies and route modules
  - Preserve and extend the existing `backend/app/main.py` FastAPI entry point
  - `tests/test_api_*.py` (FastAPI TestClient integration tests)
- **Gating Checklist:**
  - [ ] All 12 specified endpoints respond with correct status codes and JSON schemas.
  - [ ] Swagger UI at `/docs` renders accurately with request/response examples.
  - [ ] File upload, retrieval, deletion, and reprocessing endpoints fully operational.
  - [ ] Chat endpoint processes questions and records message histories in SQLite.
  - [ ] Automated API integration tests pass 100%.

---

### Phase 10: Streamlit Frontend
- **Objective:** Build a clean, responsive, multi-page or tabbed Streamlit interface for students and administrators.
- **Deliverables:**
  - `frontend/config.py`
  - `frontend/api_client.py` (Robust REST client wrapping all backend endpoints)
  - `frontend/components/` (`chat_box.py`, `file_uploader.py`, `doc_table.py`, `metrics_card.py`)
  - Existing `frontend/streamlit_app.py` as the Streamlit entry point
- **Gating Checklist:**
  - [ ] Chat interface displays user/assistant message bubbles with timestamps.
  - [ ] Verified source badges render document name, page number, and similarity score.
  - [ ] Document management page allows drag-and-drop upload, status tracking, reprocessing, and deletion.
  - [ ] System dashboard displays live database and vector store metrics.
  - [ ] Clean error banners and toasts for offline services.

---

### Phase 11: Frontend and Backend Integration
- **Objective:** Verify end-to-end communication between the Streamlit UI and FastAPI backend across all 14 features in the Traceability Matrix.
- **Deliverables:**
  - Integration verification script / manual test execution
  - Verification logs confirming UI actions invoke correct API endpoints and update SQLite/ChromaDB.
- **Gating Checklist:**
  - [ ] Document upload in UI creates SQLite records and ChromaDB records in the correct source collection.
  - [ ] Document deletion in UI removes SQLite records, ChromaDB records, and the correct source file.
  - [ ] Asking a question in UI generates grounded answer with verified source citations.
  - [ ] Session history in UI persists across page refreshes.

---

### Phase 12: Testing and Evaluation
- **Objective:** Execute full Pytest test suite covering unit tests, integration tests, hallucination resistance, irrelevant query handling, and source verification.
- **Deliverables:**
  - `tests/` complete test suite
  - `docs/test_report.md` (Detailed test execution results, pass rates, latency benchmarks)
- **Gating Checklist:**
  - [ ] Comprehensive test suite passes with zero failures.
  - [ ] Hallucination test suite verifies that ungrounded queries return the fallback message.
  - [ ] Source verification tests confirm that returned page numbers match the exact source pages.

---

### Phase 13: System Improvements and Hardening
- **Objective:** Implement enterprise-grade logging, request correlation IDs, input sanitization, performance optimizations, and database connection pooling.
- **Deliverables:**
  - Structured rotating log files (`logs/app.log`)
  - Query caching or optimization where beneficial
  - Input length and character sanitization
- **Gating Checklist:**
  - [ ] Logs capture request methods, response times, and exception tracebacks without leaking secrets.
  - [ ] Long user inputs (> 1000 chars) are cleanly validated and rejected with friendly guidance.

---

### Phase 14: Deployment and Documentation
- **Objective:** Prepare production-ready deployment configurations, user guides, API documentation, and technical interview explanations.
- **Deliverables:**
  - `README.md` (Installation, startup commands, architecture summary)
  - `docs/interview_qa.md` (Technical interview preparation guide covering RAG, ChromaDB, embeddings, SQLite, and system design)
  - System launch scripts (`run_backend.bat`, `run_frontend.bat` or single orchestrator)
- **Gating Checklist:**
  - [ ] README provides reproducible step-by-step startup instructions.
  - [ ] Interview guide thoroughly covers all 11 technical questions specified in prompt.
  - [ ] Project repository is fully organized, tested, and ready for production or academic demonstration.
