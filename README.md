# College AI RAG Chatbot

A Streamlit chatbot backed by FastAPI that answers questions using documents
retrieved from isolated ChromaDB collections. Official SRM AP policy questions
use `official_srm_ap`; supplementary/testing questions use
`supplementary_testing`. The application does not silently switch between them.

## Features

- PDF and DOCX text extraction with page and paragraph provenance.
- Table-aware PDF extraction for fee and scholarship tables.
- ChromaDB vector search using Sentence Transformers.
- Grounded answer generation through the Groq API.
- Source citations and an insufficient-evidence response.
- Separate official and supplementary document collections.
- Streamlit chat, source selection, and document-upload interface.
- A source-grounded chatbot evaluation dashboard with persisted run history.

## Technology

- Python **3.14.4** was used in the source workspace. The project does not
  currently declare a supported Python range in package metadata.
- FastAPI and Uvicorn
- Streamlit and HTTPX
- ChromaDB
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Groq (`openai/gpt-oss-120b`)
- PyMuPDF and python-docx

## Installation

Run these commands from the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell prevents virtual-environment activation, run commands using the
interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Environment configuration

Edit `.env` locally:

- `GROQ_API_KEY` — required for Groq answer generation. Add your own key; do not
  commit or share `.env`.
- `RAG_DOCUMENT_CONTEXT_MAX_CHARACTERS` — optional positive character budget
  for retrieved document context. Defaults to `12000`.
- `RAG_BACKEND_URL` — optional frontend backend URL. Defaults to
  `http://127.0.0.1:8001`.

The `.env.example` file contains variable names and non-secret defaults only.

## Chatbot evaluation

The **Evaluation Dashboard** runs a verified question set through the existing
FastAPI chat endpoint and reports actual outcomes. It requires the official
admission booklet to be ingested into `official_srm_ap` and uses the configured
Groq API key for both answer generation and a separate LLM judge, so a full run
uses additional Groq API credits. The dashboard defaults to five questions and
shows per-question progress; each completed result is saved immediately.
Needs-review answers are excluded from confirmed-answer accuracy. Human
validation of a sample of judge results is recommended.

Run an evaluation explicitly from the project root without starting Streamlit
or the FastAPI server:

```powershell
.\.venv\Scripts\python.exe -m backend.app.evaluation.cli --limit 1
```

The CLI defaults to five questions (`--limit 5`); use `--full` to evaluate the
full checked-in dataset. It uses the same evaluation pipeline and SQLite
checkpoints, prints the final report in that terminal, and never starts
automatically with FastAPI.

See [docs/evaluation.md](docs/evaluation.md) for the dataset, evaluation method,
API endpoints, metrics, and limitations.

## Start the application

Open two terminals in the project root.

Backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` in a browser. The FastAPI docs are available at
`http://127.0.0.1:8000/docs`.

## Document ingestion and source selection

This handover archive does **not** contain a preloaded ChromaDB database or
source documents. On first backend startup, the application creates the
collections empty. Upload authorized documents to populate them:

1. In Streamlit, open **Upload documents**.
2. Select the appropriate source category.
3. Upload a PDF or DOCX (maximum 10 MB) and choose **Upload and process**.
4. Wait for the ingestion summary before asking questions.

Use only verified SRM AP source material in **Official SRM AP documents**.
Use **Supplementary testing documents** only for non-policy testing data.
During chat, select the collection in the sidebar. The selected collection is
the only collection searched for that request.

The upload interface accepts PDF and DOCX files. The optional Kaggle import
workflow is documented in `docs/kaggle_integration.md`; it requires a separate
Kaggle setup and uses the supplementary collection.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Documentation notes

The Markdown files under `docs/` include design and planning references. Some
describe proposed architecture and may not reflect the current implementation.
For current startup, configuration, upload, and source-selection instructions,
use this README and the application code.
