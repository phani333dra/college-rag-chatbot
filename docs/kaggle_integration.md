# Kaggle Supplementary Dataset Integration

Kaggle datasets are supplementary/testing material only. This integration
always sends their chunks to the existing `supplementary_testing` ChromaDB
collection. It does not expose a destination selector, and Kaggle content must
never be used as evidence for official SRM AP policy.

## Setup

The Kaggle Python package is an optional dependency and is not included in the
base application requirements. When you are ready to use the integration, run
from the project root:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r requirements-kaggle.txt
```

Configure Kaggle authentication locally using Kaggle's documented setup. Do
not put credentials in source files, command-line arguments, logs, or this
project's `.env`. The integration does not inspect or print credential values.

## Download and ingest

Run the module from the project root with a public dataset identifier in
`owner/dataset` format:

```powershell
& ".\.venv\Scripts\python.exe" -m backend.app.services.kaggle_service owner/dataset
```

The command downloads into a temporary staging directory under
`data/kaggle/<owner>/`, validates and extracts the archive into
`data/kaggle/<owner>/<dataset>/content/`, then runs the existing ingestion
pipeline. Successful datasets receive a completion marker; repeating the
command reports `already_ingested` instead of duplicating ingestion. Stable
dataset-scoped chunk IDs make already-written chunks safe to upsert if an
ingestion needs to be retried after a failure.

PDF, TXT, CSV, JSON, and JSONL files are processed. Other file types are listed
as skipped. The parser preserves the original relative filename and available
page, line/section, CSV row, JSON record/path, and dataset owner/name metadata.
Ingestion failures are reported without exposing Kaggle provider exception
details or credentials.

The shared parser also accepts a Hugging Face repository source for an
already-local file. In that case, provenance records platform `huggingface`,
repository owner/name, the validated Hugging Face dataset URL, and an optional
institution label. Such records remain supplementary/testing data and are not
official university policy.

The integration's tests use temporary archives and mocked Kaggle calls. They
do not download a real dataset or make Kaggle credentials available to tests.
