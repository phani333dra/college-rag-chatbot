# College RAG Research Benchmark

This folder contains a reproducible question-and-answer benchmark for
retrieval-augmented generation (RAG) systems at **SRM AP** and **VIT-AP**. The
benchmark is university-specific: each question has a reference answer and a
traceable source title/page. Dataset preparation is AI-assisted and
source-grounded; no human verification is claimed.

## Benchmark datasets

Each dataset has 50 questions:

| University | Dataset | IDs | Current evaluation status |
|---|---|---|---|
| SRM AP | [`dataset/srm_ap_questions_50.csv`](dataset/srm_ap_questions_50.csv) | SRM001-SRM050 | RAG run and LLM-judge evaluation completed |
| VIT-AP | [`dataset/vit_ap_questions_50.csv`](dataset/vit_ap_questions_50.csv) | VIT001-VIT050 | Dataset prepared; RAG evaluation pending a VIT-AP RAG system |

Both use the exact 11-column schema in
[`dataset/question_template.csv`](dataset/question_template.csv):

`question_id`, `college`, `category`, `question`, `reference_answer`,
`source_title`, `source_url`, `source_page`, `answerable`, `verified_by`,
`verification_date`.

The source title, URL (when recorded), and page make the reference answer
traceable. Page numbers refer to the cited PDF/source page; they do not imply
that a human verified the answer. Many `source_url` values are blank rather
than guessed. The [source registry](dataset/source_registry.csv) lists 17
documents, but 16 currently have no direct URL. The
[source inventory](sources/source_inventory.md) records document metadata,
topics, page information, and its limits; its “appears official” assessment is
not independent verification of the download location or current policy
status.

### SRM AP source coverage

The SRM dataset has 49 questions referencing the 2026-2027 Admission Booklet
and one question, SRM010, referencing page 2 of the SRM Common Brochure AW.
The source registry identifies the local PDFs as
`Admission-Booklet-AY-2026-2027-Domestic (1).pdf` and
`SRMAP-Common-Brochure-Feb26.pdf`. The image-only brochure question is marked
for human cross-checking in the dataset review; it is not presented here as
human-verified.

### VIT-AP source coverage

The VIT-AP dataset draws from the university policy and information documents
listed in the source registry and source inventory. Its review report records
AI-assisted source-page checks and pending human review. Some documents may be
dated policies, so the dataset describes what the cited document says and
should not be treated as confirmation of current rules.

## Reproduce the SRM AP benchmark

Run commands from the repository root with the project's Python environment
and a running SRM AP backend that accepts the `official_srm_ap` source
category. The default endpoint is `http://127.0.0.1:8000/chat/query`; set
`SRM_AP_API_URL` or pass `--backend-url` when the service uses another URL.

Start with one question:

```powershell
.\.venv\Scripts\python.exe benchmark\run_benchmark.py --college srm_ap --limit 1
```

Run all 50 questions:

```powershell
.\.venv\Scripts\python.exe benchmark\run_benchmark.py --college srm_ap --limit 50
```

The runner sends `question`, `source_category`, and
`conversation_history` to the existing API. It records the API answer,
returned citations, source metadata, status, and timing in an incrementally
written JSONL file under `benchmark/results/`. The API does not expose
retrieved text/context; the runner does not fabricate it.

The completed run documented here is
[`results/srm_ap_20261128T185559190053Z.jsonl`](results/srm_ap_20261128T185559190053Z.jsonl):
**50 attempted, 50 completed, 0 failed**.

## Reproduce the LLM-judge evaluation

The evaluator reads a completed RAG JSONL and uses the existing
`GroqEvaluationJudge`; it does not call the RAG endpoint. For a fresh run, pass
the JSONL produced by the runner:

```powershell
.\.venv\Scripts\python.exe -m benchmark.evaluate_benchmark --input benchmark\results\RUN_JSONL_FILENAME.jsonl
```

The judge requires `GROQ_API_KEY`, provided through the process environment or
a local `.env` file. Keep `.env` local and never commit credentials. The
recorded SRM evaluation used model `openai/gpt-oss-120b`; its existing outputs
are the [judge JSONL](results/srm_ap_20261128T185559190053Z_judge_20261128T194148889388Z.jsonl),
[Excel-readable CSV](results/srm_ap_20261128T185559190053Z_judge_20261128T194148889388Z.csv),
and [summary JSON](results/srm_ap_20261128T185559190053Z_judge_20261128T194148889388Z_summary.json).
See [LLM judge methodology](evaluation/llm_judge_method.md) for the input
schema, output schema, score meaning, and resume procedure.
[`evaluation/scoring_rubric.md`](evaluation/scoring_rubric.md) is a preliminary
separate-metric rubric; it was not used for this run. Do not report its
proposed 1-5 correctness, faithfulness, or relevance scores as measured
results.

## Current SRM AP results

The completed judge run reports **50 completed judgments, 0 failures**:

- Verdicts: 13 `correct`, 37 `incorrect`, 0 `needs_review`
- Average combined judge score: **1.50/5**
- Score counts: 33 scored 0, 2 scored 2, 2 scored 3, and 13 scored 5

The 0-5 judge score combines correctness, completeness, contradictions, and
relevance. It is not a verified accuracy percentage. The judge marked missing
required information in all 37 incorrect answers; common issues include
abstention despite the reference containing an answer, incomplete multi-part
answers, unsupported/incorrect details, and missing citations. The detailed
[SRM findings report](results/srm_ap_findings.md) discusses these cases and
possible rubric effects. The [final SRM report](results/srm_ap_final_report.md)
provides the complete run, methods, limitations, and recommendations.

## Limitations

- The `/chat/query` response did not include retrieved passages. The evaluator
  did not measure context-based faithfulness or context relevance; both remain
  unavailable for all 50 questions.
- Citation-support judgments use the judge's available reference and citation
  metadata. Citation filenames/pages are not retrieved source text and do not
  independently prove that a passage supports an answer.
- References were prepared with AI assistance and source checks, not
  systematic human verification. The LLM judge is not human adjudication.
- The source registry does not yet provide direct URLs for most local source
  documents. Before publication, add verified official URLs and review source
  dates and page references; do not infer missing links.
- The local source PDFs are university materials. Their redistribution rights
  were not established in this project. Do not publish the PDFs unless
  permission or a suitable license is confirmed. Prefer official source URLs
  and page references.
- The workspace includes older smoke/partial RAG JSONLs in addition to the
  completed run. They are diagnostic artifacts, not the full benchmark result;
  publish only the canonical run, its completed judge outputs, and reports
  unless the earlier runs are explicitly labelled as development history.

## VIT-AP evaluation status

The VIT-AP 50-question dataset is ready, but **VIT-AP RAG evaluation is
pending**. No VIT-AP RAG endpoint/system and collection are currently available
to run these questions. Do not route VIT-AP questions to an SRM AP collection
or claim a cross-university comparison until an actual VIT-AP system is
configured and evaluated.

## Publication and local-file review

The repository-level and benchmark `.gitignore` files exclude environment
files, credential-like filenames, Python caches, virtual environments, and
temporary files. No `.env` file or credential-like token was found in the
benchmark text scan. The benchmark-specific ignore rules do not exclude the
local source PDFs or old result JSONLs. Because PDF redistribution permission
is unknown, add a benchmark source-PDF exclusion before staging unless
permission is confirmed; use a curated list of intended result artifacts
rather than ignoring all results.

The source inventory includes PDF metadata author names, and the PDFs may
contain institutional contact details. These were not identified as secrets,
but review the source files and metadata for personal information before
public release. The source registry also contains a VIT-AP webpage URL with a
`utm_source=chatgpt.com` tracking parameter; clean or verify that reference
before publication.

The VIT-AP human-review checklist currently has checked question boxes despite
an introductory statement that all boxes are unchecked and that the document
does not record human verification. Do not use or publish that checklist as
verification evidence until its status is reconciled. The current datasets and
reports do not claim systematic human verification.
