# Benchmark LLM Judge Method

## Input and judge

`benchmark/evaluate_benchmark.py` evaluates one completed 50-question SRM AP
JSONL run. It validates that the ordered IDs are SRM001-SRM050, each row is
completed, each question/reference/source field matches the SRM CSV, and every
request used `official_srm_ap`. Failed smoke-test records and VIT-AP rows are
rejected.

The script adapts each question to the existing
`EvaluationJudgeInput` schema and calls the existing `GroqEvaluationJudge`.
The judge receives the question, AI-assisted source-grounded reference answer,
source title/page, generated answer, response source metadata, and API-returned
citations. It does not receive retrieved context or source-document text.
Judge output is validated by the existing `EvaluationJudgeDecision` schema:
verdict, score (integer 0-5), reasoning, missing and incorrect facts, citation
support, and confidence.

The score is the existing judge's combined assessment of correctness,
completeness, contradictions, and relevance. It is not a separate
rubric-only correctness subscore and uses the judge schema's 0-5 scale rather
than the preliminary rubric's 1-5 scales. The verdict supplies the categorical
correctness outcome.

## Context-dependent metrics

The current `/chat/query` response does not return retrieved text/context.
Consequently:

- Context-based faithfulness scores are null and marked unavailable.
- Context relevance scores are null and marked unavailable.
- The judge's `citation_support` output is preserved as a citation-metadata
  judgment; citation filenames/pages are not treated as source text and do not
  prove that the cited passages support the answer.

The reference dataset is AI-assisted and source-grounded. The evaluation does
not claim human verification.

## Outputs and reproducibility

For each completed or failed judge request, the script flushes:

- A JSONL record with the original benchmark row, LLM judge output or explicit
  failure, and unavailable context-dependent metrics.
- An Excel-readable UTF-8-BOM CSV with the question, reference and generated
  answers, citation filenames/pages, judge score/verdict/explanation, and
  unavailable metrics.

At the end, a JSON summary records counts, score distribution, average judge
score/confidence, citation-support counts, and context-metric availability.
Output filenames include the input run ID and a UTC timestamp. Judge failures
are recorded per question; missing judge-client configuration stops the run
after the first failure rather than retrying all remaining rows.

Run the completed SRM AP input from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m benchmark.evaluate_benchmark --input benchmark\results\srm_ap_20261128T185559190053Z.jsonl
```

The command evaluates saved RAG outputs only; it does not call `/chat/query` or
rerun the benchmark. The existing judge loads `GROQ_API_KEY` from the process
environment or the project's `.env` file.

## Resuming failed judgments

Resume from the existing judge JSONL with:

```powershell
.\.venv\Scripts\python.exe -m benchmark.evaluate_benchmark --resume-from benchmark\results\srm_ap_20261128T185559190053Z_judge_20261128T194148889388Z.jsonl --delay-seconds 5 --max-rate-limit-retries 3
```

Only rows whose `llm_judge.status` is `failed` are eligible. Completed JSONL
lines are preserved byte-for-byte and are never passed to the judge again.
Retry counts persist on failed rows: rate-limit failures are capped at the
configured maximum additional attempts (default 3); non-rate-limit failures
receive at most one additional attempt.

The evaluator reads Groq's `Retry-After` header from the existing judge error
chain when available, stores it as an absolute retry time, and waits until that
time before another judge call. `--delay-seconds` also sets the minimum gap
between calls. After each retry result, it atomically replaces the JSONL
journal, CSV projection, and summary. The JSONL journal is canonical, so a
later resume can rebuild the projections if the process stops between file
replacements. No RAG query is made during resume.
