# Benchmark Results

This folder contains genuine outputs from the benchmark runner. Each JSONL
record preserves the dataset question and reference fields alongside the
generated answer, citations, response metadata, run status, and any error.
Results are flushed after each question so a later failure does not discard
previous records.

The current runner supports SRM AP only. The API does not expose retrieved
context; `retrieved_context` is null unless the API explicitly returns that
field. The VIT-AP dataset is present, but its evaluation is pending availability
of an actual VIT-AP RAG endpoint and accepted source category. Do not present
the SRM smoke test as a full benchmark or as a scored evaluation.

Completed SRM runs may be evaluated with the existing Groq LLM Judge. That
process writes separate judge JSONL, Excel-readable CSV, and summary JSON files;
it never reruns RAG. Context-dependent faithfulness and context relevance are
reported as unavailable, not inferred from citations.

Failed judge rows can be resumed from their judge JSONL. Successful rows are
preserved and skipped; retry attempts are bounded, and generated outputs are
updated atomically after each attempt.
