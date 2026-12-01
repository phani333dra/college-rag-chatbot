"""Focused tests for benchmark-scoped LLM judge evaluation."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.app.evaluation.evaluation_schemas import (
    EvaluationJudgeDecision,
    EvaluationJudgeInput,
)
from backend.app.evaluation.evaluation_judge import EvaluationJudgeError
from benchmark.evaluate_benchmark import (
    EvaluationOutputPaths,
    InputRunError,
    build_judge_input,
    load_completed_records,
    resume_existing_evaluation,
    run_evaluation,
)
from benchmark.run_benchmark import RESULTS_DIR as BENCHMARK_RESULTS_DIR
from benchmark.run_benchmark import load_questions


def no_wait(delay: float) -> None:
    if delay < 0:
        raise AssertionError("A retry delay cannot be negative.")


class FakeJudge:
    def __init__(self) -> None:
        self.asserted_question_ids: list[str] = []

    def evaluate(
        self,
        evaluation_input: EvaluationJudgeInput,
    ) -> EvaluationJudgeDecision:
        self.asserted_question_ids.append(evaluation_input.question_id)
        return EvaluationJudgeDecision(
            verdict="correct",
            score=4,
            reasoning="The generated response agrees with the supplied reference.",
            missing_facts=[],
            incorrect_facts=[],
            citation_support="unclear",
            confidence=0.8,
        )


def sample_run() -> list[dict]:
    questions = load_questions("srm_ap")
    records = []
    for question in questions:
        records.append(
            {
                **question,
                "run_id": "sample-srm-run",
                "status": "completed",
                "request_source_category": "official_srm_ap",
                "generated_answer": question["reference_answer"],
                "citations": [],
                "retrieved_context": None,
                "retrieved_context_available": False,
                "response_source_category": "official_srm_ap",
                "response_collection_name": "official_srm_ap",
            }
        )
    return records


def create_resume_fixture(
    directory: Path,
    *,
    failed_indexes: set[int] | None = None,
    error_category: str = "rate_limit",
    retry_after_at: str | None = None,
) -> tuple[Path, list[str]]:
    source_records = sample_run()
    source_path = directory / "rag_run.jsonl"
    source_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in source_records),
        encoding="utf-8",
    )

    if failed_indexes is None:
        failed_indexes = set(range(40, 50))
    judge_records = []
    for index, source in enumerate(source_records):
        if index in failed_indexes:
            judgment = {
                "status": "failed",
                "error_category": error_category,
                "error": f"Evaluation judge failed: {error_category}.",
                "model": "test-model",
                "elapsed_seconds": 0.1,
            }
            if retry_after_at is not None:
                judgment["retry_after_at"] = retry_after_at
        else:
            judgment = {
                "status": "completed",
                "verdict": "correct",
                "score_0_to_5": 5,
                "reasoning": "Existing judgment preserved.",
                "missing_facts": [],
                "incorrect_facts": [],
                "citation_support": "supported",
                "confidence": 0.9,
                "model": "test-model",
                "elapsed_seconds": 0.2,
            }
        judge_records.append(
            {
                **source,
                "llm_judge": {
                    **judgment,
                    "evaluation_run_id": "test-evaluation-run",
                },
                "context_dependent_metrics": {
                    "retrieved_context_available": False,
                    "faithfulness_score_1_to_5": None,
                },
            }
        )

    judge_path = directory / "existing_judgments.jsonl"
    judge_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in judge_records),
        encoding="utf-8",
    )
    summary_path = directory / "existing_judgments_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "input_file": str(source_path),
                "judge_model": "test-model",
                "evaluation_run_id": "test-evaluation-run",
            }
        ),
        encoding="utf-8",
    )
    judge_path.with_suffix(".csv").write_text("stale projection\n", encoding="utf-8")
    original_success_lines = judge_path.read_text(encoding="utf-8").splitlines(
        keepends=True
    )[: min(failed_indexes)]
    return judge_path, original_success_lines


class EvaluateBenchmarkTests(unittest.TestCase):
    def test_judge_input_uses_reference_and_citations_without_context(self) -> None:
        record = sample_run()[0]
        record["citations"] = [
            {
                "filename": "Admission-Booklet.pdf",
                "page_number": 4,
                "source_category": "official_srm_ap",
                "collection_name": "official_srm_ap",
            }
        ]

        judge_input = build_judge_input(record)
        payload = judge_input.model_dump(mode="json")

        self.assertEqual(judge_input.expected_answer, record["reference_answer"])
        self.assertEqual(judge_input.official_source_information.pages, [4])
        self.assertEqual(len(judge_input.supporting_citations), 1)
        self.assertNotIn("retrieved_context", payload)

    def test_writes_judgments_csv_and_context_unavailable_summary(self) -> None:
        records = sample_run()
        fake_judge = FakeJudge()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            outputs = EvaluationOutputPaths(
                jsonl=output_directory / "judged.jsonl",
                csv=output_directory / "judged.csv",
                summary=output_directory / "summary.json",
            )
            summary = run_evaluation(
                records,
                fake_judge,
                outputs,
                model_name="test-model",
                input_path=Path("srm-run.jsonl"),
            )

            evaluated = [
                json.loads(line)
                for line in outputs.jsonl.read_text(encoding="utf-8").splitlines()
            ]
            with outputs.csv.open(encoding="utf-8-sig", newline="") as csv_file:
                csv_rows = list(csv.DictReader(csv_file))
            saved_summary = json.loads(outputs.summary.read_text(encoding="utf-8"))

        self.assertEqual(len(evaluated), 50)
        self.assertEqual(len(fake_judge.asserted_question_ids), 50)
        self.assertEqual(len(csv_rows), 50)
        self.assertEqual(summary["completed_judgments"], 50)
        self.assertEqual(summary["average_judge_score_0_to_5"], 4.0)
        self.assertEqual(summary["context_based_faithfulness"]["available_count"], 0)
        self.assertEqual(
            summary["context_based_faithfulness"]["unavailable_count"],
            50,
        )
        self.assertIsNone(evaluated[0]["context_dependent_metrics"]["faithfulness_score_1_to_5"])
        self.assertEqual(csv_rows[0]["question_id"], "SRM001")
        self.assertEqual(saved_summary["run_status"], "completed")

    def test_rejects_non_completed_or_vit_results(self) -> None:
        records = sample_run()
        records[0]["status"] = "failed"
        with self.assertRaises(InputRunError):
            load_completed_records(records)

        records = sample_run()
        records[0]["college"] = "VIT_AP"
        with self.assertRaises(InputRunError):
            load_completed_records(records)

    def test_resume_retries_only_failures_and_preserves_success_lines(self) -> None:
        with tempfile.TemporaryDirectory(dir=BENCHMARK_RESULTS_DIR) as temporary_directory:
            judge_path, successful_lines = create_resume_fixture(
                Path(temporary_directory)
            )
            judge = FakeJudge()

            summary = resume_existing_evaluation(
                judge_path,
                judge,
                delay_seconds=0,
                sleeper=no_wait,
            )

            updated_lines = judge_path.read_text(encoding="utf-8").splitlines(
                keepends=True
            )
            updated_records = [
                json.loads(line)
                for line in updated_lines
            ]
            with judge_path.with_suffix(".csv").open(
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                csv_rows = list(csv.DictReader(csv_file))

        self.assertEqual(updated_lines[:40], successful_lines)
        self.assertEqual(
            judge.asserted_question_ids,
            [f"SRM{number:03d}" for number in range(41, 51)],
        )
        self.assertTrue(
            all(
                row["llm_judge"]["status"] == "completed"
                for row in updated_records
            )
        )
        self.assertEqual(len(csv_rows), 50)
        self.assertEqual(summary["completed_judgments"], 50)
        self.assertEqual(summary["retry_attempts_total"], 10)

    def test_rate_limit_retry_after_and_configured_delay_are_respected(self) -> None:
        with tempfile.TemporaryDirectory(dir=BENCHMARK_RESULTS_DIR) as temporary_directory:
            judge_path, _ = create_resume_fixture(
                Path(temporary_directory),
                failed_indexes={40, 41},
            )
            sleeps: list[float] = []

            class RetryAfterJudge(FakeJudge):
                def __init__(self) -> None:
                    super().__init__()

                def evaluate(
                    self,
                    evaluation_input: EvaluationJudgeInput,
                ) -> EvaluationJudgeDecision:
                    self.asserted_question_ids.append(evaluation_input.question_id)
                    if len(self.asserted_question_ids) == 1:
                        cause = RuntimeError("rate limited")
                        setattr(
                            cause,
                            "response",
                            SimpleNamespace(headers={"retry-after": "20"}),
                        )
                        raise EvaluationJudgeError("rate_limit") from cause
                    return FakeJudge().evaluate(evaluation_input)

            judge = RetryAfterJudge()

            resume_existing_evaluation(
                judge_path,
                judge,
                delay_seconds=3,
                sleeper=sleeps.append,
            )

        self.assertEqual(len(judge.asserted_question_ids), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertGreaterEqual(sleeps[0], 19)

    def test_configurable_delay_is_applied_between_retry_calls(self) -> None:
        with tempfile.TemporaryDirectory(dir=BENCHMARK_RESULTS_DIR) as temporary_directory:
            judge_path, _ = create_resume_fixture(
                Path(temporary_directory),
                failed_indexes={40, 41},
            )
            sleeps: list[float] = []

            resume_existing_evaluation(
                judge_path,
                FakeJudge(),
                delay_seconds=3,
                sleeper=sleeps.append,
            )

        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 3.0, delta=0.1)

    def test_non_rate_limit_failure_is_not_retried_after_one_attempt(self) -> None:
        class AlwaysFailJudge:
            def __init__(self) -> None:
                self.calls = 0

            def evaluate(
                self,
                evaluation_input: EvaluationJudgeInput,
            ) -> EvaluationJudgeDecision:
                self.calls += 1
                _ = evaluation_input.question_id
                raise EvaluationJudgeError("provider_failure")

        with tempfile.TemporaryDirectory(dir=BENCHMARK_RESULTS_DIR) as temporary_directory:
            judge_path, _ = create_resume_fixture(
                Path(temporary_directory),
                failed_indexes={40},
                error_category="provider_failure",
            )
            first_judge = AlwaysFailJudge()
            resume_existing_evaluation(
                judge_path,
                first_judge,
                delay_seconds=0,
                sleeper=no_wait,
            )
            second_judge = AlwaysFailJudge()
            resume_existing_evaluation(
                judge_path,
                second_judge,
                delay_seconds=0,
                sleeper=no_wait,
            )
            updated_records = [
                json.loads(line)
                for line in judge_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(first_judge.calls, 1)
        self.assertEqual(second_judge.calls, 0)
        self.assertEqual(updated_records[40]["llm_judge"]["retry_count"], 1)


if __name__ == "__main__":
    unittest.main()
