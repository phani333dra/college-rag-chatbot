"""Focused tests for the benchmark-only runner."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_benchmark


class RunBenchmarkTests(unittest.TestCase):
    def test_loads_both_fifty_question_datasets(self) -> None:
        srm_questions = run_benchmark.load_questions("srm_ap")
        vit_questions = run_benchmark.load_questions("vit_ap")

        self.assertEqual(len(srm_questions), 50)
        self.assertEqual(srm_questions[0]["question_id"], "SRM001")
        self.assertEqual(srm_questions[-1]["question_id"], "SRM050")
        self.assertEqual(len(vit_questions), 50)
        self.assertEqual(vit_questions[0]["question_id"], "VIT001")
        self.assertEqual(vit_questions[-1]["question_id"], "VIT050")
        for question in (srm_questions[0], vit_questions[0]):
            self.assertTrue(question["reference_answer"])
            self.assertTrue(question["source_title"])
            self.assertTrue(question["source_page"])

    def test_vit_backend_is_unset_and_never_falls_back_to_srm(self) -> None:
        with self.assertRaisesRegex(
            run_benchmark.BackendUnavailableError,
            "no VIT-AP backend endpoint",
        ):
            run_benchmark.get_backend_config("vit_ap")

    def test_posts_verified_contract_and_preserves_returned_fields(self) -> None:
        body = {
            "answer": "The campus is at Neerukonda.",
            "citations": [{"filename": "admission.pdf", "page_number": 4}],
            "source_category": "official_srm_ap",
            "collection_name": "official_srm_ap",
            "response_type": "Official SRM AP document answer",
        }
        fake_response = io.BytesIO(json.dumps(body).encode("utf-8"))
        backend = run_benchmark.BackendConfig(
            "http://localhost:8000",
            "official_srm_ap",
        )
        question = {"question": "Where is the campus?"}

        with patch.object(run_benchmark, "urlopen", return_value=fake_response) as opener:
            result = run_benchmark.post_chat_query(question, backend, 10.0)

        request = opener.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, "http://localhost:8000/chat/query")
        self.assertEqual(
            payload,
            {
                "question": question["question"],
                "source_category": "official_srm_ap",
                "conversation_history": [],
            },
        )
        self.assertEqual(result["citations"], body["citations"])
        self.assertNotIn("retrieved_context", result)

    def test_saves_each_result_and_continues_after_question_failure(self) -> None:
        questions = run_benchmark.load_questions("srm_ap")[:3]
        backend = run_benchmark.BackendConfig(
            "http://localhost:8000",
            "official_srm_ap",
        )
        calls = []

        def send(question, backend, timeout):
            calls.append(question["question_id"])
            self.assertEqual(backend.source_category, "official_srm_ap")
            self.assertGreater(timeout, 0)
            if question["question_id"] == "SRM002":
                raise run_benchmark.ChatRequestError("Chat API returned HTTP 503.")
            return {
                "answer": "Answer",
                "citations": [],
                "source_category": "official_srm_ap",
                "collection_name": "official_srm_ap",
            }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "smoke.jsonl"
            summary = run_benchmark.run_questions(
                questions,
                backend,
                output_path,
                limit=3,
                request_sender=send,
            )
            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(calls, ["SRM001", "SRM002", "SRM003"])
        self.assertEqual(
            [record["status"] for record in records],
            ["completed", "failed", "completed"],
        )
        self.assertEqual(
            records[0]["reference_answer"],
            questions[0]["reference_answer"],
        )
        self.assertIsNone(records[0]["retrieved_context"])
        self.assertFalse(records[0]["retrieved_context_available"])
        self.assertEqual(summary.attempted, 3)
        self.assertEqual(summary.completed, 2)
        self.assertEqual(summary.failed, 1)


if __name__ == "__main__":
    unittest.main()
