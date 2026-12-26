"""Offline checks for efficiency metrics rebuilt from saved runs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import _compute_efficiency, _load_existing_results
from lib_tasks import Task


class ResumeUsageTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name)
        self.task = Task("example", "Example", "test", "automated", 60, [], "", "", [])
        self.folder = self.batch / self.task.task_id
        self.folder.mkdir()
        grade = {"task_id": "example", "score": 0.5, "grading_type": "automated"}
        (self.folder / "grading.json").write_text(json.dumps(grade), encoding="utf-8")

    def load(self):
        _, results, grades, skipped = _load_existing_results(
            self.batch, [self.task], 1, None, False, False, "test"
        )
        self.assertEqual(skipped, 1)
        return _compute_efficiency(results, grades)

    def test_resume_counts_assistant_usage_in_efficiency(self):
        usage = {"input": 75, "output": 25, "totalTokens": 100, "cost": {"total": 0.01}}
        transcript = [
            {"type": "message", "message": {"role": role, "usage": usage}}
            for role in ("assistant", "toolResult", "assistant")
        ]
        (self.folder / "transcript.json").write_text(
            json.dumps(transcript), encoding="utf-8"
        )

        metrics = self.load()
        self.assertEqual(metrics["total_requests"], 2)
        self.assertEqual(metrics["total_input_tokens"], 150)
        self.assertEqual(metrics["total_output_tokens"], 50)
        self.assertEqual(metrics["total_tokens"], 200)
        self.assertEqual(metrics["total_cost_usd"], 0.02)
        self.assertEqual(metrics["score_per_1k_tokens"], 2.5)
        self.assertEqual(metrics["score_per_dollar"], 25)

    def test_missing_transcript_still_loads_the_saved_grade(self):
        metrics = self.load()
        self.assertEqual(metrics["per_task"][0]["score"], 0.5)
        self.assertEqual(metrics["total_tokens"], 0)
        self.assertIsNone(metrics["score_per_1k_tokens"])

    def test_unreadable_usage_does_not_discard_a_valid_grade(self):
        message = {"role": "assistant", "usage": None}
        (self.folder / "transcript.json").write_text(
            json.dumps([{"type": "message", "message": message}]), encoding="utf-8"
        )
        with self.assertLogs(level="WARNING"):
            metrics = self.load()
        self.assertEqual(metrics["per_task"][0]["score"], 0.5)
        self.assertEqual(metrics["total_requests"], 0)
