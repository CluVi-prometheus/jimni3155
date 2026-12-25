import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset

from scripts.analyze_merger_oom import historical_rows
from scripts.check_merger_adapter import main as check_adapter


class HistoricalRowsTests(unittest.TestCase):
    def setUp(self):
        self.rows = Dataset.from_dict({"row_id": [11, 7, 23], "value": ["a", "b", "c"]})

    def test_full_limited_and_reordered_runs(self):
        for ids, expected in [([11, 7, 23], "abc"), ([11, 7], "ab"), ([23, 11], "ca")]:
            with self.subTest(ids=ids):
                rows = historical_rows(self.rows, ids)
                self.assertEqual(list(rows["value"]), list(expected))

    def test_missing_id(self):
        with self.assertRaisesRegex(ValueError, "missing.*99"):
            historical_rows(self.rows, [23, 99])


class CompletionTests(unittest.TestCase):
    def test_reject_incomplete_or_short_run_before_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["check", "--config", "unused", "--adapter", str(root / "final"),
                    "--require-steps", "2643", "--reload"]
            for planned, completed in [(2643, 2147), (3, 3)]:
                status = dict(planned_steps=planned, completed_steps=completed,
                              complete=planned == completed)
                (root / "merger_run_status.json").write_text(json.dumps(status))
                with patch("sys.argv", args), self.assertRaisesRegex(RuntimeError, "2643"):
                    check_adapter()
