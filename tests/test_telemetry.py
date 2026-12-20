"""Roundtrip Episode/EpisodeLog (migrado de tests/test_agent.py, removido na #5)."""

import json
import tempfile
import unittest
from pathlib import Path

from agenticbench.telemetry import Episode, EpisodeLog


class TestTelemetry(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            log = EpisodeLog(Path(d) / "ep.jsonl")
            ep = Episode(bench="deepswe", model="chrizzn", task_id="t1",
                         solved=True, wall_s=12.5, tokens_prompt=100,
                         tokens_completion=40, compactions=2)
            log.add(ep)
            rows = log.read()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].task_id, "t1")
            self.assertEqual(rows[0].tokens_total, 140)
            self.assertEqual(rows[0].compactions, 2)
            raw = json.loads((Path(d) / "ep.jsonl").read_text())
            self.assertEqual(raw["bench"], "deepswe")

    def test_read_missing_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(EpisodeLog(Path(d) / "nope.jsonl").read(), [])


if __name__ == "__main__":
    unittest.main()
