import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenticbench.score import score_episode, score_run, render_markdown


class TestScore(unittest.TestCase):
    def test_solved_faster_than_baseline_scores_above_iq_only(self):
        s = score_episode(bench="gauntlet", task_id="t1", model="muse", solved=True,
                          wall_s=50, tokens_total=1000, ref_wall_s=100, ref_tokens=2000)
        self.assertEqual(s.iq, 1.0)
        self.assertEqual(s.vel, 1.5)   # clamp no cap
        self.assertEqual(s.tok, 1.5)   # clamp no cap
        self.assertAlmostEqual(s.score, 0.5 + 0.3 * 1.5 + 0.2 * 1.5, places=3)

    def test_failed_task_gates_vel_tok_to_zero(self):
        s = score_episode(bench="gauntlet", task_id="t1", model="muse", solved=False,
                          wall_s=10, tokens_total=100, ref_wall_s=100, ref_tokens=2000)
        self.assertEqual((s.iq, s.vel, s.tok, s.score), (0.0, 0.0, 0.0, 0.0))

    def test_baseline_no_ref_yields_zero_vel_tok(self):
        s = score_episode(bench="gauntlet", task_id="t1", model="chrizzn", solved=True,
                          wall_s=100, tokens_total=2000)
        self.assertEqual(s.vel, 0.0)  # sem referência ainda
        self.assertEqual(s.tok, 0.0)

    def test_continuous_iq_gauntlet(self):
        s = score_episode(bench="gauntlet", task_id="t1", model="muse", solved=True,
                          wall_s=100, tokens_total=1000, iq=0.6,
                          ref_wall_s=100, ref_tokens=1000)
        self.assertAlmostEqual(s.score, 0.5 * 0.6 + 0.3 * 1.0 + 0.2 * 1.0, places=3)

    def test_score_run_uses_baseline_refs_and_aggregates(self):
        results = [
            {"bench": "gauntlet", "task_id": "t1", "model": "chrizzn", "solved": True,
             "wall_s": 100, "tokens_total": 2000},
            {"bench": "gauntlet", "task_id": "t1", "model": "muse", "solved": True,
             "wall_s": 50, "tokens_total": 1000},
            {"bench": "gauntlet", "task_id": "t2", "model": "chrizzn", "solved": False,
             "wall_s": 80, "tokens_total": 1500},
            {"bench": "gauntlet", "task_id": "t2", "model": "muse", "solved": True,
             "wall_s": 40, "tokens_total": 900},
        ]
        rep = score_run(results)
        by_id = {(s["bench"], s["task_id"], s["model"]): s for s in rep["tasks"]}
        muse_t1 = by_id[("gauntlet", "t1", "muse")]
        self.assertEqual(muse_t1["vel"], 1.5)
        self.assertEqual(muse_t1["tok"], 1.5)
        muse_t2 = by_id[("gauntlet", "t2", "muse")]
        # t2 chrizzn não resolveu → sem ref → VEL/TOK 0 (gate da ausência de baseline)
        self.assertEqual(muse_t2["vel"], 0.0)
        self.assertEqual(muse_t2["tok"], 0.0)
        self.assertAlmostEqual(rep["overall"],
                               (muse_t1["score"] + muse_t2["score"]
                                + by_id[("gauntlet", "t1", "chrizzn")]["score"]
                                + by_id[("gauntlet", "t2", "chrizzn")]["score"]) / 4, places=3)
        md = render_markdown(rep)
        self.assertIn("agentic-bench", md)
        self.assertIn("chrizzn", md)


if __name__ == "__main__":
    unittest.main()