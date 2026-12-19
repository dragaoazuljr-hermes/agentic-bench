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
            {"bench": "gauntlet", "task_id": "t2", "model": "muse", "solved": True,
             "wall_s": 40, "tokens_total": 900},
        ]
        rep = score_run(results)
        by_id = {(s["bench"], s["task_id"], s["model"]): s for s in rep["tasks"]}
        muse_t1 = by_id[("gauntlet", "t1", "muse")]
        self.assertEqual(muse_t1["vel"], 1.5)
        self.assertEqual(muse_t1["tok"], 1.5)
        muse_t2 = by_id[("gauntlet", "t2", "muse")]
        # t2 o baseline não rodou → refs ausentes → VEL/TOK 0 (comportamento existente)
        self.assertEqual(muse_t2["vel"], 0.0)
        self.assertEqual(muse_t2["tok"], 0.0)
        self.assertAlmostEqual(rep["overall"],
                               (muse_t1["score"] + muse_t2["score"]
                                + by_id[("gauntlet", "t1", "chrizzn")]["score"]) / 3, places=3)
        md = render_markdown(rep)
        self.assertIn("agentic-bench", md)
        self.assertIn("chrizzn", md)

    def test_baseline_unsolved_run_still_defines_refs(self):
        # Regression (GitHub issue #2): o baseline define T_ref/K_ref por (bench, task_id)
        # mesmo quando não resolveu; o gate de falha (VEL=TOK=0) só vale para o episódio
        # do próprio modelo, não deve zerar VEL/TOK do challenger.
        results = [
            {"bench": "gauntlet", "task_id": "t1", "model": "chrizzn", "solved": False,
             "wall_s": 100, "tokens_total": 1000},
            {"bench": "gauntlet", "task_id": "t1", "model": "muse", "solved": True,
             "wall_s": 100, "tokens_total": 1000},
        ]
        rep = score_run(results)
        by_id = {(s["bench"], s["task_id"], s["model"]): s for s in rep["tasks"]}
        muse = by_id[("gauntlet", "t1", "muse")]
        self.assertEqual(muse["vel"], 1.0)  # T_ref/T_real = 100/100 (antes do fix: 0)
        self.assertEqual(muse["tok"], 1.0)  # K_ref/K_real = 1000/1000
        self.assertAlmostEqual(muse["score"], 0.5 + 0.3 * 1.0 + 0.2 * 1.0, places=3)
        # o episódio não resolvido do próprio baseline mantém o gate de falha por episódio
        base = by_id[("gauntlet", "t1", "chrizzn")]
        self.assertEqual((base["iq"], base["vel"], base["tok"], base["score"]),
                         (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()