"""Testes de ponta a ponta do CLI scripts/score.py (issue #1).

Fixtures em tmp dir cobrem: episodes gauntlet (iq contínuo) + DeepSWE (binário),
seleção do timestamp mais recente por (modelo, bench, task), gravação de
report.md/report.json e erros claros de root vazio/ausente.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location("score_cli", ROOT / "scripts" / "score.py")
assert _SPEC and _SPEC.loader
score_cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(score_cli)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")


def _gauntlet(task_id: str, model: str, *, solved: bool, iq: float,
              wall_s: float, tokens_total: int, compactions: int = 0) -> dict:
    return {"bench": "gauntlet", "task_id": task_id, "model": model,
            "solved": solved, "iq": iq, "wall_s": wall_s,
            "tokens_total": tokens_total, "compactions": compactions}


def _deepswe(task_id: str, model: str, *, solved: bool,
             wall_s: float, tokens_total: int) -> dict:
    # DeepSWE: iq binário (0.0/1.0), sem reward contínuo
    return {"bench": "deepswe", "task_id": task_id, "model": model,
            "solved": solved, "iq": 1.0 if solved else 0.0,
            "wall_s": wall_s, "tokens_total": tokens_total, "compactions": 0}


class TestScoreCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "results"
        self.out = Path(self._tmp.name) / "report-out"

    def test_end_to_end_gauntlet_iq_continuo_e_deepswe_binario(self):
        _write_jsonl(self.root / "chrizzn" / "gauntlet" / "20261219T100000Z" / "episodes.jsonl", [
            _gauntlet("t1", "chrizzn", solved=True, iq=1.0, wall_s=100, tokens_total=2000,
                      compactions=1),
            _gauntlet("t2", "chrizzn", solved=False, iq=-1.0, wall_s=50, tokens_total=800),
        ])
        _write_jsonl(self.root / "chrizzn" / "deepswe" / "20261219T100000Z" / "episodes.jsonl", [
            _deepswe("d1", "chrizzn", solved=True, wall_s=30, tokens_total=500),
        ])
        _write_jsonl(self.root / "muse" / "gauntlet" / "20261219T110000Z" / "episodes.jsonl", [
            _gauntlet("t1", "muse", solved=True, iq=0.6, wall_s=50, tokens_total=1000,
                      compactions=2),
            _gauntlet("t2", "muse", solved=False, iq=0.0, wall_s=40, tokens_total=900),
        ])
        _write_jsonl(self.root / "muse" / "deepswe" / "20261219T110000Z" / "episodes.jsonl", [
            _deepswe("d1", "muse", solved=False, wall_s=20, tokens_total=300),
        ])

        rc = score_cli.main(["--root", str(self.root), "--out", str(self.out)])
        self.assertEqual(rc, 0)

        md_path, json_path = self.out / "report.md", self.out / "report.json"
        self.assertTrue(md_path.exists())
        self.assertTrue(json_path.exists())
        report = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(report["baseline"], "chrizzn")
        self.assertEqual(set(report["by_bench"]), {"gauntlet", "deepswe"})

        by_key = {(s["bench"], s["task_id"], s["model"]): s for s in report["tasks"]}
        self.assertEqual(len(report["tasks"]), 6)

        # gauntlet: iq contínuo preservado (não binarizado) + VEL/TOK vs baseline
        muse_t1 = by_key[("gauntlet", "t1", "muse")]
        self.assertEqual(muse_t1["iq"], 0.6)
        self.assertEqual(muse_t1["vel"], 1.5)   # clamp(100/50) = 2 -> 1.5
        self.assertEqual(muse_t1["tok"], 1.5)   # clamp(2000/1000) = 2 -> 1.5
        self.assertAlmostEqual(muse_t1["score"], 0.5 * 0.6 + 0.3 * 1.5 + 0.2 * 1.5, places=3)
        self.assertEqual(muse_t1["compactions"], 2)  # eventos de compactação fluem

        # gate de falha: não resolvido => IQ/VEL/TOK 0 mesmo com iq contínuo negativo
        muse_t2 = by_key[("gauntlet", "t2", "muse")]
        self.assertEqual((muse_t2["iq"], muse_t2["vel"], muse_t2["tok"], muse_t2["score"]),
                         (0.0, 0.0, 0.0, 0.0))

        # deepswe: binário — resolvido vale 1, não resolvido gateia tudo
        self.assertEqual(by_key[("deepswe", "d1", "chrizzn")]["iq"], 1.0)
        muse_d1 = by_key[("deepswe", "d1", "muse")]
        self.assertEqual((muse_d1["solved"], muse_d1["score"]), (False, 0.0))

        md = md_path.read_text(encoding="utf-8")
        self.assertIn("gauntlet", md)
        self.assertIn("deepswe", md)
        self.assertIn("compactações", md)

    def test_timestamp_mais_recente_por_task(self):
        # t1 re-rodado em ts mais novo; t2 só existe no ts antigo.
        # Regra: t1 usa SOMENTE o ts mais recente; t2 sobrevive do ts antigo.
        _write_jsonl(self.root / "muse" / "gauntlet" / "20261219T090000Z" / "episodes.jsonl", [
            _gauntlet("t1", "muse", solved=False, iq=0.0, wall_s=10, tokens_total=100),
            _gauntlet("t2", "muse", solved=True, iq=1.0, wall_s=20, tokens_total=200),
        ])
        _write_jsonl(self.root / "muse" / "gauntlet" / "20261219T100000Z" / "episodes.jsonl", [
            _gauntlet("t1", "muse", solved=True, iq=1.0, wall_s=30, tokens_total=300),
        ])

        score_cli.main(["--root", str(self.root), "--out", str(self.out)])
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))

        by_key = {(s["bench"], s["task_id"], s["model"]): s for s in report["tasks"]}
        self.assertEqual(len(report["tasks"]), 2)
        self.assertEqual(by_key[("gauntlet", "t1", "muse")]["solved"], True)  # ts novo
        self.assertEqual(by_key[("gauntlet", "t1", "muse")]["wall_s"], 30)
        self.assertEqual(by_key[("gauntlet", "t2", "muse")]["solved"], True)  # ts antigo
        self.assertNotIn(("gauntlet", "t1", "muse", False),
                         [(s["bench"], s["task_id"], s["model"], s["solved"])
                          for s in report["tasks"]])

    def test_out_default_is_root_report(self):
        _write_jsonl(self.root / "muse" / "deepswe" / "20261219T100000Z" / "episodes.jsonl", [
            _deepswe("d1", "muse", solved=True, wall_s=10, tokens_total=100),
        ])
        score_cli.main(["--root", str(self.root)])
        self.assertTrue((self.root / "report" / "report.md").exists())
        self.assertTrue((self.root / "report" / "report.json").exists())

    def test_root_ausente_da_erro_claro(self):
        with self.assertRaises(SystemExit) as cm:
            score_cli.main(["--root", str(self.root / "nao-existe")])
        self.assertIn("não encontrado", str(cm.exception))

    def test_root_vazio_ou_sem_episodes_da_erro_claro(self):
        self.root.mkdir(parents=True)
        with self.assertRaises(SystemExit) as cm:
            score_cli.main(["--root", str(self.root)])
        self.assertIn("nenhum episodes.jsonl", str(cm.exception))

        # árvore com dirs, mas nenhum episodes.jsonl
        (self.root / "muse" / "gauntlet" / "20261219T100000Z").mkdir(parents=True)
        with self.assertRaises(SystemExit) as cm:
            score_cli.main(["--root", str(self.root)])
        self.assertIn("nenhum episodes.jsonl", str(cm.exception))

    def test_episodes_vazios_da_erro_claro(self):
        ep = self.root / "muse" / "gauntlet" / "20261219T100000Z" / "episodes.jsonl"
        ep.parent.mkdir(parents=True)
        ep.write_text("\n\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            score_cli.main(["--root", str(self.root)])
        self.assertIn("nenhum episode", str(cm.exception))

    def test_episode_campo_obrigatorio_ausente_da_erro_claro(self):
        row = _gauntlet("t1", "muse", solved=True, iq=1.0, wall_s=10, tokens_total=100)
        del row["wall_s"]
        _write_jsonl(self.root / "muse" / "gauntlet" / "20261219T100000Z" / "episodes.jsonl",
                     [row])
        with self.assertRaises(SystemExit) as cm:
            score_cli.main(["--root", str(self.root)])
        self.assertIn("obrigatório", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
