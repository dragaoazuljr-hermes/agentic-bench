"""Issue #4: to_episodes() casava compactações por índice posicional em _INSTANCES.

Quebrava com --attempts>1 (várias rows por task) e specs mistas (oracle/noop não
passam pela factory, deslocando todos os índices; rows saem em ordem de conclusão,
não de criação). O mapeamento agora é pela identidade estável do episódio
(episode_id = `<instance_id>__<policy-slug>__<attempt>`), gravada em run() a
partir do env do harness (trajectory_path). Tests com fakes: sem rede, sem gauntlet.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# O script não é pacote; carrega direto do arquivo (o import do gauntlet dentro dele
# é tolerante — gp=None aqui, o que só tira a base ABC, irrelevante p/ estes tests).
_SCRIPT = ROOT / "scripts" / "run_gauntlet_policy.py"
_spec = importlib.util.spec_from_file_location("run_gauntlet_policy", _SCRIPT)
rgp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rgp)


class FakeTask:
    def __init__(self, instance_id: str) -> None:
        self.instance_id = instance_id


class FakeEnv:
    """SWEEnv mínimo: só o que o policy usa para identidade/registro."""

    max_steps = 5

    def __init__(self, instance_id: str, trajectory_path: str | Path | None = None) -> None:
        self.task = FakeTask(instance_id)
        self.trajectory_path = Path(trajectory_path) if trajectory_path is not None else None

    def reset(self):
        return "obs", {"instance_id": self.task.instance_id}

    def step(self, action):
        return "out", 0.0, True, False, {}


def make_policy() -> "rgp.OpenAIChatPolicy":
    return rgp._factory("http://endpoint.invalid/v1", "m", 262_144, {})()


def row(instance_id: str, policy: str, attempt: int, *, resolved: bool = False,
        error: str | None = None, tokens: int = 100, seconds: float = 1.0) -> dict:
    """Uma row de results.jsonl no formato EpisodeResult do harness."""
    return {
        "format": "gauntlet.harness.episode/v1",
        "episode_id": f"{instance_id}__{policy}__{attempt}",
        "instance_id": instance_id,
        "policy": policy,
        "attempt": attempt,
        "reward": 1.0 if resolved else 0.0,
        "grade": {"resolved": resolved},
        "seconds": seconds,
        "usage": {"input_tokens": tokens, "output_tokens": 0},
        "truncated": False,
        "error": error,
    }


class RegistryCase(unittest.TestCase):
    """Isola o registry global _INSTANCES entre tests."""

    def setUp(self) -> None:
        self._saved = dict(rgp._INSTANCES)
        rgp._INSTANCES.clear()

    def tearDown(self) -> None:
        rgp._INSTANCES.clear()
        rgp._INSTANCES.update(self._saved)

    def register(self, instance_id: str, attempt: int, n_events: int) -> "rgp.OpenAIChatPolicy":
        """Instância real da factory + identidade registrada via fake env."""
        p = make_policy()
        env = FakeEnv(instance_id,
                      trajectory_path=f"/tmp/x/trajectories/{instance_id}__openai-chat__{attempt}.jsonl")
        p._register_episode(env)
        p.compaction.events.extend(object() for _ in range(n_events))
        return p

    def convert(self, rows: list[dict]) -> list[dict]:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            results = td / "results.jsonl"
            results.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            out = td / "out"
            out.mkdir()
            ep = rgp.to_episodes(results, out, "chrizzn")
            return [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]


class TestAttempts(RegistryCase):
    def test_attempts_two_maps_compactions_by_episode_key(self):
        # 2 tasks × 2 attempts; rows em ordem de conclusão (≠ ordem de criação).
        # O índice posicional gravaria as contagens trocadas; episode_id não.
        self.register("t1", 0, 2)
        self.register("t1", 1, 5)
        self.register("t2", 0, 0)
        self.register("t2", 1, 3)
        rows = [
            row("t2", "openai-chat", 1),
            row("t1", "openai-chat", 0),
            row("t2", "openai-chat", 0),
            row("t1", "openai-chat", 1),
        ]
        by_id = {e["episode_id"]: e for e in self.convert(rows)}
        self.assertEqual(by_id["t1__openai-chat__0"]["compactions"], 2)
        self.assertEqual(by_id["t1__openai-chat__1"]["compactions"], 5)
        self.assertEqual(by_id["t2__openai-chat__0"]["compactions"], 0)
        self.assertEqual(by_id["t2__openai-chat__1"]["compactions"], 3)
        self.assertEqual(by_id["t1__openai-chat__1"]["task_id"], "t1")
        self.assertEqual(by_id["t2__openai-chat__1"]["tokens_total"], 100)


class TestMixedPolicies(RegistryCase):
    def test_oracle_and_noop_rows_do_not_shift_openai_chat(self):
        # oracle/noop não passam pela factory: rows delas precisam dar 0 sem
        # deslocar as contagens das rows openai-chat.
        self.register("t1", 0, 4)
        self.register("t2", 0, 1)
        rows = [
            row("t1", "oracle", 0),
            row("t1", "openai-chat", 0),
            row("t1", "noop", 0),
            row("t2", "openai-chat", 0),
            row("t2", "oracle", 0),
        ]
        got = {e["episode_id"]: e["compactions"] for e in self.convert(rows)}
        self.assertEqual(got, {
            "t1__oracle__0": 0,
            "t1__openai-chat__0": 4,
            "t1__noop__0": 0,
            "t2__openai-chat__0": 1,
            "t2__oracle__0": 0,
        })

    def test_unmapped_openai_chat_row_fails_loud(self):
        # registry vazio (ex.: rows de outra execução / resume) => erro alto, não 0 silencioso
        with self.assertRaises(SystemExit):
            self.convert([row("t9", "openai-chat", 0)])

    def test_openai_chat_error_row_without_instance_is_zero(self):
        # env não construiu => run() nunca registrou; a própria row carrega o erro
        eps = self.convert([row("t9", "openai-chat", 0, error="RuntimeError: boom")])
        self.assertEqual(eps[0]["compactions"], 0)
        self.assertEqual(eps[0]["finish"], "error")


class TestEpisodeIdentity(RegistryCase):
    def test_key_from_trajectory_path(self):
        p = make_policy()
        env = FakeEnv("t1", trajectory_path="/tmp/x/trajectories/t1__openai-chat__0.jsonl")
        key = p._register_episode(env)
        self.assertEqual(key, "t1__openai-chat__0")
        self.assertIs(rgp._INSTANCES[key], p)
        self.assertEqual(p.episode_key, key)

    def test_fallback_to_instance_id_without_trajectory(self):
        p = make_policy()
        self.assertEqual(p._register_episode(FakeEnv("t1", trajectory_path=None)), "t1")

    def test_duplicate_key_fails_loud(self):
        # sem trajectory_path, --attempts>1 colidiria em instance_id => SystemExit
        p1, p2 = make_policy(), make_policy()
        env = FakeEnv("t1", trajectory_path=None)
        p1._register_episode(env)
        with self.assertRaises(SystemExit):
            p2._register_episode(env)

    def test_env_without_identity_fails_loud(self):
        class Bare:  # nem task nem trajectory_path
            pass

        with self.assertRaises(SystemExit):
            make_policy()._register_episode(Bare())

    def test_run_registers_identity(self):
        p = make_policy()
        p._log = lambda role, content: None  # base Policy ausente quando gauntlet não está instalado
        env = FakeEnv("t1", trajectory_path="/tmp/x/trajectories/t1__openai-chat__0.jsonl")
        real_loop = rgp.react_loop
        try:
            rgp.react_loop = lambda *a, **k: {"messages": [], "tokens_prompt": 0, "tokens_completion": 0}
            p.run(env)
        finally:
            rgp.react_loop = real_loop
        self.assertIs(rgp._INSTANCES.get("t1__openai-chat__0"), p)
        self.assertEqual(p.episode_key, "t1__openai-chat__0")


if __name__ == "__main__":
    unittest.main()