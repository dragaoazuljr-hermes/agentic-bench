import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenticbench.agent import ReActAgent, _extract_bash
from agenticbench.compact import CompactionPolicy
from agenticbench.telemetry import Episode, EpisodeLog


class FakeChat:
    """Responde com comandos e, no fim, FINAL; registra uso."""

    def __init__(self, replies):
        self.replies = replies
        self.i = 0
        self.calls = []

    def __call__(self, messages, model="", **params):
        self.calls.append(len(messages))
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r


def echo_executor(cmd):
    return f"output-of: {cmd}"


class TestAgent(unittest.TestCase):
    def test_extract_bash(self):
        self.assertEqual(_extract_bash("```bash\nls\n```"), "ls")
        self.assertIsNone(_extract_bash("pronto, FINAL"))
        self.assertEqual(_extract_bash("```\ncd /app\n```"), "cd /app")

    def test_loop_reaches_final(self):
        chat = FakeChat([("```bash\nls\n```", {"prompt_tokens": 100, "completion_tokens": 20}),
                         ("```bash\npwd\n```", {"prompt_tokens": 150, "completion_tokens": 20}),
                         ("FINAL", {"prompt_tokens": 200, "completion_tokens": 5})])
        agent = ReActAgent(chat, echo_executor, CompactionPolicy(ctx_limit=100000),
                           max_steps=10, model="x")
        res = agent.run("faça X")
        self.assertEqual(res.finish, "final")
        self.assertEqual(res.turns, 3)
        self.assertEqual(res.tokens_prompt, 450)
        self.assertEqual(res.tokens_completion, 45)

    def test_max_steps(self):
        chat = FakeChat([("```bash\nls\n```", {"prompt_tokens": 10, "completion_tokens": 5})])
        agent = ReActAgent(chat, echo_executor, CompactionPolicy(ctx_limit=100000),
                           max_steps=3, model="x")
        res = agent.run("loop infinito")
        self.assertEqual(res.finish, "max_steps")
        self.assertEqual(res.turns, 3)

    def test_compaction_triggers_mid_run(self):
        # ctx minúsculo: 1000 - reserve 32k? usar reserve pequeno via política custom
        pol = CompactionPolicy(ctx_limit=2000, reserve=500)
        replies = [("```bash\nls\n```", {"prompt_tokens": 1600, "completion_tokens": 10})] * 3 + \
                  [("FINAL", {"prompt_tokens": 1600, "completion_tokens": 5})]
        chat = FakeChat(replies)
        agent = ReActAgent(chat, echo_executor, pol, max_steps=10, model="x")
        res = agent.run("task")
        self.assertEqual(res.finish, "final")
        self.assertGreater(res.compactions, 0)
        self.assertEqual(len(pol.events), res.compactions)

    def test_error_finish(self):
        def boom(*a, **k):
            raise ConnectionError("endpoint caiu")
        agent = ReActAgent(boom, echo_executor, CompactionPolicy(ctx_limit=100000),
                           max_steps=5, model="x")
        res = agent.run("task")
        self.assertEqual(res.finish, "error")


class TestTelemetry(unittest.TestCase):
    def test_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = EpisodeLog(Path(d) / "ep.jsonl")
            ep = Episode(bench="gauntlet", model="muse", task_id="t1", solved=True,
                         finish="resolved", wall_s=12.5, turns=4,
                         tokens_prompt=100, tokens_completion=50, compactions=1)
            log.add(ep)
            back = log.read()
            self.assertEqual(len(back), 1)
            self.assertEqual(back[0].tokens_total, 150)
            self.assertEqual(back[0].task_id, "t1")


if __name__ == "__main__":
    unittest.main()