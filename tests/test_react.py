import unittest

from agenticbench.compact import CompactionPolicy
from agenticbench.react import react_loop


class _FakeChat:
    """Simula um modelo: primeiro turno chama bash, segundo termina com resumo."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def __call__(self, messages, tools=None, **params):
        self.calls += 1
        item = self.script[min(self.calls - 1, len(self.script) - 1)]
        if item == "tool":
            msg = {"role": "assistant", "content": None,
                   "tool_calls": [{"id": "c1", "type": "function",
                                   "function": {"name": "bash",
                                                "arguments": '{"command": "ls"}'}}]}
            usage = {"prompt_tokens": 100, "completion_tokens": 20}
        elif item == "text":
            msg = {"role": "assistant", "content": "Done. Summary here.", "tool_calls": None}
            usage = {"prompt_tokens": 150, "completion_tokens": 10}
        elif item == "noformat":
            msg = {"role": "assistant", "content": "I will look around.", "tool_calls": None}
            usage = {"prompt_tokens": 120, "completion_tokens": 12}
        else:  # error
            raise RuntimeError("transport down")
        return msg, usage


class TestReactLoop(unittest.TestCase):
    def _compaction(self):
        return CompactionPolicy(10_000, reserve=1_000, keep_recent=500)

    def test_tool_then_final(self):
        chat = _FakeChat(["tool", "text"])
        exec_log = []

        def executor(cmd):
            exec_log.append(cmd)
            return "file1\nfile2", False

        res = react_loop(chat, "m", "sys", "do it", executor, self._compaction(), max_steps=10)
        self.assertEqual(res["finish"], "final")
        self.assertEqual(exec_log, ["ls"])
        self.assertEqual(res["tokens_prompt"], 250)
        self.assertEqual(res["tokens_completion"], 30)
        self.assertEqual(len(res["compaction_events"]), 0)

    def test_nudge_then_final(self):
        # sem tool e sem FINAL => nudge; segunda vez sem tool => submit
        chat = _FakeChat(["noformat", "noformat"])
        res = react_loop(chat, "m", "sys", "do it", lambda c: ("", False),
                         self._compaction(), max_steps=10)
        self.assertEqual(res["finish"], "final")
        self.assertEqual(chat.calls, 2)

    def test_max_steps(self):
        chat = _FakeChat(["tool"])
        res = react_loop(chat, "m", "sys", "do it", lambda c: ("ok", False),
                         self._compaction(), max_steps=3)
        self.assertEqual(res["finish"], "max_steps")
        self.assertEqual(chat.calls, 3)

    def test_max_steps_zero(self):
        # max_steps=0: loop não executa — sem NameError em `step`; finish=max_steps, steps=0
        chat = _FakeChat(["tool"])
        res = react_loop(chat, "m", "sys", "do it", lambda c: ("", False),
                         self._compaction(), max_steps=0)
        self.assertEqual(res["finish"], "max_steps")
        self.assertEqual(res["steps"], 0)
        self.assertEqual(chat.calls, 0)
        self.assertEqual(res["tokens_prompt"], 0)
        self.assertEqual(res["tokens_completion"], 0)

    def test_error(self):
        chat = _FakeChat(["error"])
        res = react_loop(chat, "m", "sys", "do it", lambda c: ("", False),
                         self._compaction(), max_steps=5)
        self.assertEqual(res["finish"], "error")

    def test_done_from_executor_stops(self):
        chat = _FakeChat(["tool", "text"])
        res = react_loop(chat, "m", "sys", "do it", lambda c: ("done", True),
                         self._compaction(), max_steps=10)
        self.assertEqual(res["finish"], "final")
        self.assertEqual(chat.calls, 1)  # parou antes do segundo turno

    def test_compaction_triggers(self):
        # prompt_tokens acima do threshold (10k - 1k) => compacta
        class BigChat(_FakeChat):
            def __call__(self, messages, tools=None, **params):
                msg, usage = super().__call__(messages, tools, **params)
                usage["prompt_tokens"] = 9_500  # > 9_000 threshold
                return msg, usage

        chat = BigChat(["tool", "text"])
        comp = self._compaction()
        res = react_loop(chat, "m", "sys", "do it", lambda c: ("", False),
                         comp, max_steps=10)
        self.assertGreaterEqual(len(comp.events), 1)


if __name__ == "__main__":
    unittest.main()