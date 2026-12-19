import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenticbench.compact import CompactionPolicy, estimate_tokens


def msgs(n, size=1000):
    out = [{"role": "system", "content": "sys"}]
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        out.append({"role": role, "content": f"msg-{i} " + "x" * size})
    return out


class TestCompaction(unittest.TestCase):
    def test_no_compaction_below_threshold(self):
        p = CompactionPolicy(ctx_limit=100_000, reserve=32_000)
        self.assertFalse(p.needs_compaction(60_000))
        self.assertTrue(p.needs_compaction(70_000))  # > 100k-32k=68k

    def test_summary_mode(self):
        calls = []

        def summarizer(text):
            calls.append(text)
            return "RESUMO: objetivo X, arquivo Y, decisão Z."

        p = CompactionPolicy(ctx_limit=100_000, reserve=32_000, keep_recent=5_000,
                             summarizer=summarizer)
        m = msgs(40, size=9000)
        before = sum(estimate_tokens(x["content"]) for x in m)
        self.assertGreater(before, p.trigger_threshold)
        out = p.compact(m, before, step=7)
        self.assertEqual(len(calls), 1)
        self.assertIn("[Resumo do contexto anterior]", out[1]["content"])
        self.assertEqual(out[0]["role"], "system")  # system preservado
        self.assertEqual(p.events[0].mode, "summary")
        self.assertEqual(p.events[0].step, 7)
        after = sum(estimate_tokens(x["content"]) for x in out)
        self.assertLessEqual(after, p.trigger_threshold)

    def test_truncation_fallback_when_summarizer_fails(self):
        def bad_summarizer(text):
            raise RuntimeError("modelo fora do ar")

        p = CompactionPolicy(ctx_limit=100_000, reserve=32_000, keep_recent=5_000,
                             summarizer=bad_summarizer)
        out = p.compact(msgs(40, size=9000), 200_000, step=3)
        self.assertEqual(p.events[0].mode, "truncation")
        self.assertEqual(out[0]["role"], "system")
        after = sum(estimate_tokens(x["content"]) for x in out)
        self.assertLessEqual(after, p.trigger_threshold)

    def test_truncation_when_no_summarizer(self):
        p = CompactionPolicy(ctx_limit=100_000, reserve=32_000)
        out = p.compact(msgs(40, size=9000), 200_000, step=1)
        self.assertEqual(p.events[0].mode, "truncation")
        self.assertLessEqual(sum(estimate_tokens(x["content"]) for x in out),
                             p.trigger_threshold)

    def test_keep_recent_preserved(self):
        p = CompactionPolicy(ctx_limit=100_000, reserve=32_000, keep_recent=10_000,
                             summarizer=lambda t: "resumo")
        m = msgs(40, size=9000)
        out = p.compact(m, 200_000, step=1)
        # as mensagens mais recentes devem estar intactas ao fim
        self.assertEqual(out[-1]["content"], m[-1]["content"])


if __name__ == "__main__":
    unittest.main()