"""Sumarização via modelo na compactação (issue #3).

Constrói o summarizer a partir de um chat falso — mesmo formato de
``chat_tools_fn`` (retorna ``(message_dict, usage)``) e mesmo padrão dos
runners (``run_deepsw.py`` / ``OpenAIChatPolicy.summarizer`` em
``run_gauntlet_policy.py``: conta tokens, envia ``[{"role": "user", ...}]``,
devolve ``(content, usage)``) — e verifica:

- modo "summary" escolhido quando o summarizer responde (não só truncamento);
- system preservado como checkpoint único; intervalo retido sem system duplicado;
- fallback para truncamento determinístico quando o summarizer falha;
- tokens de prompt/completion da sumarização contados (episódio + evento).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenticbench.compact import SUMMARY_PROMPT, CompactionPolicy, estimate_tokens


class FakeChat:
    """Chat OpenAI-compatible falso: ``chat(messages, **params) -> (msg, usage)``."""

    def __init__(self, content="RESUMO: objetivo A, feito B.", usage=None, error=None):
        self.content = content
        self.usage = usage if usage is not None else {"prompt_tokens": 0,
                                                      "completion_tokens": 0}
        self.error = error
        self.calls: list[tuple[list, dict]] = []  # (messages, params) recebidos

    def __call__(self, messages, tools=None, **params):
        self.calls.append((messages, params))
        if self.error is not None:
            raise self.error
        return {"role": "assistant", "content": self.content}, self.usage


def build_summarizer(chat, model="fake-model", extra_params=None):
    """Summarizer no padrão dos runners: conta tokens do episódio e devolve (content, usage)."""
    tokens = {"prompt": 0, "completion": 0}

    def summarizer(text):
        msg, usage = chat([{"role": "user", "content": text}],
                          model=model, **(extra_params or {}))
        tokens["prompt"] += usage.get("prompt_tokens", 0)
        tokens["completion"] += usage.get("completion_tokens", 0)
        return (msg.get("content") or ""), usage

    return summarizer, tokens


def big_history(n=40, size=9000):
    """Histórico que estoura o threshold (100k - 32k = 68k tokens)."""
    out = [{"role": "system", "content": "sys-prompt"}]
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        out.append({"role": role, "content": f"msg-{i} " + "x" * size})
    return out


class TestCompactionSummary(unittest.TestCase):
    def _policy(self, summarizer, keep_recent=5_000):
        return CompactionPolicy(ctx_limit=100_000, reserve=32_000,
                                keep_recent=keep_recent, summarizer=summarizer)

    # ---- summary mode escolhido ------------------------------------------------

    def test_summary_mode_chosen(self):
        chat = FakeChat(content="RESUMO: denso.")
        summarizer, _ = build_summarizer(chat)
        p = self._policy(summarizer)
        m = big_history()
        before = sum(estimate_tokens(x["content"]) for x in m)
        out = p.compact(m, before, step=5)

        self.assertEqual(len(chat.calls), 1)
        # o summarizer manda um único turno user com SUMMARY_PROMPT + transcrição
        sent_msgs, sent_params = chat.calls[0]
        self.assertEqual(sent_msgs[0]["role"], "user")
        self.assertTrue(sent_msgs[0]["content"].startswith(SUMMARY_PROMPT))
        self.assertIn("[user] msg-0", sent_msgs[0]["content"])
        self.assertEqual(sent_params, {"model": "fake-model"})
        self.assertEqual(p.events[0].mode, "summary")
        self.assertEqual(p.events[0].step, 5)
        self.assertIn("[Resumo do contexto anterior]", out[1]["content"])
        self.assertIn("RESUMO: denso.", out[1]["content"])
        # histórico recente preservado intacto ao fim
        self.assertEqual(out[-1]["content"], m[-1]["content"])
        after = sum(estimate_tokens(x["content"]) for x in out)
        self.assertLessEqual(after, p.trigger_threshold)

    def test_extra_params_forwarded_to_chat(self):
        chat = FakeChat()
        summarizer, _ = build_summarizer(chat, model="m2",
                                         extra_params={"reasoning_effort": "medium"})
        p = self._policy(summarizer)
        p.compact(big_history(), 200_000, step=1)
        self.assertEqual(chat.calls[0][1],
                         {"model": "m2", "reasoning_effort": "medium"})

    # ---- system como checkpoint único ------------------------------------------

    def test_system_checkpoint_preserved_once(self):
        chat = FakeChat()
        summarizer, _ = build_summarizer(chat)
        p = self._policy(summarizer)
        out = p.compact(big_history(), 200_000, step=2)
        # checkpoint original exatamente uma vez, na cabeça
        self.assertEqual(out[0], {"role": "system", "content": "sys-prompt"})
        self.assertEqual(sum(1 for m in out if m.get("content") == "sys-prompt"), 1)
        # após checkpoint+resumo, nenhuma outra mensagem system no intervalo retido
        self.assertFalse(any(m.get("role") == "system" for m in out[2:]))

    def test_system_message_in_kept_range_dropped(self):
        # system-patch cai dentro do intervalo retido (<= keep_recent do fim) e
        # não pode duplicar o checkpoint no contexto compactado
        chat = FakeChat(content="RESUMO 2.")
        summarizer, _ = build_summarizer(chat)
        p = self._policy(summarizer, keep_recent=5_000)
        messages = [
            {"role": "system", "content": "sys-prompt"},
            {"role": "user", "content": "a" * 10_000},        # ~3000 tok -> old
            {"role": "assistant", "content": "b" * 10_000},   # ~3000 tok -> retido
            {"role": "system", "content": "system-patch"},    # system no meio
            {"role": "user", "content": "c" * 300},
            {"role": "assistant", "content": "d" * 300},
        ]
        out = p.compact(messages, 200_000, step=1)
        self.assertEqual(p.events[0].mode, "summary")
        self.assertEqual(out[0]["content"], "sys-prompt")
        self.assertFalse(any(m.get("role") == "system" for m in out[2:]))
        self.assertNotIn("system-patch", [m.get("content") for m in out])
        # não-system do intervalo retido continuam
        kept = [m["content"] for m in out[2:]]
        self.assertEqual(kept, ["b" * 10_000, "c" * 300, "d" * 300])

    def test_no_leading_system_produces_no_none(self):
        # sem system em messages[0]: checkpoint ausente não pode virar None na lista
        chat = FakeChat()
        summarizer, _ = build_summarizer(chat)
        p = self._policy(summarizer)
        m = [{"role": "user" if i % 2 == 0 else "assistant",
              "content": f"u{i} " + "x" * 9000} for i in range(30)]
        out = p.compact(m, 200_000, step=1)
        self.assertTrue(all(isinstance(x, dict) for x in out))
        self.assertEqual(p.events[0].mode, "summary")
        self.assertIn("[Resumo do contexto anterior]", out[0]["content"])

    def test_second_compaction_refolds_previous_summary(self):
        # segunda compactação: o resumo anterior (system no corpo) vai para old e
        # é re-sumarizado; checkpoint original continua uma única vez
        chat = FakeChat(content="RESUMO 1.")
        summarizer, _ = build_summarizer(chat)
        p = self._policy(summarizer)
        first = p.compact(big_history(), 200_000, step=2)
        self.assertEqual(p.events[0].mode, "summary")
        chat.content = "RESUMO 2."
        second = p.compact(first, 200_000, step=9)
        self.assertEqual(p.events[1].mode, "summary")
        # o texto do resumo anterior foi enviado de novo ao modelo (fold)
        self.assertIn("RESUMO 1.", chat.calls[1][0][0]["content"])
        self.assertEqual(second[0]["content"], "sys-prompt")
        self.assertEqual(sum(1 for m in second if m.get("content") == "sys-prompt"), 1)

    # ---- fallback para truncamento ----------------------------------------------

    def test_fallback_to_truncation_on_summarizer_failure(self):
        chat = FakeChat(error=RuntimeError("modelo fora do ar"))
        summarizer, tokens = build_summarizer(chat)
        p = self._policy(summarizer)
        out = p.compact(big_history(), 200_000, step=3)
        self.assertEqual(p.events[0].mode, "truncation")
        self.assertEqual(out[0]["content"], "sys-prompt")
        after = sum(estimate_tokens(str(m.get("content") or "")) for m in out)
        self.assertLessEqual(after, p.trigger_threshold)
        # chamada falhou antes do usage: nada contado
        self.assertEqual(tokens, {"prompt": 0, "completion": 0})
        self.assertIsNone(p.events[0].summary_tokens)

    def test_empty_summary_falls_back_to_truncation(self):
        chat = FakeChat(content="   ")
        summarizer, _ = build_summarizer(chat)
        p = self._policy(summarizer)
        out = p.compact(big_history(), 200_000, step=1)
        self.assertEqual(p.events[0].mode, "truncation")
        self.assertEqual(out[0]["content"], "sys-prompt")
        after = sum(estimate_tokens(str(m.get("content") or "")) for m in out)
        self.assertLessEqual(after, p.trigger_threshold)

    # ---- contagem de tokens ------------------------------------------------------

    def test_summary_tokens_counted_into_episode_and_event(self):
        chat = FakeChat(content="RESUMO denso.",
                        usage={"prompt_tokens": 1200, "completion_tokens": 340})
        summarizer, tokens = build_summarizer(chat)
        p = self._policy(summarizer)
        p.compact(big_history(), 200_000, step=4)
        # contador do episódio (padrão dos runners): prompt+completion da sumarização
        self.assertEqual(tokens, {"prompt": 1200, "completion": 340})
        # evento registra os tokens gastos na sumarização
        self.assertEqual(p.events[0].mode, "summary")
        self.assertEqual(p.events[0].summary_tokens, 1540)
        self.assertEqual(p.events[0].to_dict()["summary_tokens"], 1540)

    def test_tokens_accumulate_across_compactions(self):
        chat = FakeChat(usage={"prompt_tokens": 100, "completion_tokens": 50})
        summarizer, tokens = build_summarizer(chat)
        p = self._policy(summarizer)
        p.compact(big_history(), 200_000, step=1)
        p.compact(big_history(), 200_000, step=2)
        self.assertEqual(tokens, {"prompt": 200, "completion": 100})
        self.assertEqual([e.summary_tokens for e in p.events], [150, 150])

    def test_plain_str_summarizer_backward_compatible(self):
        # contrato legado (Callable[[str], str], sem usage): continua funcionando
        p = CompactionPolicy(ctx_limit=100_000, reserve=32_000, keep_recent=5_000,
                             summarizer=lambda text: "RESUMO antigo.")
        out = p.compact(big_history(), 200_000, step=1)
        self.assertEqual(p.events[0].mode, "summary")
        self.assertIsNone(p.events[0].summary_tokens)
        self.assertIn("RESUMO antigo.", out[1]["content"])
        # to_dict continua serializável e com a chave nova
        d = p.events[0].to_dict()
        self.assertEqual(d["mode"], "summary")
        self.assertIsNone(d["summary_tokens"])


if __name__ == "__main__":
    unittest.main()
