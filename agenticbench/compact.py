"""Regra de compactação de contexto estilo pi.

Reserva uma janela fixa (default 32k tokens) para a compactação em si + resposta
final. Quando o prompt excede ``ctx_limit - reserve``, o histórico antigo é
sumarizado pelo próprio modelo (``summarizer``) e substituído por um único turno;
fallback determinístico: remoção das mensagens não-system mais antigas.

Semântica pi-style (issue #3): a mensagem system inicial é o checkpoint único;
o resumo substitui o histórico antigo e mensagens system dentro do intervalo
retido são descartadas em favor do checkpoint (nunca duplicadas).

O ``summarizer`` é ``Callable[[str], str]`` ou ``Callable[[str], tuple[str, dict]]``
— na forma tuple, o dict de usage (``prompt_tokens``/``completion_tokens``) é
registrado em :attr:`CompactionEvent.summary_tokens` (tokens gastos na
sumarização). Cada compactação vira um :class:`CompactionEvent` na telemetria.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

# Contratos aceitos para ``summarizer``: texto puro (legado) ou (texto, usage).
SummarizerResult = Union[str, tuple[str, dict]]

DEFAULT_RESERVE = 32_000
DEFAULT_KEEP_RECENT = 32_000

# Estimativa grosseira de tokens quando não há contagem exata (usar sempre que
# o endpoint reportar usage.prompt_tokens).
TOKENS_PER_CHAR = 0.30  # ~3.3 chars/token para código+inglês


def estimate_tokens(text: str) -> int:
    return int(len(text) * TOKENS_PER_CHAR)


@dataclass
class CompactionEvent:
    step: int
    prompt_tokens_before: int
    prompt_tokens_after: int
    mode: str  # "summary" | "truncation"
    ts: float = field(default_factory=time.time)
    # Tokens gastos na chamada de sumarização (prompt+completion), quando o
    # summarizer reporta usage; None se não houve tentativa com usage reportado.
    summary_tokens: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "prompt_tokens_before": self.prompt_tokens_before,
            "prompt_tokens_after": self.prompt_tokens_after,
            "mode": self.mode,
            "ts": self.ts,
            "summary_tokens": self.summary_tokens,
        }


SUMMARY_PROMPT = (
    "Resuma esta transcrição de um agente de engenharia de software preservando, "
    "nesta ordem: (1) objetivo da task, (2) arquivos criados/editados e o que foi "
    "feito em cada um, (3) decisões técnicas tomadas e por quê, (4) comandos que "
    "funcionaram (build/test) e suas saídas relevantes, (5) estado atual e próximo "
    "passo. Seja denso, sem inventar nada.\n\n--- TRANSCRIÇÃO ---\n"
)


class CompactionPolicy:
    def __init__(
        self,
        ctx_limit: int,
        reserve: int = DEFAULT_RESERVE,
        keep_recent: int = DEFAULT_KEEP_RECENT,
        summarizer: Optional[Callable[[str], SummarizerResult]] = None,
    ) -> None:
        if reserve <= 0:
            raise ValueError("reserve must be > 0")
        self.ctx_limit = ctx_limit
        self.reserve = reserve
        self.keep_recent = keep_recent
        self.summarizer = summarizer
        self.events: list[CompactionEvent] = []

    @property
    def trigger_threshold(self) -> int:
        return self.ctx_limit - self.reserve

    def needs_compaction(self, prompt_tokens: int) -> bool:
        return prompt_tokens > self.trigger_threshold

    def _message_tokens(self, msg: dict) -> int:
        content = msg.get("content") or ""
        if isinstance(content, list):  # multimodal parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return estimate_tokens(str(content)) + 4  # overhead por mensagem

    def compact(self, messages: list[dict], prompt_tokens: int, step: int) -> list[dict]:
        """Retorna nova lista de mensagens cabendo em ctx_limit - reserve.

        O checkpoint system (mensagens[0], quando system) é preservado uma única
        vez; mensagens system dentro do intervalo retido são descartadas em favor
        do checkpoint (pi-style), para não duplicar prompt de sistema no contexto.
        """
        system: Optional[dict] = None
        body = messages
        if messages and messages[0].get("role") == "system":
            system, body = messages[0], messages[1:]

        # tokens gastos na sumarização, quando o summarizer reporta usage
        summary_tokens: Optional[int] = None

        # 1) tenta sumarização do histórico antigo
        if self.summarizer is not None and body:
            split = self._recent_split(body)
            old, recent = body[:split], body[split:]
            if old:
                try:
                    result = self.summarizer(SUMMARY_PROMPT + _render(old))
                    usage = None
                    if isinstance(result, tuple) and len(result) == 2:
                        summary, usage = result
                    else:
                        summary = result
                    if isinstance(usage, dict):
                        summary_tokens = (int(usage.get("prompt_tokens") or 0)
                                          + int(usage.get("completion_tokens") or 0))
                    # intervalo retido sem system: o checkpoint já o cobre
                    recent = [m for m in recent if m.get("role") != "system"]
                    if summary and summary.strip():
                        compacted = ([system] if system else []) + [
                            {"role": "system",
                             "content": "[Resumo do contexto anterior]\n" + summary.strip()},
                        ] + recent
                        after = sum(self._message_tokens(m) for m in compacted)
                        if after <= self.trigger_threshold:
                            self.events.append(
                                CompactionEvent(step, prompt_tokens, after, "summary",
                                                summary_tokens=summary_tokens)
                            )
                            return compacted
                except Exception:
                    pass  # fallback abaixo

        # 2) fallback determinístico: remove mensagens não-system mais antigas
        #    (system no corpo também sai: ficaria duplicado com o checkpoint)
        out = [m for m in body if m.get("role") != "system"]
        while out and sum(self._message_tokens(m) for m in ([system] if system else []) + out) > self.trigger_threshold:
            out.pop(0)
        compacted = ([system] if system else []) + out
        after = sum(self._message_tokens(m) for m in compacted)
        self.events.append(CompactionEvent(step, prompt_tokens, after, "truncation",
                                           summary_tokens=summary_tokens))
        return compacted

    def _recent_split(self, body: list[dict]) -> int:
        """Índice a partir do qual as mensagens mais recentes somam <= keep_recent."""
        total = 0
        split = len(body)
        for i in range(len(body) - 1, -1, -1):
            total += self._message_tokens(body[i])
            if total > self.keep_recent:
                split = i + 1
                break
        return split


def _render(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "?")
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"[{role}] {content}")
    return "\n\n".join(parts)