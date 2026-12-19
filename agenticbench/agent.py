"""Agente ReAct mínimo (bash-only, estilo mini-swe-agent) com compactação plugável.

Transporte desacoplado: recebe um callable ``chat(messages, **params) -> (content, usage)``
que fala com qualquer endpoint OpenAI-compatible. Executor também injetável
(subprocess local para dev; ``docker exec`` para tasks).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .compact import CompactionPolicy
from .telemetry import Episode

ChatFn = Callable[..., tuple[str, dict]]
ExecutorFn = Callable[[str], str]

SYSTEM_PROMPT = (
    "You are an autonomous software engineering agent. You solve the given task by "
    "running bash commands. Reply with exactly one command per turn, wrapped in "
    "```bash ... ``` blocks, or the single token FINAL when the task is complete. "
    "Be efficient: fewer commands, fewer tokens."
)


@dataclass
class RunResult:
    content_final: str
    turns: int
    wall_s: float
    tokens_prompt: int
    tokens_completion: int
    finish: str  # final | max_steps | error
    compactions: int = 0
    error: str | None = None


class ReActAgent:
    def __init__(
        self,
        chat: ChatFn,
        executor: ExecutorFn,
        compaction: CompactionPolicy,
        max_steps: int = 60,
        model: str = "",
        request_params: dict | None = None,
    ) -> None:
        self.chat = chat
        self.executor = executor
        self.compaction = compaction
        self.max_steps = max_steps
        self.model = model
        self.request_params = request_params or {}

    def run(self, instruction: str) -> RunResult:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        t0 = time.time()
        tp = tc = 0
        last_prompt_tokens = 0
        for step in range(1, self.max_steps + 1):
            # compactação antes de cada chamada: usa o prompt_tokens da resposta
            # ANTERIOR como proxy do tamanho do próximo prompt (contexto atual)
            if step > 1 and self.compaction.needs_compaction(last_prompt_tokens):
                messages = self.compaction.compact(messages, last_prompt_tokens, step)

            try:
                content, usage = self.chat(messages, model=self.model, **self.request_params)
            except Exception as e:  # infra/transporte
                return RunResult("", step, time.time() - t0, tp, tc, "error",
                                 len(self.compaction.events), repr(e))
            tp += usage.get("prompt_tokens", 0)
            tc += usage.get("completion_tokens", 0)
            last_prompt_tokens = usage.get("prompt_tokens", 0)

            cmd = _extract_bash(content)
            if cmd is None:
                return RunResult(content, step, time.time() - t0, tp, tc, "final",
                                 len(self.compaction.events))
            obs = ""
            try:
                obs = self.executor(cmd)
            except Exception as e:
                obs = f"COMMAND_ERROR: {e!r}"
            obs = obs[-12000:]  # teto por observação
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": f"```\n{obs}\n```"})
        return RunResult("", self.max_steps, time.time() - t0, tp, tc, "max_steps",
                         len(self.compaction.events))


def _extract_bash(content: str) -> str | None:
    """Retorna o comando se a resposta contém um bloco ```bash; None se FINAL."""
    if content is None:
        return None
    if "FINAL" in content and "```" not in content:
        return None
    start = content.find("```bash")
    if start == -1:
        start = content.find("```")
        if start == -1:
            return None
        start += 3
    else:
        start += len("```bash")
    end = content.find("```", start)
    if end == -1:
        return None
    return content[start:end].strip()


def openai_chat_fn(base_url: str, api_key: str = "EMPTY", timeout: int = 600):
    """Constrói o chat fn sobre urllib (sem dependências) — endpoint OpenAI-compatible."""
    import json
    import urllib.request

    def chat(messages, model, **params):
        body = {"model": model, "messages": messages, "temperature": 0}
        body.update(params)
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        content = d["choices"][0]["message"].get("content") or ""
        usage = d.get("usage", {})
        return content, {"prompt_tokens": usage.get("prompt_tokens", 0),
                         "completion_tokens": usage.get("completion_tokens", 0)}

    return chat


def docker_executor(container: str) -> ExecutorFn:
    import subprocess
    import shlex

    def run(cmd: str) -> str:
        p = subprocess.run(
            ["docker", "exec", container, "bash", "-lc", cmd],
            capture_output=True, text=True, timeout=300,
        )
        return (p.stdout + ("\n" + p.stderr if p.stderr else ""))[-16000:]

    return run