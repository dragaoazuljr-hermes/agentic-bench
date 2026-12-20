"""Loop ReAct compartilhado (tool-calling nativo) para os harnesses do bench.

Usado pelo gauntlet (executor = SWEEnv.step) e pelo DeepSWE (executor = docker exec).
Transporte OpenAI-compatible via urllib (sem dependências). Compactação pi-style
plugável via CompactionPolicy.

Contrato do executor: ``executor(command: str) -> tuple[str, bool]`` —
observação (str) e done (True encerra o episódio: step limit, terminação do env, etc.).
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Callable

from .compact import CompactionPolicy

SYSTEM_DEFAULT = (
    "You're a careful software engineer. You work in a repository checkout using the bash tool. "
    "Edit files through bash: heredoc for new files, `patch -p1` or `git apply` for diffs, "
    "`sed`/`python -c` for small changes. Run relevant tests as you go. When — and only when — "
    "the change is complete and verified, stop calling tools and write a two or three sentence "
    "summary; that submits your work. Never submit before editing code."
)

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": ("Run a single bash command in the repository checkout. Use it for "
                        "investigation (ls/grep/cat/git), editing (heredoc/patch/sed/python) and "
                        "tests."),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "the command to run"}},
            "required": ["command"],
        },
    },
}

NUDGE = ("Use the bash tool to run the next command. When the task is complete, call no tool "
         "and write a short summary instead.")

ExecutorFn = Callable[[str], tuple[str, bool]]


def chat_tools_fn(base_url: str, api_key: str = "EMPTY", timeout: int = 900):
    """Chat fn sobre urllib com tool-calling: retorna (message_dict, usage)."""

    def chat(messages, tools=None, **params):
        body = {"model": "", "messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(params)
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        msg = d["choices"][0]["message"]
        usage = d.get("usage", {})
        return msg, {"prompt_tokens": usage.get("prompt_tokens", 0),
                     "completion_tokens": usage.get("completion_tokens", 0)}

    return chat


def react_loop(
    chat: Callable,
    model: str,
    system: str,
    instruction: str,
    executor: ExecutorFn,
    compaction: CompactionPolicy,
    max_steps: int = 60,
    tools: list | None = None,
    extra_params: dict | None = None,
    deadline_s: float | None = None,
    debug: bool = False,
) -> dict:
    """Roda o loop ReAct. Retorna dict com messages, tokens, compaction events, finish.

    finish: "final" (parou de chamar tools), "max_steps", "timeout", "error".
    """
    tools = tools if tools is not None else [BASH_TOOL]
    extra_params = extra_params or {}
    t0 = time.time()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]
    tokens_prompt = tokens_completion = 0
    last_prompt_tokens = 0
    no_tool_streak = 0
    # tools_used conta TURNOS em que o modelo emitiu tool_calls — não o número de
    # chamadas individuais (um turno com N tool_calls incrementa uma única vez).
    # É este contador que decide submit ("já usou ferramenta") vs nudge de formato
    # quando o modelo responde sem tool_calls. Comportamento inalterado.
    tools_used = 0
    finish = "max_steps"
    step = 0  # guard p/ max_steps=0: o loop não executa; retorna steps=0 (sem NameError)
    for step in range(1, max_steps + 1):
        if deadline_s is not None and time.time() - t0 > deadline_s:
            finish = "timeout"
            break
        if step > 1 and compaction.needs_compaction(last_prompt_tokens):
            messages = compaction.compact(messages, last_prompt_tokens, step)
        try:
            msg, usage = chat(messages, tools=tools, model=model, **extra_params)
        except Exception as e:
            messages.append({"role": "assistant", "content": f"[transport error: {e!r}]"})
            finish = "error"
            break
        tokens_prompt += usage.get("prompt_tokens", 0)
        tokens_completion += usage.get("completion_tokens", 0)
        last_prompt_tokens = usage.get("prompt_tokens", 0)
        if debug:
            print(f"[react-debug step {step}] tools="
                  f"{[tc['function']['name'] for tc in msg.get('tool_calls') or []]} "
                  f"content={str(msg.get('content'))[:120]!r}", flush=True)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            content = msg.get("content") or ""
            # sem tool: depois de usar ferramenta (ou FINAL explícito, ou nudge já usado)
            # => submit; antes da primeira ferramenta => nudge de formato
            if tools_used > 0 or "FINAL" in content or no_tool_streak >= 1:
                messages.append({"role": "assistant", "content": content})
                finish = "final"
                break
            no_tool_streak += 1
            messages += [
                {"role": "assistant", "content": content or None},
                {"role": "user", "content": NUDGE},
            ]
            continue
        no_tool_streak = 0
        tools_used += 1

        messages.append(msg)
        done = False
        for tc in tool_calls:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            obs, done = executor(args.get("command", ""))
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})
            if done:
                break
        if done:
            finish = "final"
            break
    return {
        "messages": messages,
        "tokens_prompt": tokens_prompt,
        "tokens_completion": tokens_completion,
        "compaction_events": [e.to_dict() for e in compaction.events],
        "finish": finish,
        "steps": step,
        "wall_s": round(time.time() - t0, 2),
    }