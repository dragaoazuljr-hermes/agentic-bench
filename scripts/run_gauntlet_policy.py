#!/usr/bin/env python3
"""Policy OpenAI-compatible para o gauntlet-bench, com compactação pi-style.

O gauntlet shipa apenas policies ``claude:<id>`` e policies roteirizadas
(oracle/noop/cheater). Esta policy adapta o ReActAgent do agentic-bench para
qualquer endpoint OpenAI-compatible (chrizzn/Muse), mantendo:
  - histórico com compactação (CompactionPolicy, reserve 32k);
  - telemetria (turnos, tokens prompt/completion, wall, compactações) em
    results/<model>/gauntlet/<ts>/episodes.jsonl;
  - paridade de prompt com o contrato do bench (só o statement da task).

Uso (com gauntlet-bench clonado ao lado e instalado):
  python3 scripts/run_gauntlet_policy.py \
      --tasks ../gauntlet-bench/datasets/gauntlet-live-2026-11/tasks.jsonl \
      --model muse --n 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenticbench.agent import ReActAgent, docker_executor, openai_chat_fn  # noqa: E402
from agenticbench.compact import CompactionPolicy  # noqa: E402
from agenticbench.telemetry import Episode, EpisodeLog  # noqa: E402


def build_agent(model_cfg: dict, container: str, ctx_limit: int) -> ReActAgent:
    compaction = CompactionPolicy(ctx_limit=ctx_limit)
    chat = openai_chat_fn(model_cfg["base_url"], model_cfg.get("api_key", "EMPTY"))
    return ReActAgent(
        chat=chat,
        executor=docker_executor(container),
        compaction=compaction,
        max_steps=60,  # paridade com o limite de steps SWE do gauntlet
        model=model_cfg["model"],
        request_params=model_cfg.get("request_params") or {},
    )


def run_task(agent: ReActAgent, task: dict, log: EpisodeLog, model_name: str) -> Episode:
    t0 = time.time()
    res = agent.run(task["instruction"])
    ep = Episode(
        bench="gauntlet",
        model=model_name,
        task_id=task.get("task_id") or task.get("id", "?"),
        solved=None,  # o grader do gauntlet decide (reward contínuo) — preencher via grade_patch
        finish=res.finish,
        wall_s=time.time() - t0,
        turns=res.turns,
        tokens_prompt=res.tokens_prompt,
        tokens_completion=res.tokens_completion,
        compactions=res.compactions,
    )
    log.add(ep)
    return ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in Path(args.tasks).read_text().splitlines() if l.strip()][: args.n]
    model_cfg = {"base_url": "http://127.0.0.1:5000/v1", "model": "qwen4-35b-a3b"}  # placeholder; ler config/models.yaml
    out = Path(args.out_dir) / args.model / "gauntlet" / time.strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = EpisodeLog(out / "episodes.jsonl")

    # TODO (smoke de ambiente): integrar com o SWEEnv do gauntlet —
    #   from gauntlet.harness.env import SWEEnv; env = SWEEnv(task, ...)
    #   agent por task: env.reset() -> steps bash via env.step -> grade_patch no fim.
    # Por enquanto, o esqueleto valida seleção + telemetria + compactação offline.
    print(f"{len(tasks)} tasks selecionadas de {args.tasks}")
    for t in tasks:
        print(" -", t.get("task_id") or t.get("id"))
    print(f"Telemetria em {out}/episodes.jsonl — integração SWEEnv pendente (ver PLANO.md fase 2)")


if __name__ == "__main__":
    main()