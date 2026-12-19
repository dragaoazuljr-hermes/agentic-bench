#!/usr/bin/env python3
"""Smoke de implementação contra um endpoint OpenAI-compatible real (chrizzn).

Valida ao vivo: loop do ReActAgent, executor bash, compactação (forçando ctx
pequeno) e telemetria. Roda DENTRO do container do bench (--network host).

Uso:
  python3 scripts/smoke_chrizzn.py --base-url http://192.168.0.100:5000/v1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenticbench.agent import ReActAgent, openai_chat_fn  # noqa: E402
from agenticbench.compact import CompactionPolicy  # noqa: E402
from agenticbench.telemetry import Episode, EpisodeLog  # noqa: E402


def make_executor(cwd: Path):
    def run(cmd: str) -> str:
        p = subprocess.run(["bash", "-lc", cmd], cwd=str(cwd), capture_output=True,
                           text=True, timeout=60)
        return (p.stdout + ("\n" + p.stderr if p.stderr else ""))[-8000:]
    return run


def smoke_basic(chat, model, out: Path) -> bool:
    """Task simples: criar arquivo e verificar conteúdo. Valida loop+executor."""
    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        compaction = CompactionPolicy(ctx_limit=262144)  # chrizzn real: não deve compactar
        agent = ReActAgent(chat, make_executor(cwd), compaction, max_steps=12, model=model)
        task = ("Create a file named hello.txt in the current directory containing exactly "
                "the text AGENTIC_BENCH_SMOKE_OK, then cat it to verify, then reply FINAL.")
        t0 = time.time()
        res = agent.run(task)
        ep = Episode(bench="smoke", model=model, task_id="basic",
                     solved=(res.finish == "final" and (cwd / "hello.txt").exists()
                             and "AGENTIC_BENCH_SMOKE_OK" in (cwd / "hello.txt").read_text()),
                     finish=res.finish, wall_s=time.time() - t0, turns=res.turns,
                     tokens_prompt=res.tokens_prompt, tokens_completion=res.tokens_completion,
                     compactions=res.compactions, ctx_limit=262144)
        EpisodeLog(out / "smoke_episodes.jsonl").add(ep)
        print(f"[basic] finish={res.finish} turns={res.turns} wall={ep.wall_s:.1f}s "
              f"tokens={ep.tokens_total} compactions={ep.compactions} solved={ep.solved}")
        return bool(ep.solved)


def smoke_compaction(chat, model, out: Path) -> bool:
    """Ctx minúsculo de propósito → força ≥1 compactação e verifica que o run termina."""
    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        compaction = CompactionPolicy(ctx_limit=3000, reserve=500, keep_recent=800)
        agent = ReActAgent(chat, make_executor(cwd), compaction, max_steps=20, model=model)
        task = ("Work in the current directory. Step 1: write a file poem.txt with 150 lines, "
                "each line 15 words about containers. Step 2: cat poem.txt completely. "
                "Step 3: count its lines with wc -l and reply with that number plus FINAL.")
        t0 = time.time()
        res = agent.run(task)
        ep = Episode(bench="smoke", model=model, task_id="compaction",
                     solved=(res.finish in ("final", "max_steps") and res.compactions > 0),
                     finish=res.finish, wall_s=time.time() - t0, turns=res.turns,
                     tokens_prompt=res.tokens_prompt, tokens_completion=res.tokens_completion,
                     compactions=res.compactions, ctx_limit=3000)
        EpisodeLog(out / "smoke_episodes.jsonl").add(ep)
        modes = [e.mode for e in compaction.events]
        print(f"[compaction] finish={res.finish} turns={res.turns} compactions={res.compactions} "
              f"modes={modes} wall={ep.wall_s:.1f}s solved={ep.solved}")
        return bool(ep.solved)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://192.168.0.100:5000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default="results/smoke")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chat = openai_chat_fn(args.base_url, timeout=300)

    ok_basic = smoke_basic(chat, args.model, out)
    ok_comp = smoke_compaction(chat, args.model, out)
    print(json.dumps({"basic": ok_basic, "compaction": ok_comp}))
    sys.exit(0 if (ok_basic and ok_comp) else 1)


if __name__ == "__main__":
    main()