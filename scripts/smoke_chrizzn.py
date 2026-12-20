#!/usr/bin/env python3
"""Smoke de implementação contra um endpoint OpenAI-compatible real (chrizzn).

Valida ao vivo: react_loop (tool-calling nativo, agenticbench.react — o único
loop de produção), executor bash, compactação (forçando ctx pequeno) e
telemetria. Roda DENTRO do container do bench (--network host).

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

from agenticbench.compact import CompactionPolicy  # noqa: E402
from agenticbench.react import SYSTEM_DEFAULT, chat_tools_fn, react_loop  # noqa: E402
from agenticbench.telemetry import Episode, EpisodeLog  # noqa: E402


def make_executor(cwd: Path):
    """Executor no contrato do react_loop: (observação, done).

    Erro de comando vira observação (não derruba o episódio).
    """

    def run(cmd: str) -> tuple[str, bool]:
        try:
            p = subprocess.run(["bash", "-lc", cmd], cwd=str(cwd), capture_output=True,
                               text=True, timeout=60)
            out = p.stdout + ("\n" + p.stderr if p.stderr else "")
        except Exception as e:
            out = f"COMMAND_ERROR: {e!r}"
        return out[-8000:], False
    return run


def smoke_basic(chat, model, out: Path) -> bool:
    """Task simples: criar arquivo e verificar conteúdo. Valida loop+executor."""
    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        compaction = CompactionPolicy(ctx_limit=262144)  # chrizzn real: não deve compactar
        task = ("Create a file named hello.txt in the current directory containing exactly "
                "the text AGENTIC_BENCH_SMOKE_OK, then cat it to verify, then reply FINAL.")
        t0 = time.time()
        res = react_loop(chat, model, SYSTEM_DEFAULT, task, make_executor(cwd),
                         compaction, max_steps=12)
        hello = cwd / "hello.txt"
        ep = Episode(bench="smoke", model=model, task_id="basic",
                     solved=(res["finish"] == "final" and hello.exists()
                             and "AGENTIC_BENCH_SMOKE_OK" in hello.read_text()),
                     finish=res["finish"], wall_s=time.time() - t0, turns=res["steps"],
                     tokens_prompt=res["tokens_prompt"],
                     tokens_completion=res["tokens_completion"],
                     compactions=len(res["compaction_events"]), ctx_limit=262144)
        EpisodeLog(out / "smoke_episodes.jsonl").add(ep)
        print(f"[basic] finish={res['finish']} turns={res['steps']} wall={ep.wall_s:.1f}s "
              f"tokens={ep.tokens_total} compactions={ep.compactions} solved={ep.solved}")
        return bool(ep.solved)


def smoke_compaction(chat, model, out: Path) -> bool:
    """Ctx minúsculo de propósito → força ≥1 compactação e verifica que o run termina."""
    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        compaction = CompactionPolicy(ctx_limit=3000, reserve=500, keep_recent=800)
        task = ("Work in the current directory. Step 1: write a file poem.txt with 150 lines, "
                "each line 15 words about containers. Step 2: cat poem.txt completely. "
                "Step 3: count its lines with wc -l and reply with that number plus FINAL.")
        t0 = time.time()
        res = react_loop(chat, model, SYSTEM_DEFAULT, task, make_executor(cwd),
                         compaction, max_steps=20)
        ep = Episode(bench="smoke", model=model, task_id="compaction",
                     solved=(res["finish"] in ("final", "max_steps")
                             and len(res["compaction_events"]) > 0),
                     finish=res["finish"], wall_s=time.time() - t0, turns=res["steps"],
                     tokens_prompt=res["tokens_prompt"],
                     tokens_completion=res["tokens_completion"],
                     compactions=len(res["compaction_events"]), ctx_limit=3000)
        EpisodeLog(out / "smoke_episodes.jsonl").add(ep)
        modes = [e["mode"] for e in res["compaction_events"]]
        print(f"[compaction] finish={res['finish']} turns={res['steps']} "
              f"compactions={ep.compactions} modes={modes} wall={ep.wall_s:.1f}s "
              f"solved={ep.solved}")
        return bool(ep.solved)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://192.168.0.100:5000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default="results/smoke")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chat = chat_tools_fn(args.base_url, timeout=300)

    ok_basic = smoke_basic(chat, args.model, out)
    ok_comp = smoke_compaction(chat, args.model, out)
    print(json.dumps({"basic": ok_basic, "compaction": ok_comp}))
    sys.exit(0 if (ok_basic and ok_comp) else 1)


if __name__ == "__main__":
    main()
