#!/usr/bin/env python3
"""Seleção de tasks do SWE-bench-Live pós-cutoff + orquestração do run.

Uso:
  python3 scripts/run_sbl.py --model chrizzn --n 3 [--months 202603-202610]

A seleção baixa os parquets mensais do HF (SWE-bench-Live/SWE-bench-Live,
Python) e filtra tasks mergeadas DEPOIS do cutoff de treino do modelo-alvo
(Muse: 2026-02-28; chrizzn/Qwen4: verificar cutoff — default 2026-03-01).
O rollout usa agenticbench.agent.ReActAgent (bash via docker exec no container
da task) + compactação; a avaliação final usa o script oficial do SWE-bench-Live
(python -m evaluation.evaluation --patch_dir ...) sobre os patches gerados.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HF_BASE = "https://huggingface.co/datasets/SWE-bench-Live/SWE-bench-Live/resolve/main/data"


def download_month(month: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE}/{month}-00000-of-00001.parquet"
    out = dest / f"{month}.parquet"
    if out.exists():
        return out
    req = urllib.request.Request(url, headers={"User-Agent": "agentic-bench"})
    with urllib.request.urlopen(req, timeout=120) as r, out.open("wb") as f:
        f.write(r.read())
    return out


def select_tasks(months: list[str], cutoff: str, n: int, cache: Path) -> list[dict]:
    """Lê os parquets e devolve n tasks {instance_id, problem_statement, repo...} pós-cutoff.

    Requer pyarrow (pip install pyarrow). Colunas: instance_id, problem_statement,
    repo, base_commit, split, data_split_date (quando disponível)."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("pyarrow necessário: pip install pyarrow (ou baixar o parquet manualmente)")
    tasks = []
    for m in sorted(months):
        path = download_month(m, cache)
        tbl = pq.read_table(path)
        rows = tbl.to_pylist()
        for r in rows:
            date = str(r.get("data_split_date") or r.get("created_at") or "")[:10]
            if date and date <= cutoff:
                continue  # pré-cutoff: o modelo pode ter visto o fix
            tasks.append({
                "instance_id": r.get("instance_id"),
                "repo": r.get("repo"),
                "base_commit": r.get("base_commit"),
                "problem_statement": r.get("problem_statement"),
            })
            if len(tasks) >= n:
                return tasks
    sys.exit(f"nenhuma task pós-cutoff encontrada em {months} (cutoff {cutoff})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="chave em config/models.yaml")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--cutoff", default="2026-03-01")
    ap.add_argument("--months", default="202603-202611", help="faixa YYYYMM-YYYYMM")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    lo, hi = args.months.split("-")
    months = [f"{y}{m:02d}" for y in (int(lo[:4]), int(hi[:4])) for m in range(1, 13)
              if int(f"{y}{m:02d}") >= int(lo) and int(f"{y}{m:02d}") <= int(hi)]

    tasks = select_tasks(months, args.cutoff, args.n, Path(".cache/sbl"))
    print(json.dumps(tasks, indent=1)[:2000])
    print(f"\n{len(tasks)} tasks selecionadas. Próximo passo (não implementado neste esqueleto):")
    print("  1. subir container da task (imagem do dataset) e gravar instance_id")
    print("  2. rodar ReActAgent (agenticbench.agent) com docker_executor + compactação")
    print("  3. gravar patch + Episode em results/<model>/sbl/<ts>/results.jsonl")
    print("  4. avaliar: python -m evaluation.evaluation --dataset SWE-bench-Live/... --patch_dir ...")


if __name__ == "__main__":
    main()