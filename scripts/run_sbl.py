#!/usr/bin/env python3
"""Seleção de tasks do SWE-bench-Live (split `full`, pós-cutoff) + orquestração do run.

O split Python mensal parou em 202506; tasks novas vivem no split `full`
(data/full-000NN-*.parquet, ~944 linhas/arquivo). Filtro: created_at > cutoff
(padrão 2026-03-01 = pós-cutoff do Muse; chrizzn/Qwen4 usar o mesmo por padrão).

Uso:
  python3 scripts/run_sbl.py --model chrizzn --n 3 [--cutoff 2026-03-01]

O rollout usa agenticbench.agent.ReActAgent (bash via docker exec no container
da task) + compactação; a avaliação final usa o script oficial do SWE-bench-Live.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HF_BASE = "https://huggingface.co/datasets/SWE-bench-Live"
# Split Python (`full`) parou em 2025-04 — tudo pré-cutoff pros nossos modelos.
# Frescor pós-cutoff vem do MultiLang (go: 66 tasks pós-2026-03 com imagem; ts: 22).
SOURCES = {
    "python": ("/SWE-bench-Live/resolve/main/data", ["full-00000-of-00002.parquet", "full-00001-of-00002.parquet"]),
    "go": ("/MultiLang/resolve/main/data", ["go-00000-of-00001.parquet"]),
    "ts": ("/MultiLang/resolve/main/data", ["ts-00000-of-00001.parquet"]),
}


def download(path_part: str, dest: Path, shard: str) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / shard
    if out.exists() and out.stat().st_size > 1000:
        return out
    url = f"{HF_BASE}{path_part}"
    req = urllib.request.Request(url, headers={"User-Agent": "agentic-bench"})
    with urllib.request.urlopen(req, timeout=300) as r, out.open("wb") as f:
        f.write(r.read())
    return out


def select_tasks(cutoff: str, n: int, cache: Path, source: str = "go") -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("pyarrow necessário (presente na imagem agentic-bench)")
    base, shards = SOURCES[source]
    tasks = []
    for shard in shards:
        path = download(f"{HF_BASE}{base}/{shard}".replace(HF_BASE, ""), cache, shard)
        tbl = pq.read_table(path, columns=["repo", "instance_id", "base_commit",
                                           "problem_statement", "created_at",
                                           "docker_image", "test_cmds", "FAIL_TO_PASS"])
        for r in tbl.to_pylist():
            created = str(r.get("created_at") or "")[:10]
            if not created or created <= cutoff:
                continue  # pré-cutoff: o modelo pode ter visto o fix
            if not r.get("docker_image"):
                continue  # sem imagem = não rodável
            tasks.append({
                "instance_id": r["instance_id"],
                "repo": r["repo"],
                "base_commit": r["base_commit"],
                "created_at": created,
                "docker_image": r["docker_image"],
                "problem_statement": r["problem_statement"],
            })
            if len(tasks) >= n:
                return tasks
    sys.exit(f"nenhuma task pós-cutoff com docker_image (cutoff {cutoff})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="chave em config/models.yaml")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--cutoff", default="2026-03-01")
    ap.add_argument("--source", default="go", choices=sorted(SOURCES),
                    help="python (split full, pré-cutoff) | go | ts (MultiLang pós-cutoff)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    tasks = select_tasks(args.cutoff, args.n, Path(".cache/sbl"), args.source)
    out = Path(args.out_dir) / args.model / "sbl"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1, ensure_ascii=False))
    for t in tasks:
        print(f"- {t['instance_id']} ({t['repo']}, {t['created_at']}) image={t['docker_image'][:60]}...")
    print(f"\n{len(tasks)} tasks -> {out/'tasks.json'}")
    print("Próximo passo (Fase 1 do PLANO): subir container da task, rodar ReActAgent,")
    print("gravar patch + episode, evaluar com evaluation.evaluation do SWE-bench-Live.")


if __name__ == "__main__":
    main()