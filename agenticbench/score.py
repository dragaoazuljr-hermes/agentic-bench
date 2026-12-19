"""Pontuação de 3 pilares: IQ (inteligência) + VEL (velocidade) + TOK (tokens).

    score_task = 0.50·IQ + 0.30·VEL + 0.20·TOK

VEL/TOK são normalizados contra o baseline (default: chrizzn) rodado nas MESMAS
tasks: VEL = clamp(T_ref/T_real, 0, 1.5), TOK = clamp(K_ref/K_real, 0, 1.5).

Gate de falha: task não resolvida => IQ=0 e VEL=TOK=0 (bruto fica no relatório).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

W_IQ, W_VEL, W_TOK = 0.50, 0.30, 0.20
CAP = 1.5


@dataclass
class TaskScore:
    bench: str
    task_id: str
    model: str
    iq: float
    vel: float
    tok: float
    score: float
    solved: bool
    wall_s: float
    tokens_total: int
    compactions: int
    ref_wall_s: float | None = None
    ref_tokens: int | None = None


def _clamp(x: float) -> float:
    return max(0.0, min(CAP, x))


def score_episode(
    *,
    bench: str,
    task_id: str,
    model: str,
    solved: bool,
    wall_s: float,
    tokens_total: int,
    compactions: int = 0,
    ref_wall_s: float | None = None,
    ref_tokens: int | None = None,
    iq: float | None = None,
) -> TaskScore:
    """iq=None => binário (solved). Para gauntlet, passar iq=reward contínuo."""
    if iq is None:
        iq = 1.0 if solved else 0.0
    iq = _clamp(iq)
    if not solved:
        vel = tok = 0.0
    else:
        vel = _clamp(ref_wall_s / wall_s) if ref_wall_s and wall_s > 0 else 0.0
        tok = _clamp(ref_tokens / tokens_total) if ref_tokens and tokens_total > 0 else 0.0
    score = W_IQ * iq + W_VEL * vel + W_TOK * tok
    return TaskScore(bench, task_id, model, round(iq, 4), round(vel, 4), round(tok, 4),
                     round(score, 4), solved, wall_s, tokens_total, compactions,
                     ref_wall_s, ref_tokens)


def load_results(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score_run(results: list[dict], baseline_model: str = "chrizzn") -> dict:
    """results: lista de dicts com {bench, task_id, model, solved, wall_s, tokens_total,
    compactions?, iq?}. Baseline define T_ref/K_ref por (bench, task_id) resolvido ou
    não (issue #2): rodou a task, a referência existe mesmo sem solve. O gate de falha
    (VEL=TOK=0) é por episódio (score_episode) e depende só do estado do próprio modelo
    avaliado. Se o baseline não rodou a task, refs ausentes -> VEL=TOK=0."""
    refs: dict[tuple[str, str], dict] = {}
    for r in results:
        if r["model"] == baseline_model:
            refs[(r["bench"], r["task_id"])] = {"wall": r["wall_s"], "tok": r["tokens_total"]}

    scores = []
    for r in results:
        ref = refs.get((r["bench"], r["task_id"]), {})
        scores.append(score_episode(
            bench=r["bench"], task_id=r["task_id"], model=r["model"],
            solved=bool(r.get("solved")), wall_s=r["wall_s"],
            tokens_total=r["tokens_total"], compactions=r.get("compactions", 0),
            ref_wall_s=ref.get("wall"), ref_tokens=ref.get("tok"), iq=r.get("iq"),
        ).__dict__)

    by_bench: dict[str, list] = {}
    for s in scores:
        by_bench.setdefault(s["bench"], []).append(s)
    agg = {b: round(sum(s["score"] for s in v) / len(v), 4) for b, v in by_bench.items()}
    return {
        "weights": {"iq": W_IQ, "vel": W_VEL, "tok": W_TOK, "cap": CAP},
        "baseline": baseline_model,
        "tasks": scores,
        "by_bench": agg,
        "overall": round(sum(s["score"] for s in scores) / len(scores), 4) if scores else 0.0,
    }


def render_markdown(report: dict) -> str:
    lines = ["# agentic-bench — relatório", "",
             f"Pesos: IQ {W_IQ} / VEL {W_VEL} / TOK {W_TOK} (cap {CAP}) — baseline: {report['baseline']}", ""]
    lines.append("| bench | task | modelo | resolvido | IQ | VEL | TOK | score | wall_s | tokens | compactações |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in report["tasks"]:
        lines.append(f"| {s['bench']} | {s['task_id']} | {s['model']} | {'sim' if s['solved'] else 'não'} "
                     f"| {s['iq']} | {s['vel']} | {s['tok']} | **{s['score']}** | {s['wall_s']:.1f} "
                     f"| {s['tokens_total']} | {s['compactions']} |")
    lines += ["", "## Agregado por bench", ""]
    for b, v in report["by_bench"].items():
        lines.append(f"- **{b}**: {v}")
    lines += ["", f"## Geral: {report['overall']}", ""]
    return "\n".join(lines)