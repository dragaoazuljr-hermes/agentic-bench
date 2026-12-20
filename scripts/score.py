"""CLI de scoring: results/<model>/<bench>/<ts>/episodes.jsonl -> report.md + report.json.

Varre a árvore de resultados (default: <repo>/results), monta o input de
agenticbench.score.score_run para os dois benches (gauntlet com iq contínuo;
DeepSWE com iq binário) e grava os relatórios agregados (por bench + geral,
incluindo os eventos de compactação) em --out (default: <root>/report, ou seja
results/report/ com o root padrão).

Regra de timestamps (explícita — issue #1): se o MESMO (modelo, bench,
task_id) aparecer em vários diretórios de timestamp, SOMENTE o MAIS RECENTE é
usado — o nome do dir (formato YYYYMMDDTHHMMSSZ) ordena lexicograficamente e
o max escolhe o mais novo; tasks de runs antigos são descartadas. Tasks
diferentes são selecionadas de forma independente (um re-run de uma task não
descarta as demais do run anterior).

Uso:
  python3 scripts/score.py
  python3 scripts/score.py --root results --out results/report --baseline chrizzn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from agenticbench.score import render_markdown, score_run  # noqa: E402

REQUIRED_FIELDS = ("task_id", "solved", "wall_s", "tokens_total")

_EPILOG = """\
Regra de timestamps: para cada (modelo, bench, task_id), quando existirem
vários diretórios <ts>/episodes.jsonl, apenas o timestamp MAIS RECENTE
(nome YYYYMMDDTHHMMSSZ, ordenado lexicograficamente) é considerado; tasks de
runs mais antigos são descartadas. A seleção é por task — um re-run pontual
não descarta as demais tasks do run anterior.

Layout esperado: <root>/<modelo>/<bench>/<ts>/episodes.jsonl
Exemplo: results/chrizzn/gauntlet/20261219T214445Z/episodes.jsonl
"""


def _read_episodes(path: Path) -> list[dict]:
    rows: list[dict] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"erro: {path}:{n} — JSON inválido: {e}") from e
    return rows


def discover(root: Path) -> list[tuple[str, str, str, Path]]:
    """Lista (modelo, bench, ts, caminho episodes.jsonl) sob root/<modelo>/<bench>/<ts>/."""
    if not root.is_dir():
        raise SystemExit(f"erro: root não encontrado: {root}")
    found = []
    for ep in sorted(root.glob("*/*/*/episodes.jsonl")):
        model, bench, ts = ep.relative_to(root).parts[:3]
        found.append((model, bench, ts, ep))
    if not found:
        raise SystemExit(
            f"erro: nenhum episodes.jsonl encontrado em {root} "
            f"(esperado: <root>/<modelo>/<bench>/<ts>/episodes.jsonl)")
    return found


def build_input(root: Path) -> list[dict]:
    """Varre root e aplica a regra do timestamp mais recente por (modelo, bench, task).

    Retorna a lista de dicts no formato de agenticbench.score.score_run:
    {bench, task_id, model, solved, wall_s, tokens_total, compactions?, iq?}.
    """
    # (modelo, bench, task_id) -> {ts: [episodes]}
    buckets: dict[tuple[str, str, str], dict[str, list[dict]]] = {}
    for model, bench, ts, ep_path in discover(root):
        for row in _read_episodes(ep_path):
            for field in REQUIRED_FIELDS:
                if field not in row:
                    raise SystemExit(
                        f"erro: {ep_path} — episode sem campo obrigatório "
                        f"'{field}': {json.dumps(row, ensure_ascii=False)}")
            key = (model, bench, str(row["task_id"]))
            buckets.setdefault(key, {}).setdefault(ts, []).append(row)

    results: list[dict] = []
    for (model, bench, _task_id), by_ts in buckets.items():
        latest_ts = max(by_ts)  # YYYYMMDDTHHMMSSZ ordena lexicograficamente
        for row in by_ts[latest_ts]:
            row = dict(row)
            row.setdefault("bench", bench)
            row.setdefault("model", model)
            results.append(row)
    results.sort(key=lambda r: (r["bench"], str(r["task_id"]), r["model"]))
    if not results:
        raise SystemExit(f"erro: nenhum episode válido encontrado em {root}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--root", default=str(REPO_ROOT / "results"),
                    help="raiz de results/ com layout <root>/<modelo>/<bench>/<ts>/"
                         "episodes.jsonl (default: <repo>/results)")
    ap.add_argument("--out", default=None,
                    help="dir de saída de report.md + report.json "
                         "(default: <root>/report — results/report/ com o root padrão)")
    ap.add_argument("--baseline", default="chrizzn",
                    help="modelo baseline para T_ref/K_ref por (bench, task) "
                         "(default: chrizzn)")
    args = ap.parse_args(argv)

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "report"

    results = build_input(root)
    report = score_run(results, baseline_model=args.baseline)

    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")

    print(f"episodes: {len(results)} — baseline: {args.baseline}")
    for bench, value in report["by_bench"].items():
        print(f"  {bench}: {value}")
    print(f"overall: {report['overall']}")
    print(f"relatórios: {out / 'report.md'} + {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
