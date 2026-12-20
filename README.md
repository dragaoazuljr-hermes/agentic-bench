# agentic-bench

Bench agêntico local de **3 pilares** para os modelos de inferência do homelab:
avalia **inteligência (IQ)**, **velocidade de resolução (VEL)** e **economia de
tokens (TOK)** em trabalho agêntico real — cada modelo no contexto que o seu
serving sustenta (chrizzn 256k, Muse 1M), com regra de compactação pi-style.

```
score_task = 0.50·IQ + 0.30·VEL + 0.20·TOK
```

## Benchmarks

| Bench | Papel | Fonte |
|---|---|---|
| [DeepSWE](https://github.com/datacurve-ai/deep-swe) | long-horizon (tasks originais, zero contaminação) | Apache 2.0, Harbor format |
| [gauntlet-bench](https://github.com/abhishekcpp007/gauntlet-bench) | repo real fresco + grader red-teamed | MIT |

> SWE-bench-Live foi removido em 2026-12-19 (split Python pré-cutoff + imagens
> de 5–8 GB/task incompatíveis com o disco); a análise das substituições está
> em `docs/DESIGN.md`.

## Estrutura

```
agenticbench/
  compact.py      # regra de compactação pi-style (reserve 32k, sumarização + fallback)
  react.py        # loop ReAct de produção (tool-calling nativo) + transporte OpenAI-compatible
  ctx.py          # leitura do limite de contexto de endpoints OpenAI-compatible (/v1/models)
  telemetry.py    # Episode + episodes.jsonl
  score.py        # 3 pilares, normalização contra baseline, gate de falha, report.md
scripts/
  run_gauntlet_policy.py # policy OpenAI-compatible para o gauntlet
  run_deepsw.py          # runner DeepSWE (Harbor: agente docker + verifier separado)
  smoke_chrizzn.py       # smoke ao vivo (básico + compactação) contra chrizzn
config/models.yaml       # endpoints + ctx (lido do endpoint em runtime) + pesos
docs/DESIGN.md           # design completo
docs/PLANO.md            # fases com gates (nada roda sem OK do dono)
tests/                   # unit tests (stdlib unittest — make test)
```

## Status

**Design v0.1 — nada rodado ainda.** Primeira execução será o chrizzn como
baseline (ver `docs/PLANO.md`). Detalhe completo em
[`docs/DESIGN.md`](docs/DESIGN.md) e na página do KB
(`dot-config/kb/scopes/personal/projects/agentic-bench.md`).

## Uso — tudo via Docker (nada instalado na máquina host)

```bash
docker build -t agentic-bench .                       # ou: make docker-build
make docker-test                                      # unit tests no container
make docker-smoke                                     # smoke ao vivo contra chrizzn
# ou direto:
docker run --rm --network host -v $PWD/results:/work/results agentic-bench \
    python3 scripts/smoke_chrizzn.py --base-url http://192.168.0.100:5000/v1
```

O container tem acesso ao endpoint do modelo via `--network host`; o sweep inteiro
roda dentro dele. Status do smoke 2026-12-19 contra chrizzn: básico ✓ (2 turnos,
0 compactações) e compactação ✓ (5 eventos de truncamento, run completou).