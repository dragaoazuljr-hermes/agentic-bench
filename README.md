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
| SWE-bench-Live (Microsoft) | repo real, protocolo clássico pós-cutoff | público no HF |

## Estrutura

```
agenticbench/
  compact.py      # regra de compactação pi-style (reserve 32k, sumarização + fallback)
  agent.py        # ReActAgent bash-only com compactação plugável (transporte injetável)
  telemetry.py    # Episode + episodes.jsonl
  score.py        # 3 pilares, normalização contra baseline, gate de falha, report.md
scripts/
  run_sbl.py             # seleção pós-cutoff + orquestração SWE-bench-Live
  run_gauntlet_policy.py # policy OpenAI-compatible para o gauntlet
  run_deepsw.sh          # wrapper DeepSWE/Pier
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

## Uso (quando implementado)

```bash
make test                                  # unit tests
python3 scripts/run_sbl.py --model chrizzn --n 3
python3 scripts/run_gauntlet_policy.py --tasks .../tasks.jsonl --model muse --n 4
./scripts/run_deepsw.sh chrizzn 3
python3 -m agenticbench.score results/     # relatório agregado
```