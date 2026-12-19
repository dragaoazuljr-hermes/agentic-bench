# Plano de execução — agentic-bench

Fases com gates. **Nada roda sem OK do dono.** A primeira execução é sempre o
chrizzn (baseline).

> **2026-12-19 — SWE-bench-Live removido do plano (decisão do dono).** Split
> Python pré-cutoff (parou em 2025-04) + imagens de 5–8 GB/task incompatíveis
> com o disco do guest (12 GB livres). Substituições avaliadas (Terminal-Bench
> ~6 GB/task, NL2Repo-Pro 10h/task, ProgramBench runtime de horas, BeyondSWE
> PRs 2014–24 verificados, ABC-Bench jan/2026 pré-cutoff, SWE-bench Pro
> coleta 2024–25) — nenhuma supera gauntlet+DeepSWE. Ficam os 2 componentes.

## Fase 0 — Smoke de ambiente (quase completa)

- [x] **Docker-first**: tudo roda no container `agentic-bench` (python:3.13-slim +
      pyyaml/pyarrow); a máquina host não precisa de nada instalado para o sweep
- [x] Unit tests verdes no container (16/16)
- [x] Smoke ao vivo contra chrizzn (`scripts/smoke_chrizzn.py`): básico ✓ e
      compactação ✓ (5 eventos, run completou) — 2026-12-19
- [x] Egress testado dentro do container: Docker Hub ✓ (pull de imagem de task),
      ECR público do DeepSWE ✓ (manifest 0,84 GB comprimida), HF CDN ✓
- [x] `gauntlet-bench` clonado + `pip install -e .` + `gauntlet check-envs` ✓
      (fingerprints ok em tasks do Live Python, sem Docker)
- [x] `deep-swe` tasks clonadas (113 tasks, Harbor format)
- [ ] Pier instalado (`uv tool install git+https://github.com/datacurve-ai/pier`)
      — dentro do container ou de um runner dedicado

## Fase 1 — Integração dos harnesses (não iniciada)

- [ ] **Compactação no DeepSWE**: escolher opção (a) swe-agent com history
      processors ou (b) wrapper python sobre a API do mini-swe-agent injetando
      `CompactionPolicy`. (b preferida se (a) não plugar no Pier.)
- [ ] **Policy gauntlet**: completar `scripts/run_gauntlet_policy.py` — integrar
      com `SWEEnv` (reset/step/grade) e gravar reward contínuo no `iq` do episode.
- [ ] `score.py` alimentado pelos 2 formats de results.jsonl (gauntlet reward
      contínuo + DeepSWE binário) — validado por unit tests.

## Fase 2 — Baseline chrizzn (não iniciado — aguarda OK do dono)

- [ ] gauntlet: **8 tasks** do Live Python (53 disponíveis; máx. 2 por repo, repos distintos), ctx 256k
- [ ] DeepSWE: 3 tasks long-horizon (background, horas)
- [ ] Gravar T_ref/K_ref por task em `results/chrizzn/`

## Fase 3 — Muse (não iniciada)

- [ ] Mesmo conjunto de tasks da Fase 2, ctx 1M, `reasoning_effort=medium`
- [ ] Comparar contra baseline via `score.py`

## Fase 4 — Relatório

- [ ] `report.md` agregado (por bench + geral) + eventos de compactação
- [ ] Registrar conclusão em `kb/scopes/personal/projects/agentic-bench.md`