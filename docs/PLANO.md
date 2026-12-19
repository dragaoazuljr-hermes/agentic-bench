# Plano de execução — agentic-bench

Fases com gates. **Nada roda sem OK do dono.** A primeira execução é sempre o
chrizzn (baseline).

## Fase 0 — Smoke de ambiente

- [x] **Docker-first**: tudo roda no container `agentic-bench` (python:3.13-slim +
      pyyaml/pyarrow); a máquina host não precisa de nada instalado para o sweep
- [x] Unit tests verdes no container (16/16)
- [x] Smoke ao vivo contra chrizzn (`scripts/smoke_chrizzn.py`): básico ✓ e
      compactação ✓ (5 eventos, run completou) — 2026-12-19
- [ ] `pip install` das dependências mínimas (pyarrow, pyyaml; uv/pier para DeepSWE) — **agora dentro do container/imagem de run**
- [ ] Pull de teste: imagem ECR pública do DeepSWE + imagem de task do gauntlet + imagem RepoLaunch do SBL (egress da equipe)
- [ ] HF parquet do SWE-bench-Live baixável via CDN com redirect (testado 2026-12-19)
- [ ] `gauntlet-bench` clonado + `pip install -e .` + `gauntlet check-envs` numa task
- [ ] Pier instalado + `deep-swe` tasks clonadas

## Fase 1 — Integração dos harnesses (não iniciada)

- [ ] **Compactação no DeepSWE**: escolher opção (a) swe-agent com history
      processors ou (b) wrapper python sobre a API do mini-swe-agent injetando
      `CompactionPolicy`. Decidir na fase (b preferida se (a) não plugar no Pier).
- [ ] **Policy gauntlet**: completar `scripts/run_gauntlet_policy.py` — integrar
      com `SWEEnv` (reset/step/grade) e gravar reward contínuo no `iq` do episode.
- [ ] **SBL runner**: completar `scripts/run_sbl.py` — subir container da task,
      rodar ReActAgent, gravar patch, evaluar com `python -m evaluation.evaluation`.
- [ ] `score.py` alimentado pelos 3 formats de results.jsonl (validado por unit tests).

## Fase 2 — Baseline chrizzn (não iniciado — aguarda OK do dono)

- [ ] SBL: 3 tasks pós-cutoff (cutoff 2026-03-01), ctx 256k
- [ ] gauntlet: 4 tasks do Live Python, ctx 256k
- [ ] DeepSWE: 3 tasks long-horizon (background, horas)
- [ ] Gravar T_ref/K_ref por task em `results/chrizzn/`

## Fase 3 — Muse (não iniciada)

- [ ] Mesmo conjunto de tasks da Fase 2, ctx 1M, `reasoning_effort=medium`
- [ ] Comparar contra baseline via `score.py`

## Fase 4 — Relatório

- [ ] `report.md` agregado (por bench + geral) + eventos de compactação
- [ ] Registrar conclusão em `kb/scopes/personal/projects/agentic-bench.md`