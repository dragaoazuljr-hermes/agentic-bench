# Design — agentic-bench v0.1

Bench agêntico local para responder: **como os nossos stacks/modelos se saem em
trabalho agêntico real, no setup de serving que eles realmente rodam aqui** —
com nota final em 3 pilares separados que se influenciam.

## Regra de ouro

Cada modelo roda com o **contexto que o nosso serving sustenta**:

| Modelo | Stack | Contexto real (validado 2026-12-19 via `/v1/models`) |
|---|---|---|
| chrizzn (baseline) | vLLM chrizzn-qwen4, CT 105 `:5000` | 262144 (256k) |
| Muse Glimmer 1.5 | llama.cpp TP2 V100 (ollama3) `:5000` | 1048576 (1M) |

O bench lê `ctx_limit` do endpoint em runtime (o valor em `config/models.yaml`
é documentação). Consequência: todo harness precisa de **regra de compactação**
para que modelos de contexto menor ainda consigam finalizar tasks longas.

## Benchmarks

| Bench | Papel | Tasks | Pontuação do verificador |
|---|---|---|---|
| DeepSWE (Apache 2.0, Harbor format) | **long-horizon** ("teste full") | 3 tasks de 113 (escritas do zero → zero contaminação) | 0/1 do verificador programático |
| gauntlet-bench (MIT) | repo real fresco (PRs ago–out/2026) + grader red-teamed | **8 tasks** do set Live Python (53 disponíveis; máx. 2 por repo) | reward contínuo `0.6·tests + 0.25·rubric + 0.15·similarity` (−1 se cheating/patch não aplica) |

**SWE-bench-Live removido do plano (decisão do dono, 2026-12-19).** Motivos:
split Python parou em 2025-04 (pré-cutoff pros nossos modelos → risco de
contaminação) e as imagens de task têm 5–8 GB descompactadas (guest: 12 GB
livres). Substituições avaliadas na mesma data: Terminal-Bench 2.0/4.1
(~6 GB/task; 2.0 borderline no cutoff), NL2Repo-Pro (fresco mas 10h/task +
libs conhecidas do modelo), ProgramBench (runtime de horas), BeyondSWE (PRs
2014–2024 verificados no GitHub → descartado), ABC-Bench (lançamento jan/2026
pré-cutoff), SWE-bench Pro (coleta ~2024–25). Nenhum pacote fresco +
imagem-pequena supera gauntlet+DeepSWE, que ficam como os dois componentes.
Para compensar a saída do SBL, o conjunto gauntlet sobe de 3–4 para **8
tasks** (decisão do dono, 2026-12-19): supre as 3 perdidas e amplia a amostra.
Critério: máx. 2 por repo, repos distintos (boltons, more-itertools, packaging,
python-slugify, pluggy, tomlkit, cachetools, cattrs), todas com PR mergeado
ago–nov/2026.
FrontierCode-AA e Briefcase Elo são privados (AA/Stirrup) — só referência
published.

## Compactação (estilo pi)

- `reserve = 32k` tokens; dispara quando `prompt_tokens > ctx_limit − reserve`.
- Mantém as mensagens mais recentes até `keep_recent = 32k` intactas; sumariza o
  histórico antigo pelo próprio modelo (prompt fixo em `compact.py`); fallback
  determinístico = remoção das mensagens não-system mais antigas.
- Cada compactação é um evento telemetrado (`step`, tokens antes/depois, modo).
- Suporte nativo: mini-swe-agent **não tem** (wrapper nosso); swe-agent **tem**
  (deixar gerenciar); gauntlet = agente nosso (policy própria).

## Pontuação

```
score_task = 0.50·IQ + 0.30·VEL + 0.20·TOK     (tempo pesa mais que tokens)
VEL = clamp(T_ref / T_real, 0, 1.5)            (baseline chrizzn nas mesmas tasks)
TOK = clamp(K_ref / K_real, 0, 1.5)
```

Gate de falha: task não resolvida ⇒ IQ=0 e VEL=TOK=0 (bruto continua no
relatório para auditoria). DeepSWE aceita `iq` contínuo se o verificador dér.

## Execução

1. **Baseline chrizzn** primeiro (gera T_ref/K_ref), depois Muse — mesmo conjunto
   de tasks. Zero paralelismo de inferência (np1 nos dois stacks); um run por vez.
2. DeepSWE: 3 tasks **diferentes** (não 3 reps da mesma — temp≈0 repetiria).
3. Relatório: tabela por task (IQ/VEL/TOK/score) + agregado por bench + geral +
   eventos de compactação.

## Artefatos

```
results/<modelo>/<bench>/<ts>/
  episodes.jsonl     # telemetria por task (wall, tokens, turnos, compactações, finish)
  patches/           # patches gerados
  report.md          # saída de score.py
```

## Riscos

- **Disco do guest (12 GB livres)**: imagens de task do gauntlet são pequenas
  (build das deps do repo) e DeepSWE ~0,84 GB comprimida — ok; evitar benches
  com imagens de vários GB (motivo da saída do SBL/Terminal-Bench).
- Egress da equipe: HF API 401 (CDN/resolve passa com redirect); **Docker Hub e
  ECR públicos testados e ok (2026-12-19)**.
- Muse lento: caps estourados viram `timeout` (registrado separado de `failed`).
- gauntlet: policy shipped é só `claude:<id>` → adapter próprio em `scripts/run_gauntlet_policy.py`.
- DeepSWE: runner oficial é o Pier; integração da compactação pendente (opção
  swe-agent c/ history processors vs wrapper na API do mini-swe-agent).
- Amostra pequena (3–4 tasks/bench) → relatório com IC bootstrap quando n>1.