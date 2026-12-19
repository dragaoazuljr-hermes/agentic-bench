#!/usr/bin/env bash
# DeepSWE (long-horizon) via Pier + mini-swe-agent → endpoint OpenAI-compatible.
#
# O mini-swe-agent NÃO tem compactação nativa (histórico linear por design).
# Para o run oficial, ver PLANO.md fase 1: duas opções —
#   a) swe-agent (tem history processors) com prompt template DeepSWE; ou
#   b) wrapper python sobre a API do mini-swe-agent injetando CompactionPolicy.
# Este script usa a opção (a) via Pier quando disponível, caindo para mini-swe-agent.
#
# Uso: ./scripts/run_deepsw.sh <model-key: chrizzn|muse> [n_tasks]
set -euo pipefail
MODEL_KEY="${1:-chrizzn}"
N="${2:-3}"
BASE_URL="http://127.0.0.1:5000/v1"
MODEL="qwen4-35b-a3b"
case "$MODEL_KEY" in
  muse) BASE_URL="http://192.168.0.14:5000/v1"; MODEL="/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" ;;
  chrizzn) ;;
  *) echo "model-key inválido: $MODEL_KEY" >&2; exit 2 ;;
esac

# prerequisite: git clone https://github.com/datacurve-ai/deep-swe (tasks) +
#             uv tool install git+https://github.com/datacurve-ai/pier
TASKS_DIR="${DEEPSW_TASKS:-$HOME/deep-swe/tasks}"
OUT="results/${MODEL_KEY}/deepswe/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"

echo "== DeepSWE run: model=$MODEL_KEY tasks_dir=$TASKS_DIR n=$N out=$OUT"
echo "NOTE: compactação pendente de integração (PLANO.md fase 1) — não rodar ainda."
# pier run -p "$TASKS_DIR" --agent mini-swe-agent \
#   --model "openai/${MODEL}" --base-url "$BASE_URL" \
#   --n-tasks "$N" --output-dir "$OUT"
exit 0