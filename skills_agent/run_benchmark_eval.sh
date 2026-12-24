#!/bin/bash

set -euo pipefail

export CONDA_ENV_DIR="${CONDA_ENV_DIR:-/opt/conda/envs/earth}"
export CUDA_HOME="${CUDA_HOME:-${CONDA_ENV_DIR}}"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

# Tasks without per-question data are skipped by run_agent.load_questions(), so the full
# question.json yields the 188 executable workflows used in the paper.
DATASET="${DATASET:-${REPO_ROOT}/benchmark/question.json}"
CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/config.json}"
QUESTION_IDS_FILE="${QUESTION_IDS_FILE:-}"
QUESTION_IDS="${QUESTION_IDS:-}"
RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/benchmark_eval}"
RUN_NAME="${RUN_NAME:-benchmark_$(date +%Y%m%d_%H%M%S)}"
BATCH_DIR="${BATCH_DIR:-${RUN_ROOT}/${RUN_NAME}}"

export SKILLS_AGENT_EVAL_TEMPERATURE="${SKILLS_AGENT_EVAL_TEMPERATURE:-0.1}"
export SKILLS_AGENT_MAIN_REQUEST_TIMEOUT_SECONDS="${SKILLS_AGENT_MAIN_REQUEST_TIMEOUT_SECONDS:-900}"
export SKILLS_AGENT_FORMAT_RETRY_TIMEOUT_SECONDS="${SKILLS_AGENT_FORMAT_RETRY_TIMEOUT_SECONDS:-900}"
export SKILLS_AGENT_SESSION_DONE_TIMEOUT_SECONDS="${SKILLS_AGENT_SESSION_DONE_TIMEOUT_SECONDS:-900}"

mkdir -p "${BATCH_DIR}"

CMD=(
  python "${SCRIPT_DIR}/run_agent.py"
  --dataset "${DATASET}"
  --config "${CONFIG_PATH}"
  --is_eval
  --batch_dir "${BATCH_DIR}"
)

if [ -n "${QUESTION_IDS_FILE}" ]; then
  CMD+=(--question_ids_file "${QUESTION_IDS_FILE}")
fi

if [ -n "${QUESTION_IDS}" ]; then
  # shellcheck disable=SC2206
  QUESTION_ID_ARGS=(${QUESTION_IDS})
  CMD+=(--question_ids "${QUESTION_ID_ARGS[@]}")
fi

echo "============================================================"
echo "[BENCHMARK] Pure inference / no training mode"
echo "[BENCHMARK] Dataset: ${DATASET}"
echo "[BENCHMARK] Config: ${CONFIG_PATH}"
echo "[BENCHMARK] Output: ${BATCH_DIR}"
echo "[BENCHMARK] Eval temperature: ${SKILLS_AGENT_EVAL_TEMPERATURE}"
echo "[BENCHMARK] Reminder: make sure the inference server in config.json is already running."
echo "============================================================"

"${CMD[@]}"

python - "${BATCH_DIR}/results_summary.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
summary = json.loads(path.read_text(encoding="utf-8"))
print(
    "[BENCHMARK] accuracy={:.4f} correct={}/{} errors={} elapsed={}s".format(
        summary.get("accuracy", 0.0),
        summary.get("correct_count", 0),
        summary.get("total_questions", 0),
        summary.get("error_count", 0),
        summary.get("total_elapsed_seconds", 0),
    )
)
print(f"[BENCHMARK] summary={path}")
PY
