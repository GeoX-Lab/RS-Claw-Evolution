#!/bin/bash
# Rejection-sampled SFT data collection with a resident 32B teacher.
#
# This script starts the 32B SGLang service and the OpenAI-compatible proxy once,
# then loops over questions and runs only Skills-Agent workers until each
# question reaches TARGET_SUCCESS_PER_QUESTION successful trajectories.
#
# Resume behavior:
#   Existing per-question JSONL shards under ${BATCH_DIR}/by_question/q*/sft_parts
#   are counted on startup. If a question already has TARGET_SUCCESS_PER_QUESTION
#   rows, it is skipped. New attempts are written to fresh attempt_NNNN dirs.
#   Set RUN_NAME, BATCH_DIR, RESUME_RUN_NAME, or RESUME_BATCH_DIR to continue an
#   existing run directory instead of creating a new timestamped run.
#
# Mid-plan policy:
#   By default, teacher rollouts are fixed to the mid-plan curriculum stage
#   (unguided_consolidation -> plan-mid) and do not fall back to the full plan.
#   If you explicitly want the old low-accuracy plan fallback, set
#   SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED=1 and SFT_LOW_ACCURACY_PLAN_STAGE.
# nohup bash ${REPO_ROOT:-$PWD}/training/collect_qwen3_32b_plan_sft_data.sh > ${REPO_ROOT:-$PWD}/collect.log 2>&1 &

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../slime" &>/dev/null && pwd)"
MEGATRON_ROOT="$(cd -- "${SCRIPT_DIR}/../Megatron-LM" &>/dev/null && pwd)"
SKILLS_AGENT_DIR="${REPO_ROOT}/skills_agent"

export INFER_CONDA_ENV_DIR="${INFER_CONDA_ENV_DIR:-/opt/conda/envs/openclaw-rl}"
export AGENT_CONDA_ENV_DIR="${AGENT_CONDA_ENV_DIR:-/opt/conda/envs/earth}"
INFER_PYTHON="${INFER_PYTHON:-${INFER_CONDA_ENV_DIR}/bin/python}"
AGENT_PYTHON="${AGENT_PYTHON:-${AGENT_CONDA_ENV_DIR}/bin/python}"
CONVERT_PYTHON="${CONVERT_PYTHON:-${INFER_PYTHON}}"

export CONDA_ENV_DIR="${INFER_CONDA_ENV_DIR}"
export CUDA_HOME="${CUDA_HOME:-${INFER_CONDA_ENV_DIR}}"
export PATH="${INFER_CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${INFER_CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${MEGATRON_ROOT}:${SCRIPT_DIR}:${SLIME_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}"

RESUME_RUN_NAME="${RESUME_RUN_NAME:-}"
RESUME_BATCH_DIR="${RESUME_BATCH_DIR:-}"
if [ -n "${RESUME_RUN_NAME}" ] && [ -z "${RUN_NAME:-}" ]; then
    RUN_NAME="${RESUME_RUN_NAME}"
fi
if [ -n "${RESUME_BATCH_DIR}" ] && [ -z "${BATCH_DIR:-}" ]; then
    BATCH_DIR="${RESUME_BATCH_DIR}"
fi
if [ -n "${BATCH_DIR:-}" ] && [ -z "${RUN_NAME:-}" ]; then
    RUN_NAME="$(basename "${BATCH_DIR}")"
fi
RUN_NAME="${RUN_NAME:-qwen3_32b_plan_sft_data_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${SKILLS_AGENT_DIR}/sft_data_runs}"
BATCH_DIR="${BATCH_DIR:-${RUN_ROOT}/${RUN_NAME}}"
QUESTION_ROOT="${QUESTION_ROOT:-${BATCH_DIR}/by_question}"
SFT_OUTPUT_DIR="${SFT_OUTPUT_DIR:-${BATCH_DIR}/sft}"
SFT_PARQUET="${SFT_PARQUET:-${SFT_OUTPUT_DIR}/qwen3_32b_plan_correct_sft.parquet}"
SFT_JSONL="${SFT_JSONL:-${SFT_OUTPUT_DIR}/qwen3_32b_plan_correct_sft.jsonl}"
SFT_TRAIN_PARQUET="${SFT_TRAIN_PARQUET:-${SFT_OUTPUT_DIR}/qwen3_32b_plan_correct_sft.train.parquet}"
SFT_VAL_PARQUET="${SFT_VAL_PARQUET:-${SFT_OUTPUT_DIR}/qwen3_32b_plan_correct_sft.val.parquet}"
SFT_TRAIN_JSONL="${SFT_TRAIN_JSONL:-${SFT_OUTPUT_DIR}/qwen3_32b_plan_correct_sft.train.jsonl}"
SFT_VAL_JSONL="${SFT_VAL_JSONL:-${SFT_OUTPUT_DIR}/qwen3_32b_plan_correct_sft.val.jsonl}"
LOG_DIR="${LOG_DIR:-${BATCH_DIR}/resident_service_logs}"
SGLANG_LOG_FILE="${SGLANG_LOG_FILE:-${LOG_DIR}/sglang.log}"
PROXY_LOG_FILE="${PROXY_LOG_FILE:-${LOG_DIR}/proxy.log}"
CONFIG_PATH="${CONFIG_PATH:-${LOG_DIR}/config.qwen3_32b_plan_sft_data.json}"

export RUN_NAME RUN_ROOT BATCH_DIR

# 32B teacher serving defaults. Override from the command line/env if needed.
export HF_CKPT="${HF_CKPT:-${REPO_ROOT}/models/Qwen/Qwen3-32B}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-32b}"
export RUN_LABEL="${RUN_LABEL:-Qwen3-32B-plan-sft-data}"
export CONFIG_NAME="${CONFIG_NAME:-qwen3_32b_plan_sft_data}"
export SGLANG_API_KEY="${SGLANG_API_KEY:-ollama}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
TP="${TP:-2}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-}"
if [ -n "${ROLLOUT_GPUS}" ]; then
    export CUDA_VISIBLE_DEVICES="$("${CONVERT_PYTHON}" - "${ROLLOUT_GPUS}" <<'PY'
import sys
n = max(1, int(sys.argv[1]))
print(",".join(str(i) for i in range(n)))
PY
)"
    TP="${ROLLOUT_GPUS}"
fi
export TP

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-4140}"
PROXY_BIND_HOST="${PROXY_BIND_HOST:-0.0.0.0}"
PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-30000}"
export HOST="${PROXY_BIND_HOST}"
export PORT="${PROXY_PORT}"

ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-2048}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-16384}"
ROLLOUT_MAX_PROMPT_LEN="${ROLLOUT_MAX_PROMPT_LEN:-12288}"
SGLANG_CONTEXT_LENGTH="${SGLANG_CONTEXT_LENGTH:-${ROLLOUT_MAX_CONTEXT_LEN}}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.9}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
if [ -z "${REASONING_PARSER+x}" ]; then
    REASONING_PARSER="qwen3"
fi
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen}"

PRM_MODEL_PATH="${PRM_MODEL_PATH:-${HF_CKPT}}"
PRM_M="${PRM_M:-1}"
PRM_TEMPERATURE="${PRM_TEMPERATURE:-0.0}"
PRM_MAX_NEW_TOKENS="${PRM_MAX_NEW_TOKENS:-4096}"
OPENCLAW_PRM_CONTEXT_LENGTH="${OPENCLAW_PRM_CONTEXT_LENGTH:-${SGLANG_CONTEXT_LENGTH}}"
DEFAULT_OPENCLAW_PRM_PROMPT_RESERVE_TOKENS=$((PRM_MAX_NEW_TOKENS + 64))
export OPENCLAW_PRM_CONTEXT_LENGTH
export OPENCLAW_PRM_PROMPT_RESERVE_TOKENS="${OPENCLAW_PRM_PROMPT_RESERVE_TOKENS:-${DEFAULT_OPENCLAW_PRM_PROMPT_RESERVE_TOKENS}}"
export OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS="${OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS:-2048}"

# Match the RL rollout behavior unless explicitly overridden.
export SKILLS_AGENT_TRAIN_TEMPERATURE="${SKILLS_AGENT_TRAIN_TEMPERATURE:-1.0}"
export SKILLS_AGENT_MAX_TURNS="${SKILLS_AGENT_MAX_TURNS:-30}"
export SKILLS_AGENT_MAIN_MAX_TOKENS="${SKILLS_AGENT_MAIN_MAX_TOKENS:-${ROLLOUT_MAX_RESPONSE_LEN}}"
export SKILLS_AGENT_MAIN_REQUEST_TIMEOUT_SECONDS="${SKILLS_AGENT_MAIN_REQUEST_TIMEOUT_SECONDS:-900}"
export SKILLS_AGENT_FORMAT_RETRY_TIMEOUT_SECONDS="${SKILLS_AGENT_FORMAT_RETRY_TIMEOUT_SECONDS:-900}"
export SKILLS_AGENT_SESSION_DONE_TIMEOUT_SECONDS="${SKILLS_AGENT_SESSION_DONE_TIMEOUT_SECONDS:-900}"
DEFAULT_OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS=$((SKILLS_AGENT_MAIN_MAX_TOKENS + 64))
export OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS="${OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS:-${DEFAULT_OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS}}"

# Force mid-plan-guided, full-log teacher data. The converted SFT context can
# still omit the plan hint so the small model learns the no-plan setting.
export SKILLS_AGENT_ENABLE_PLAN_HINT="${SKILLS_AGENT_ENABLE_PLAN_HINT:-1}"
export SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS="${SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS:-1000000}"
export SKILLS_AGENT_CURRICULUM_ENABLED="${SKILLS_AGENT_CURRICULUM_ENABLED:-1}"
export SKILLS_AGENT_CURRICULUM_INITIAL_STAGE="${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE:-unguided_consolidation}"
export SKILLS_AGENT_CURRICULUM_STATE_FILE="${SKILLS_AGENT_CURRICULUM_STATE_FILE:-${BATCH_DIR}/mid_plan_curriculum_state.json}"
export SKILLS_AGENT_ALLOW_CURRICULUM_PLAN_FALLBACK="${SKILLS_AGENT_ALLOW_CURRICULUM_PLAN_FALLBACK:-0}"
export SKILLS_AGENT_FAIL_ON_MISSING_CURRICULUM_PLAN="${SKILLS_AGENT_FAIL_ON_MISSING_CURRICULUM_PLAN:-1}"
export SKILLS_AGENT_LEAN_QUESTION_LOGS="${SKILLS_AGENT_LEAN_QUESTION_LOGS:-0}"
export SKILLS_AGENT_ROLLOUT_ONLY="${SKILLS_AGENT_ROLLOUT_ONLY:-0}"
export SKILLS_AGENT_SKIP_SESSION_DONE="${SKILLS_AGENT_SKIP_SESSION_DONE:-0}"
export SKILLS_AGENT_SANITIZE_TOOL_RETURN="${SKILLS_AGENT_SANITIZE_TOOL_RETURN:-1}"
export SKILLS_AGENT_REDACT_PRINT_PATHS="${SKILLS_AGENT_REDACT_PRINT_PATHS:-1}"
export SKILLS_AGENT_REQUIRE_PRINT_IN_CODE="${SKILLS_AGENT_REQUIRE_PRINT_IN_CODE:-1}"
export SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS="${SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS:-1}"
export SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS="${SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS:-1}"
export SKILLS_AGENT_TRUNCATE_OUTPUT="${SKILLS_AGENT_TRUNCATE_OUTPUT:-0}"
export SKILLS_AGENT_HARD_ABORT_ON_OBSERVATION_POLICY="${SKILLS_AGENT_HARD_ABORT_ON_OBSERVATION_POLICY:-1}"
export SKILLS_AGENT_OBSERVATION_MAX_CHARS="${SKILLS_AGENT_OBSERVATION_MAX_CHARS:-12000}"
export SKILLS_AGENT_FULL_FILELIST_MIN_ITEMS="${SKILLS_AGENT_FULL_FILELIST_MIN_ITEMS:-50}"
export SKILLS_AGENT_POLICY_ABORT_REWARD_DELTA="${SKILLS_AGENT_POLICY_ABORT_REWARD_DELTA:--0.5}"

# Proxy reward machinery is useful for session_done compatibility, but SFT
# conversion reads correctness from full worker logs.
export OPENCLAW_RECORD_ENABLED="${OPENCLAW_RECORD_ENABLED:-1}"
export OPENCLAW_RECORD_FILE="${OPENCLAW_RECORD_FILE:-${BATCH_DIR}/qwen3_32b_plan_sft_record.jsonl}"
export OPENCLAW_PRM_RECORD_FILE="${OPENCLAW_PRM_RECORD_FILE:-${BATCH_DIR}/qwen3_32b_plan_sft_prm.jsonl}"
export OPENCLAW_WAIT_FOR_SUBMISSION_RESUME="${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME:-0}"
export GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION="${GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION:-1}"
export GRPO_DEFER_REWARD_EVALUATION="${GRPO_DEFER_REWARD_EVALUATION:-1}"
export GRPO_DISABLE_DISTILL="${GRPO_DISABLE_DISTILL:-1}"
export GRPO_PRM_ENABLE="${GRPO_PRM_ENABLE:-1}"
export GRPO_AUDIT_ENABLED="${GRPO_AUDIT_ENABLED:-1}"
export GRPO_AUDIT_FILE="${GRPO_AUDIT_FILE:-${BATCH_DIR}/qwen3_32b_plan_sft_audit.jsonl}"
export GRPO_SESSION_AUDIT_FILE="${GRPO_SESSION_AUDIT_FILE:-${BATCH_DIR}/qwen3_32b_plan_sft_session_audit.jsonl}"

export DATASET="${DATASET:-${REPO_ROOT}/benchmark/train.json}"
QUESTION_IDS="${QUESTION_IDS:-}"
QUESTION_IDS_FILE="${QUESTION_IDS_FILE:-}"
TARGET_SUCCESS_PER_QUESTION="${TARGET_SUCCESS_PER_QUESTION:-100}"
MAX_ATTEMPTS_PER_QUESTION="${MAX_ATTEMPTS_PER_QUESTION:-0}" # 0 means unlimited.
ROLLOUT_GROUP_SIZE="${ROLLOUT_GROUP_SIZE:-12}"
ROLLOUT_WORKERS="${ROLLOUT_WORKERS:-2}"
export ROLLOUT_GROUP_SIZE ROLLOUT_WORKERS

CONVERT_SCRIPT="${CONVERT_SCRIPT:-${SKILLS_AGENT_DIR}/convert_rollout_to_sft.py}"
SFT_SPLIT_SCRIPT="${SFT_SPLIT_SCRIPT:-${SKILLS_AGENT_DIR}/split_sft_train_val.py}"
SFT_CORRECTNESS_KEY="${SFT_CORRECTNESS_KEY:-raw_correct}"
SFT_MAX_INVALID_ACTION_WARNINGS="${SFT_MAX_INVALID_ACTION_WARNINGS:--1}"
SFT_TRUNCATE_OBSERVATION_CHARS="${SFT_TRUNCATE_OBSERVATION_CHARS:-12000}"
SFT_PLAN_MODE="${SFT_PLAN_MODE:-none}"
SFT_MASK_BAD_ASSISTANT_TURNS="${SFT_MASK_BAD_ASSISTANT_TURNS:-1}"
SFT_VAL_RATIO="${SFT_VAL_RATIO:-0.1}"
SFT_SPLIT_SEED="${SFT_SPLIT_SEED:-20260521}"
SFT_TRAIN_ONLY_FINAL_ASSISTANT="${SFT_TRAIN_ONLY_FINAL_ASSISTANT:-0}"
SFT_ATTEMPT_JSONL_ONLY="${SFT_ATTEMPT_JSONL_ONLY:-1}"
SFT_WRITE_FINAL_PARQUET="${SFT_WRITE_FINAL_PARQUET:-1}"
SFT_FINALIZE_ONLY="${SFT_FINALIZE_ONLY:-0}"
SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED="${SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED:-0}"
SFT_LOW_ACCURACY_THRESHOLD="${SFT_LOW_ACCURACY_THRESHOLD:-0.25}"
SFT_LOW_ACCURACY_ATTEMPTS="${SFT_LOW_ACCURACY_ATTEMPTS:-3}"
SFT_LOW_ACCURACY_PLAN_STAGE="${SFT_LOW_ACCURACY_PLAN_STAGE:-unguided_consolidation}"
SFT_FORCE_FIXED_CURRICULUM_STAGE="${SFT_FORCE_FIXED_CURRICULUM_STAGE:-0}"
SFT_FINAL_JUDGE_ENABLED="${SFT_FINAL_JUDGE_ENABLED:-0}"
SFT_FINAL_JUDGE_SCRIPT="${SFT_FINAL_JUDGE_SCRIPT:-${SCRIPT_DIR}/judge_rollout_results.py}"
SFT_FINAL_JUDGE_BASE_URL="${SFT_FINAL_JUDGE_BASE_URL:-http://${PROXY_HOST}:${PROXY_PORT}/v1}"
SFT_FINAL_JUDGE_MODEL="${SFT_FINAL_JUDGE_MODEL:-${SERVED_MODEL_NAME}}"
SFT_FINAL_JUDGE_API_KEY="${SFT_FINAL_JUDGE_API_KEY:-${SGLANG_API_KEY}}"
SFT_FINAL_JUDGE_TEMPERATURE="${SFT_FINAL_JUDGE_TEMPERATURE:-${PRM_TEMPERATURE:-0.0}}"
SFT_FINAL_JUDGE_MAX_TOKENS="${SFT_FINAL_JUDGE_MAX_TOKENS:-256}"
SFT_FINAL_JUDGE_DISABLE_THINKING="${SFT_FINAL_JUDGE_DISABLE_THINKING:-1}"
SFT_FINAL_JUDGE_ALL="${SFT_FINAL_JUDGE_ALL:-0}"
SFT_FINAL_JUDGE_OUTPUT="${SFT_FINAL_JUDGE_OUTPUT:-${BATCH_DIR}/rollout_final_llm_judge_results.json}"
SFT_FINAL_JUDGE_FLIPS_OUTPUT="${SFT_FINAL_JUDGE_FLIPS_OUTPUT:-${BATCH_DIR}/rollout_gt_dataflow_pass_llm_judge_wrong.jsonl}"
SFT_FINAL_JUDGE_LOG_FILE="${SFT_FINAL_JUDGE_LOG_FILE:-${BATCH_DIR}/rollout_final_llm_judge.log}"
CLEAN_STALE_ROLLOUT_ONLY_PROCESSES_ON_START="${CLEAN_STALE_ROLLOUT_ONLY_PROCESSES_ON_START:-1}"

mkdir -p "${QUESTION_ROOT}" "${SFT_OUTPUT_DIR}" "${LOG_DIR}" "${BATCH_DIR}"

cleanup_stale_rollout_processes() {
    if [ "${CLEAN_STALE_ROLLOUT_ONLY_PROCESSES_ON_START}" != "1" ]; then
        echo "[SFT-DATA] stale process cleanup skipped: CLEAN_STALE_ROLLOUT_ONLY_PROCESSES_ON_START=${CLEAN_STALE_ROLLOUT_ONLY_PROCESSES_ON_START}"
        return 0
    fi
    echo "[SFT-DATA] cleaning stale SGLang/proxy/agent processes once before resident launch..."
    pkill -9 -f "sglang.launch_server" 2>/dev/null || true
    pkill -9 -f "rollout_reward_proxy.py" 2>/dev/null || true
    pkill -9 -f "${SKILLS_AGENT_DIR}/run_agent.py" 2>/dev/null || true
}

write_agent_config() {
    cat > "${CONFIG_PATH}" <<EOF
{
  "models": [
    {
      "config_name": "${CONFIG_NAME}",
      "model_type": "openai_chat",
      "model_name": "${SERVED_MODEL_NAME}",
      "api_key": "${SGLANG_API_KEY}",
      "client_args": {
        "base_url": "http://${PROXY_HOST}:${PROXY_PORT}/v1"
      },
      "generate_args": {
        "chat_template_kwargs": {
          "enable_thinking": false
        },
        "temperature": ${SKILLS_AGENT_TRAIN_TEMPERATURE},
        "top_p": 0.95
      }
    }
  ]
}
EOF
}

dump_runtime_logs() {
    local label="$1"
    echo "[SFT-DATA][DIAG] ${label}: SGLang log tail=${SGLANG_LOG_FILE}" >&2
    tail -n 120 "${SGLANG_LOG_FILE}" 2>/dev/null >&2 || true
    echo "[SFT-DATA][DIAG] ${label}: proxy log tail=${PROXY_LOG_FILE}" >&2
    tail -n 120 "${PROXY_LOG_FILE}" 2>/dev/null >&2 || true
}

ensure_resident_services_alive() {
    local label="$1"
    local failed=0
    if [ -z "${SGLANG_PID:-}" ] || ! kill -0 "${SGLANG_PID}" 2>/dev/null; then
        echo "[SFT-DATA][ERROR] resident SGLang backend exited during ${label}" >&2
        failed=1
    fi
    if [ -z "${PROXY_PID:-}" ] || ! kill -0 "${PROXY_PID}" 2>/dev/null; then
        echo "[SFT-DATA][ERROR] resident proxy exited during ${label}" >&2
        failed=1
    fi
    if [ "${failed}" -ne 0 ]; then
        dump_runtime_logs "${label}"
        return 1
    fi
    return 0
}

cleanup_resident_services() {
    local code=$?
    for pid in ${PROXY_PID:-} ${SGLANG_PID:-}; do
        if [ -n "${pid}" ]; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
    exit "${code}"
}

launch_resident_services() {
    if ! "${INFER_PYTHON}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang.launch_server') else 1)"; then
        echo "[SFT-DATA][FATAL] sglang.launch_server is not importable in ${INFER_CONDA_ENV_DIR}." >&2
        exit 1
    fi

    local reasoning_args=()
    if [ -n "${REASONING_PARSER}" ]; then
        reasoning_args=(--reasoning-parser "${REASONING_PARSER}")
    fi

    echo "[SFT-DATA] launching resident 32B SGLang backend..."
    PYTHONPATH="${PYTHONPATH}" \
    "${INFER_PYTHON}" -m sglang.launch_server \
        --model-path "${HF_CKPT}" \
        --host 0.0.0.0 \
        --port "${BACKEND_PORT}" \
        --tp "${TP}" \
        --dtype "${SGLANG_DTYPE}" \
        --mem-fraction-static "${MEM_FRACTION_STATIC}" \
        --context-length "${SGLANG_CONTEXT_LENGTH}" \
        "${reasoning_args[@]}" \
        --tool-call-parser "${TOOL_CALL_PARSER}" \
        > "${SGLANG_LOG_FILE}" 2>&1 &
    SGLANG_PID=$!

    until curl -sf "http://${BACKEND_HOST}:${BACKEND_PORT}/health_generate" > /dev/null; do
        echo "[SFT-DATA] waiting for resident SGLang backend..."
        tail -n 20 "${SGLANG_LOG_FILE}" 2>/dev/null || true
        sleep 5
    done

    echo "[SFT-DATA] backend is healthy, launching resident proxy..."
    PYTHONPATH="${PYTHONPATH}" \
    "${INFER_PYTHON}" "${SCRIPT_DIR}/rollout_reward_proxy.py" \
        --hf-checkpoint "${HF_CKPT}" \
        --backend-host "${BACKEND_HOST}" \
        --backend-port "${BACKEND_PORT}" \
        --prm-host "${BACKEND_HOST}" \
        --prm-port "${BACKEND_PORT}" \
        --prm-model-path "${PRM_MODEL_PATH}" \
        --prm-m "${PRM_M}" \
        --prm-temperature "${PRM_TEMPERATURE}" \
        --prm-max-new-tokens "${PRM_MAX_NEW_TOKENS}" \
        --chat-context-limit "${ROLLOUT_MAX_CONTEXT_LEN}" \
        --prm-context-limit "${OPENCLAW_PRM_CONTEXT_LENGTH}" \
        > "${PROXY_LOG_FILE}" 2>&1 &
    PROXY_PID=$!

    until curl -sf "http://${PROXY_HOST}:${PROXY_PORT}/healthz" > /dev/null; do
        echo "[SFT-DATA] waiting for resident proxy..."
        tail -n 20 "${PROXY_LOG_FILE}" 2>/dev/null || true
        sleep 3
    done
    tail -n 20 "${PROXY_LOG_FILE}" 2>/dev/null || true
}

list_question_ids() {
    "${CONVERT_PYTHON}" - "$DATASET" "$QUESTION_IDS_FILE" "$QUESTION_IDS" <<'PY'
import json
import sys
from pathlib import Path

dataset_path = Path(sys.argv[1])
question_ids_file = str(sys.argv[2] or "").strip()
question_ids_raw = str(sys.argv[3] or "").strip()
data = json.loads(dataset_path.read_text(encoding="utf-8-sig"))

all_ids = []
if isinstance(data, dict):
    if isinstance(data.get("data"), list):
        all_ids = [str(item["question_id"]) for item in data["data"] if "question_id" in item]
    else:
        for qid, question_info in data.items():
            if isinstance(question_info, dict):
                all_ids.append(str(qid))
elif isinstance(data, list):
    all_ids = [str(item["question_id"]) for item in data if "question_id" in item]
else:
    raise ValueError(f"Unsupported dataset format: {dataset_path}")

def expand(items):
    out = []
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        if "-" in item and not item.startswith("-"):
            left, right = item.split("-", 1)
            out.extend(str(i) for i in range(int(left), int(right) + 1))
        else:
            out.append(item)
    return out

target_ids = None
if question_ids_file:
    target_ids = expand(
        line.strip()
        for line in Path(question_ids_file).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
elif question_ids_raw:
    target_ids = expand(question_ids_raw.replace(",", " ").split())

if target_ids:
    target_set = set(target_ids)
    all_ids = [qid for qid in all_ids if qid in target_set]

for qid in all_ids:
    print(qid)
PY
}

build_question_shards() {
    local question_id="$1"
    local shard_dir="$2"
    "${AGENT_PYTHON}" - "$question_id" "$ROLLOUT_WORKERS" "$shard_dir" "$ROLLOUT_GROUP_SIZE" <<'PY'
import sys
from pathlib import Path

question_id = str(sys.argv[1])
num_workers = max(1, int(sys.argv[2]))
out_dir = Path(sys.argv[3])
group_size = max(1, int(sys.argv[4]))
out_dir.mkdir(parents=True, exist_ok=True)
for old in out_dir.glob("shard_*.txt"):
    old.unlink()

scheduled_question_ids = [question_id] * group_size
shards = [[] for _ in range(num_workers)]
for idx, qid in enumerate(scheduled_question_ids):
    shards[idx % num_workers].append(qid)

for idx, shard in enumerate(shards, start=1):
    if not shard:
        continue
    shard_path = out_dir / f"shard_{idx:02d}.txt"
    shard_path.write_text("\n".join(shard) + "\n", encoding="utf-8")
print(f"prepared {group_size} runs for question {question_id} across {num_workers} workers")
PY
}

count_jsonl_rows() {
    local path="$1"
    if [ ! -f "${path}" ]; then
        echo 0
        return 0
    fi
    wc -l < "${path}" | tr -d ' '
}

next_attempt_index() {
    local question_dir="$1"
    "${CONVERT_PYTHON}" - "$question_dir" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
max_idx = 0
for path in root.glob("attempt_*"):
    match = re.match(r"attempt_(\d+)$", path.name)
    if match:
        max_idx = max(max_idx, int(match.group(1)))
print(max_idx + 1)
PY
}

count_low_accuracy_attempts() {
    local question_dir="$1"
    local threshold="$2"
    "${CONVERT_PYTHON}" - "$question_dir" "$threshold" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
try:
    threshold = float(sys.argv[2])
except ValueError:
    threshold = 0.25

count = 0
for path in sorted(root.glob("attempt_*/rollout/attempt_summary.json")):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        total = int(payload.get("total", 0) or 0)
        accuracy = float(payload.get("accuracy", 0.0) or 0.0)
    except Exception:
        continue
    if total > 0 and accuracy < threshold:
        count += 1
print(count)
PY
}

write_question_curriculum_state_file() {
    local question_id="$1"
    local stage="$2"
    local state_file="$3"
    local transition_reason="${4:-sft_low_accuracy_plan_switch}"
    "${CONVERT_PYTHON}" - "$question_id" "$stage" "$state_file" "$transition_reason" <<'PY'
import json
import sys
import time
from pathlib import Path

question_id = str(sys.argv[1]).strip()
stage = str(sys.argv[2]).strip()
state_file = Path(sys.argv[3])
transition_reason = str(sys.argv[4]).strip() or "sft_low_accuracy_plan_switch"
state_file.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "version": 1,
    "updated_at": time.time(),
    "questions": {
        question_id: {
            "stage": stage,
            "effective_accuracy_ema": None,
            "guided_pass_streak": 0,
            "guided_pass_count": 0,
            "unguided_pass_streak": 0,
            "unguided_pass_count": 0,
            "zero_accuracy_streak": 0,
            "groups_seen": 0,
            "groups_seen_without_plan": 0,
            "last_transition_reason": transition_reason,
        }
    },
}
state_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY
}

curriculum_stage_plan_key() {
    case "$1" in
        guided_bootstrap)
            printf "plan"
            ;;
        unguided_consolidation)
            printf "plan-mid"
            ;;
        relative_refinement)
            printf "none"
            ;;
        *)
            printf "unknown"
            ;;
    esac
}

run_converter() {
    local run_root="$1"
    local parquet_out="$2"
    local jsonl_out="$3"
    local convert_args=(
        --run-root "${run_root}"
        --output "${parquet_out}"
        --jsonl-output "${jsonl_out}"
        --correctness-key "${SFT_CORRECTNESS_KEY}"
        --max-invalid-action-warnings "${SFT_MAX_INVALID_ACTION_WARNINGS}"
        --truncate-observation-chars "${SFT_TRUNCATE_OBSERVATION_CHARS}"
        --sft-plan-mode "${SFT_PLAN_MODE}"
    )
    if [ "${SFT_MASK_BAD_ASSISTANT_TURNS}" = "1" ]; then
        convert_args+=(--mask-bad-assistant-turns)
    fi
    if [ "${SFT_TRAIN_ONLY_FINAL_ASSISTANT}" = "1" ]; then
        convert_args+=(--train-only-final-assistant)
    fi
    if [ "${SFT_ATTEMPT_JSONL_ONLY}" = "1" ]; then
        convert_args+=(--jsonl-only)
    fi
    "${CONVERT_PYTHON}" "${CONVERT_SCRIPT}" "${convert_args[@]}"
}

merge_jsonl_parts() {
    local parts_dir="$1"
    local merged_jsonl="$2"
    mkdir -p "$(dirname "${merged_jsonl}")"
    : > "${merged_jsonl}.tmp"
    shopt -s nullglob
    for part in "${parts_dir}"/*.jsonl; do
        cat "${part}" >> "${merged_jsonl}.tmp"
    done
    shopt -u nullglob
    mv "${merged_jsonl}.tmp" "${merged_jsonl}"
}

write_final_parquet_from_jsonl() {
    local merged_jsonl="$1"
    local parquet_out="$2"
    "${CONVERT_PYTHON}" - "$merged_jsonl" "$parquet_out" <<'PY'
import json
import sys
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit("pyarrow is required to write parquet") from exc

jsonl_path = Path(sys.argv[1])
parquet_path = Path(sys.argv[2])
rows = []
if jsonl_path.is_file():
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
parquet_path.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.Table.from_pylist(rows), parquet_path)
summary = {
    "jsonl": str(jsonl_path),
    "parquet": str(parquet_path),
    "rows": len(rows),
}
parquet_path.with_suffix(parquet_path.suffix + ".summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
}

split_final_sft_train_val() {
    "${CONVERT_PYTHON}" "${SFT_SPLIT_SCRIPT}" \
        --input "${SFT_JSONL}" \
        --train-output "${SFT_TRAIN_PARQUET}" \
        --val-output "${SFT_VAL_PARQUET}" \
        --train-jsonl-output "${SFT_TRAIN_JSONL}" \
        --val-jsonl-output "${SFT_VAL_JSONL}" \
        --val-ratio "${SFT_VAL_RATIO}" \
        --seed "${SFT_SPLIT_SEED}" \
        --group-by-question
}

summarize_attempt_results() {
    local question_id="$1"
    local attempt_name="$2"
    local rollout_root="$3"
    "${CONVERT_PYTHON}" - "$question_id" "$attempt_name" "$rollout_root" <<'PY'
import json
import sys
from pathlib import Path

question_id = sys.argv[1]
attempt_name = sys.argv[2]
root = Path(sys.argv[3])
summaries = sorted(root.glob("epoch_0001/rollout/q*/worker_*/results_summary.json"))
total = correct = errors = 0
for path in summaries:
    payload = json.loads(path.read_text(encoding="utf-8"))
    total += int(payload.get("total_questions", 0) or 0)
    correct += int(payload.get("effective_correct_count", payload.get("correct_count", 0)) or 0)
    errors += int(payload.get("error_count", 0) or 0)
accuracy = correct / total if total else 0.0
summary = {
    "question_id": question_id,
    "attempt": attempt_name,
    "total": total,
    "correct": correct,
    "errors": errors,
    "accuracy": accuracy,
}
(root / "attempt_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[SFT-DATA] q{question_id} {attempt_name}: worker total={total} correct={correct} errors={errors} accuracy={accuracy:.2%}")
PY
}

run_final_llm_judge() {
    if [ "${SFT_FINAL_JUDGE_ENABLED}" != "1" ]; then
        echo "[SFT-DATA] final LLM judge skipped: SFT_FINAL_JUDGE_ENABLED=${SFT_FINAL_JUDGE_ENABLED}"
        return 0
    fi
    if [ ! -f "${SFT_FINAL_JUDGE_SCRIPT}" ]; then
        echo "[SFT-DATA][ERROR] final LLM judge script not found: ${SFT_FINAL_JUDGE_SCRIPT}" >&2
        return 1
    fi

    local judge_args=()
    if [ "${SFT_FINAL_JUDGE_DISABLE_THINKING}" = "1" ]; then
        judge_args+=(--disable-thinking)
    fi
    if [ "${SFT_FINAL_JUDGE_ALL}" = "1" ]; then
        judge_args+=(--judge-all)
    fi

    echo "[SFT-DATA] running final LLM judge before resident service cleanup"
    echo "[SFT-DATA] final LLM judge log=${SFT_FINAL_JUDGE_LOG_FILE}"
    PYTHONPATH="${MEGATRON_ROOT}:${SCRIPT_DIR}:${SLIME_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}" \
    "${CONVERT_PYTHON}" "${SFT_FINAL_JUDGE_SCRIPT}" \
        --run-root "${BATCH_DIR}" \
        --judge-base-url "${SFT_FINAL_JUDGE_BASE_URL}" \
        --judge-model "${SFT_FINAL_JUDGE_MODEL}" \
        --judge-api-key "${SFT_FINAL_JUDGE_API_KEY}" \
        --judge-temperature "${SFT_FINAL_JUDGE_TEMPERATURE}" \
        --max-tokens "${SFT_FINAL_JUDGE_MAX_TOKENS}" \
        --output "${SFT_FINAL_JUDGE_OUTPUT}" \
        --flips-output "${SFT_FINAL_JUDGE_FLIPS_OUTPUT}" \
        "${judge_args[@]}" \
        > "${SFT_FINAL_JUDGE_LOG_FILE}" 2>&1
    tail -n 30 "${SFT_FINAL_JUDGE_LOG_FILE}" 2>/dev/null || true
    echo "[SFT-DATA] final LLM judge results=${SFT_FINAL_JUDGE_OUTPUT}"
    echo "[SFT-DATA] GT+dataflow pass but LLM judge wrong=${SFT_FINAL_JUDGE_FLIPS_OUTPUT}"
}

refresh_question_accepted_jsonl_files() {
    shopt -s nullglob
    for parts_dir in "${QUESTION_ROOT}"/q*/sft_parts; do
        local qdir
        qdir="$(dirname "${parts_dir}")"
        local qname
        qname="$(basename "${qdir}")"
        merge_jsonl_parts "${parts_dir}" "${qdir}/${qname}_accepted.jsonl"
    done
    shopt -u nullglob
}

finalize_sft_outputs() {
    refresh_question_accepted_jsonl_files

    : > "${SFT_JSONL}.tmp"
    shopt -s nullglob
    for q_jsonl in "${QUESTION_ROOT}"/q*/q*_accepted.jsonl; do
        cat "${q_jsonl}" >> "${SFT_JSONL}.tmp"
    done
    shopt -u nullglob
    mv "${SFT_JSONL}.tmp" "${SFT_JSONL}"

    if [ "${SFT_WRITE_FINAL_PARQUET}" != "1" ]; then
        echo "[SFT-DATA] final parquet/split skipped: SFT_WRITE_FINAL_PARQUET=${SFT_WRITE_FINAL_PARQUET}"
        echo "[SFT-DATA] jsonl:    ${SFT_JSONL}"
        return 0
    fi

    write_final_parquet_from_jsonl "${SFT_JSONL}" "${SFT_PARQUET}"
    split_final_sft_train_val

    echo "[SFT-DATA] parquet: ${SFT_PARQUET}"
    echo "[SFT-DATA] jsonl:    ${SFT_JSONL}"
    echo "[SFT-DATA] train parquet: ${SFT_TRAIN_PARQUET}"
    echo "[SFT-DATA] val parquet:   ${SFT_VAL_PARQUET}"
}

run_agent_attempt() {
    local question_id="$1"
    local attempt="$2"
    local rollout_root="$3"
    local curriculum_state_file="${4:-${SKILLS_AGENT_CURRICULUM_STATE_FILE}}"
    local curriculum_initial_stage="${5:-${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE}}"
    local question_dir="${rollout_root}/epoch_0001/rollout/q${question_id}"
    local shard_dir="${question_dir}/shards"

    mkdir -p "${question_dir}"
    build_question_shards "${question_id}" "${shard_dir}" > "${question_dir}/shards.log"

    echo "[SFT-DATA] q${question_id}: ${attempt} launching ${ROLLOUT_GROUP_SIZE} runs across ${ROLLOUT_WORKERS} workers"
    echo "[SFT-DATA] q${question_id}: ${attempt} curriculum_state_file=${curriculum_state_file} initial_stage=${curriculum_initial_stage} plan_key=$(curriculum_stage_plan_key "${curriculum_initial_stage}")"
    local pids=()
    local worker_idx=0
    shopt -s nullglob
    for shard_file in "${shard_dir}"/shard_*.txt; do
        if [ ! -s "${shard_file}" ]; then
            continue
        fi
        worker_idx=$((worker_idx + 1))
        local worker_name
        worker_name="$(printf "worker_%02d" "${worker_idx}")"
        local worker_dir="${question_dir}/${worker_name}"
        local log_path="${question_dir}/${worker_name}.log"
        mkdir -p "${worker_dir}"

        CONDA_ENV_DIR="${AGENT_CONDA_ENV_DIR}" \
        CUDA_HOME="${AGENT_CONDA_ENV_DIR}" \
        PATH="${AGENT_CONDA_ENV_DIR}/bin:${PATH}" \
        LD_LIBRARY_PATH="${AGENT_CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}" \
        SKILLS_AGENT_CURRENT_EPOCH="1" \
        SKILLS_AGENT_CURRICULUM_STATE_FILE="${curriculum_state_file}" \
        SKILLS_AGENT_CURRICULUM_INITIAL_STAGE="${curriculum_initial_stage}" \
        "${AGENT_PYTHON}" "${SKILLS_AGENT_DIR}/run_agent.py" \
            --dataset "${DATASET}" \
            --config "${CONFIG_PATH}" \
            --batch_dir "${worker_dir}" \
            --question_ids_file "${shard_file}" \
            > "${log_path}" 2>&1 &
        pids+=("$!")
        local shard_count
        shard_count="$(wc -l < "${shard_file}")"
        echo "[SFT-DATA] q${question_id}: ${attempt} ${worker_name} started, runs=${shard_count}, log=${log_path}"
    done
    shopt -u nullglob

    if [ "${#pids[@]}" -eq 0 ]; then
        echo "[SFT-DATA][ERROR] q${question_id}: no runnable shards" >&2
        return 1
    fi

    local failed=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            failed=1
        fi
        if ! ensure_resident_services_alive "q${question_id} ${attempt} worker wait"; then
            failed=1
            break
        fi
    done
    if [ "${failed}" -ne 0 ]; then
        for pid in "${pids[@]}"; do
            kill "${pid}" 2>/dev/null || true
        done
        dump_runtime_logs "q${question_id} ${attempt} worker failure"
        return 1
    fi

    summarize_attempt_results "${question_id}" "${attempt}" "${rollout_root}"
}

echo "============================================================"
echo "[SFT-DATA] resident 32B teacher + per-question rejection sampling"
echo "[SFT-DATA] teacher hf ckpt: ${HF_CKPT}"
echo "[SFT-DATA] served model: ${SERVED_MODEL_NAME}"
echo "[SFT-DATA] dataset: ${DATASET}"
echo "[SFT-DATA] run name: ${RUN_NAME}"
echo "[SFT-DATA] batch dir: ${BATCH_DIR}"
echo "[SFT-DATA] question root: ${QUESTION_ROOT}"
echo "[SFT-DATA] config: ${CONFIG_PATH}"
echo "[SFT-DATA] target success/question: ${TARGET_SUCCESS_PER_QUESTION}"
echo "[SFT-DATA] rollout group size/attempt: ${ROLLOUT_GROUP_SIZE}"
echo "[SFT-DATA] rollout workers: ${ROLLOUT_WORKERS}"
echo "[SFT-DATA] rollout gpu visible devices: ${CUDA_VISIBLE_DEVICES}"
echo "[SFT-DATA] tensor parallel size: ${TP}"
echo "[SFT-DATA] backend: http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "[SFT-DATA] proxy: http://${PROXY_HOST}:${PROXY_PORT}/v1"
echo "[SFT-DATA] plan hint enabled: ${SKILLS_AGENT_ENABLE_PLAN_HINT}"
echo "[SFT-DATA] teacher curriculum initial stage: ${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE} plan_key=$(curriculum_stage_plan_key "${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE}")"
echo "[SFT-DATA] teacher curriculum state: ${SKILLS_AGENT_CURRICULUM_STATE_FILE}"
echo "[SFT-DATA] allow curriculum plan fallback: ${SKILLS_AGENT_ALLOW_CURRICULUM_PLAN_FALLBACK}"
echo "[SFT-DATA] fail on missing curriculum plan: ${SKILLS_AGENT_FAIL_ON_MISSING_CURRICULUM_PLAN}"
echo "[SFT-DATA] force fixed curriculum stage: ${SFT_FORCE_FIXED_CURRICULUM_STAGE}"
echo "[SFT-DATA] converter sft plan mode: ${SFT_PLAN_MODE}"
echo "[SFT-DATA] converter mask bad assistant turns: ${SFT_MASK_BAD_ASSISTANT_TURNS}"
echo "[SFT-DATA] attempt jsonl-only conversion: ${SFT_ATTEMPT_JSONL_ONLY}"
echo "[SFT-DATA] final parquet/split enabled: ${SFT_WRITE_FINAL_PARQUET}"
echo "[SFT-DATA] finalize-only mode: ${SFT_FINALIZE_ONLY}"
echo "[SFT-DATA] final LLM judge enabled: ${SFT_FINAL_JUDGE_ENABLED}"
echo "[SFT-DATA] final LLM judge model: ${SFT_FINAL_JUDGE_MODEL}"
echo "[SFT-DATA] final LLM judge all episodes: ${SFT_FINAL_JUDGE_ALL}"
echo "[SFT-DATA] final LLM judge output: ${SFT_FINAL_JUDGE_OUTPUT}"
echo "[SFT-DATA] low-accuracy per-question plan switch: enabled=${SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED} threshold=${SFT_LOW_ACCURACY_THRESHOLD} attempts=${SFT_LOW_ACCURACY_ATTEMPTS} stage=${SFT_LOW_ACCURACY_PLAN_STAGE}"
echo "[SFT-DATA] train/val split: val_ratio=${SFT_VAL_RATIO} seed=${SFT_SPLIT_SEED}"
echo "[SFT-DATA] temperature: ${SKILLS_AGENT_TRAIN_TEMPERATURE}"
echo "[SFT-DATA] thinking disabled: true (chat_template_kwargs.enable_thinking=false)"
echo "[SFT-DATA] final sft parquet: ${SFT_PARQUET}"
echo "============================================================"

if [ "${SFT_FINALIZE_ONLY}" = "1" ]; then
    finalize_sft_outputs
    if [ "${SFT_FINAL_JUDGE_ENABLED}" = "1" ]; then
        echo "[SFT-DATA][WARN] final LLM judge skipped in finalize-only mode because no resident service is launched" >&2
    fi
    echo "[SFT-DATA] finalize-only finished"
    exit 0
fi

cleanup_stale_rollout_processes
write_agent_config
trap cleanup_resident_services EXIT INT TERM
launch_resident_services

mapfile -t COLLECT_QUESTION_IDS < <(list_question_ids)
if [ "${#COLLECT_QUESTION_IDS[@]}" -eq 0 ]; then
    echo "[SFT-DATA][ERROR] no questions selected" >&2
    exit 1
fi

for qid in "${COLLECT_QUESTION_IDS[@]}"; do
    qdir="${QUESTION_ROOT}/q${qid}"
    parts_dir="${qdir}/sft_parts"
    q_jsonl="${qdir}/q${qid}_accepted.jsonl"
    mkdir -p "${parts_dir}"
    merge_jsonl_parts "${parts_dir}" "${q_jsonl}"
    accepted="$(count_jsonl_rows "${q_jsonl}")"
    echo "[SFT-DATA] q${qid}: accepted=${accepted}/${TARGET_SUCCESS_PER_QUESTION}"

    attempt="$(next_attempt_index "${qdir}")"
    while [ "${accepted}" -lt "${TARGET_SUCCESS_PER_QUESTION}" ]; do
        if [ "${MAX_ATTEMPTS_PER_QUESTION}" -gt 0 ] && [ "${attempt}" -gt "${MAX_ATTEMPTS_PER_QUESTION}" ]; then
            echo "[SFT-DATA][WARN] q${qid}: hit MAX_ATTEMPTS_PER_QUESTION=${MAX_ATTEMPTS_PER_QUESTION}, accepted=${accepted}" >&2
            break
        fi

        attempt_name="$(printf "attempt_%04d" "${attempt}")"
        attempt_dir="${qdir}/${attempt_name}"
        attempt_rollout_dir="${attempt_dir}/rollout"
        attempt_sft_dir="${attempt_dir}/sft"
        attempt_jsonl="${parts_dir}/${attempt_name}.jsonl"
        attempt_parquet="${attempt_sft_dir}/${attempt_name}.parquet"
        attempt_curriculum_state_file="${SKILLS_AGENT_CURRICULUM_STATE_FILE}"
        attempt_curriculum_initial_stage="${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE}"
        low_accuracy_attempts="$(count_low_accuracy_attempts "${qdir}" "${SFT_LOW_ACCURACY_THRESHOLD}")"
        if [ "${SFT_FORCE_FIXED_CURRICULUM_STAGE}" = "1" ]; then
            attempt_curriculum_state_file="${attempt_dir}/curriculum_state.fixed_${attempt_curriculum_initial_stage}.json"
            write_question_curriculum_state_file "${qid}" "${attempt_curriculum_initial_stage}" "${attempt_curriculum_state_file}" "sft_fixed_curriculum_stage"
            echo "[SFT-DATA] q${qid}: low_accuracy_attempts=${low_accuracy_attempts}/${SFT_LOW_ACCURACY_ATTEMPTS}; fixed curriculum stage=${attempt_curriculum_initial_stage} plan_key=$(curriculum_stage_plan_key "${attempt_curriculum_initial_stage}") for ${attempt_name}; low-accuracy plan switch disabled, no fallback to plan"
        elif [ "${SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED}" = "1" ] && [ "${low_accuracy_attempts}" -ge "${SFT_LOW_ACCURACY_ATTEMPTS}" ]; then
            attempt_curriculum_state_file="${attempt_dir}/curriculum_state.low_accuracy_plan.json"
            attempt_curriculum_initial_stage="${SFT_LOW_ACCURACY_PLAN_STAGE}"
            write_question_curriculum_state_file "${qid}" "${SFT_LOW_ACCURACY_PLAN_STAGE}" "${attempt_curriculum_state_file}" "sft_low_accuracy_plan_switch"
            echo "[SFT-DATA] q${qid}: low_accuracy_attempts=${low_accuracy_attempts}/${SFT_LOW_ACCURACY_ATTEMPTS} with accuracy<${SFT_LOW_ACCURACY_THRESHOLD}; using per-question curriculum stage=${SFT_LOW_ACCURACY_PLAN_STAGE} plan_key=$(curriculum_stage_plan_key "${SFT_LOW_ACCURACY_PLAN_STAGE}") for ${attempt_name}"
        else
            echo "[SFT-DATA] q${qid}: low_accuracy_attempts=${low_accuracy_attempts}/${SFT_LOW_ACCURACY_ATTEMPTS}; keeping configured curriculum stage=${attempt_curriculum_initial_stage} plan_key=$(curriculum_stage_plan_key "${attempt_curriculum_initial_stage}") for ${attempt_name}"
        fi
        echo "[SFT-DATA] q${qid}: starting ${attempt_name}, current accepted=${accepted}"

        mkdir -p "${attempt_sft_dir}" "${attempt_rollout_dir}"
        run_agent_attempt "${qid}" "${attempt_name}" "${attempt_rollout_dir}" "${attempt_curriculum_state_file}" "${attempt_curriculum_initial_stage}"
        run_converter "${attempt_rollout_dir}" "${attempt_parquet}" "${attempt_jsonl}"
        merge_jsonl_parts "${parts_dir}" "${q_jsonl}"
        accepted="$(count_jsonl_rows "${q_jsonl}")"
        echo "[SFT-DATA] q${qid}: after ${attempt_name}, accepted=${accepted}/${TARGET_SUCCESS_PER_QUESTION}"
        attempt=$((attempt + 1))
    done
done

finalize_sft_outputs
run_final_llm_judge

echo "[SFT-DATA] finished"
echo "[SFT-DATA] slime SFT args:"
echo "  --rollout-function-path slime.rollout.sft_rollout.generate_rollout"
echo "  --prompt-data ${SFT_TRAIN_PARQUET}"
echo "  --input-key messages"
echo "  --loss-type sft_loss"
