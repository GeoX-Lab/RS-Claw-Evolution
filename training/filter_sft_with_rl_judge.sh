#!/bin/bash
# Bash launcher for training/filter_sft_with_rl_judge.py.
#
# Usage:
#   bash training/filter_sft_with_rl_judge.sh INPUT_JSONL_OR_PARQUET [OUTPUT_JSONL]
#
# Or via env:
#   SFT_INPUT=/path/to/train.jsonl \
#   SFT_OUTPUT=/path/to/train.rl_judged.jsonl \
#   bash training/filter_sft_with_rl_judge.sh
#
# Default policy is strict: judge existing raw-correct SFT rows and keep only
# explicit grounded trajectories with final judge score \boxed{1}.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../slime" &>/dev/null && pwd)"
MEGATRON_ROOT="$(cd -- "${SCRIPT_DIR}/../Megatron-LM" &>/dev/null && pwd)"

export INFER_CONDA_ENV_DIR="${INFER_CONDA_ENV_DIR:-${CONDA_ENV_DIR:-/opt/conda/envs/openclaw-rl}}"
export CONDA_ENV_DIR="${CONDA_ENV_DIR:-${INFER_CONDA_ENV_DIR}}"
export CUDA_HOME="${CUDA_HOME:-${INFER_CONDA_ENV_DIR}}"
export PATH="${INFER_CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${INFER_CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${MEGATRON_ROOT}:${SCRIPT_DIR}:${SLIME_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ENV_DIR}/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="${PYTHON_BIN_FALLBACK:-python3}"
fi
INFER_PYTHON="${INFER_PYTHON:-${PYTHON_BIN}}"

SFT_INPUT="${1:-${SFT_INPUT:-}}"
SFT_OUTPUT="${2:-${SFT_OUTPUT:-}}"
if [ -n "${SFT_OUTPUT}" ]; then
    SFT_OUTPUT_WAS_SET=1
else
    SFT_OUTPUT_WAS_SET=0
fi

if [ -z "${SFT_INPUT}" ]; then
    cat >&2 <<EOF
[SFT-JUDGE][ERROR] missing input SFT jsonl/parquet.

Usage:
  bash ${BASH_SOURCE[0]} INPUT_JSONL_OR_PARQUET [OUTPUT_JSONL]

Or:
  SFT_INPUT=/path/to/train.jsonl SFT_OUTPUT=/path/to/train.rl_judged.jsonl bash ${BASH_SOURCE[0]}
EOF
    exit 1
fi

ORIGINAL_SFT_INPUT="${SFT_INPUT}"
if [ -d "${SFT_INPUT}" ]; then
    input_dir_abs="$(cd -- "${SFT_INPUT}" &>/dev/null && pwd)"
    input_dir_name="$(basename -- "${input_dir_abs}")"
    if [ "${input_dir_name}" = "by_question" ]; then
        run_dir="$(dirname -- "${input_dir_abs}")"
        merged_output_dir="${run_dir}/sft"
    else
        merged_output_dir="${input_dir_abs}"
    fi
    mkdir -p "${merged_output_dir}"

    SFT_MERGED_INPUT="${SFT_MERGED_INPUT:-${merged_output_dir}/qwen3_32b_plan_correct_sft.merged_from_by_question.jsonl}"
    : > "${SFT_MERGED_INPUT}.tmp"

    merged_count=0
    shopt -s nullglob
    accepted_parts=("${input_dir_abs}"/q*/q*_accepted.jsonl)
    if [ "${#accepted_parts[@]}" -gt 0 ]; then
        for part in "${accepted_parts[@]}"; do
            cat "${part}" >> "${SFT_MERGED_INPUT}.tmp"
            merged_count=$((merged_count + 1))
        done
        merge_source="q*_accepted.jsonl"
    else
        sft_parts=("${input_dir_abs}"/q*/sft_parts/*.jsonl)
        for part in "${sft_parts[@]}"; do
            cat "${part}" >> "${SFT_MERGED_INPUT}.tmp"
            merged_count=$((merged_count + 1))
        done
        merge_source="sft_parts/*.jsonl"
    fi
    shopt -u nullglob

    if [ "${merged_count}" -eq 0 ]; then
        rm -f "${SFT_MERGED_INPUT}.tmp"
        echo "[SFT-JUDGE][ERROR] no SFT jsonl shards found under directory input: ${ORIGINAL_SFT_INPUT}" >&2
        echo "[SFT-JUDGE][HINT] Expected ${ORIGINAL_SFT_INPUT}/q*/q*_accepted.jsonl or ${ORIGINAL_SFT_INPUT}/q*/sft_parts/*.jsonl" >&2
        exit 1
    fi

    mv "${SFT_MERGED_INPUT}.tmp" "${SFT_MERGED_INPUT}"
    SFT_INPUT="${SFT_MERGED_INPUT}"
    if [ "${SFT_OUTPUT_WAS_SET}" != "1" ]; then
        SFT_OUTPUT="${merged_output_dir}/qwen3_32b_plan_correct_sft.rl_judged.jsonl"
    fi
    echo "[SFT-JUDGE] directory input detected: ${ORIGINAL_SFT_INPUT}"
    echo "[SFT-JUDGE] merged ${merged_count} ${merge_source} files into: ${SFT_INPUT}"
fi

if [ -z "${SFT_OUTPUT}" ]; then
    input_dir="$(dirname -- "${SFT_INPUT}")"
    input_base="$(basename -- "${SFT_INPUT}")"
    input_stem="${input_base%.*}"
    SFT_OUTPUT="${input_dir}/${input_stem}.rl_judged.jsonl"
fi

output_dir="$(dirname -- "${SFT_OUTPUT}")"
output_base="$(basename -- "${SFT_OUTPUT}")"
output_stem="${output_base%.*}"

SFT_AUDIT_OUTPUT="${SFT_AUDIT_OUTPUT:-${output_dir}/${output_stem}.judge_audit.jsonl}"
SFT_SUMMARY_OUTPUT="${SFT_SUMMARY_OUTPUT:-${output_dir}/${output_stem}.summary.json}"

# Set SFT_PARQUET_OUTPUT=0 to skip parquet. Otherwise we write a parquet mirror
# next to the filtered JSONL by default.
SFT_PARQUET_OUTPUT="${SFT_PARQUET_OUTPUT:-${output_dir}/${output_stem}.parquet}"
if [ "${SFT_PARQUET_OUTPUT}" = "0" ] || [ "${SFT_PARQUET_OUTPUT}" = "none" ]; then
    SFT_PARQUET_OUTPUT=""
fi

JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://127.0.0.1:30000/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-qwen3-32b}"
JUDGE_API_KEY="${JUDGE_API_KEY:-ollama}"
JUDGE_TEMPERATURE="${JUDGE_TEMPERATURE:-0.0}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-256}"
JUDGE_REQUEST_RETRIES="${JUDGE_REQUEST_RETRIES:-3}"
JUDGE_RETRY_SLEEP_SECONDS="${JUDGE_RETRY_SLEEP_SECONDS:-2.0}"
JUDGE_REQUEST_TIMEOUT_SECONDS="${JUDGE_REQUEST_TIMEOUT_SECONDS:-900}"
JUDGE_MAX_HISTORY_TURNS="${JUDGE_MAX_HISTORY_TURNS:-6}"
SFT_JUDGE_FULL_HISTORY="${SFT_JUDGE_FULL_HISTORY:-1}"
SFT_JUDGE_INCLUDE_GTCODE="${SFT_JUDGE_INCLUDE_GTCODE:-1}"
JUDGE_BASE_URL_NO_SLASH="${JUDGE_BASE_URL%/}"
JUDGE_HEALTH_URL_DEFAULT="${JUDGE_BASE_URL_NO_SLASH%/v1}/healthz"
JUDGE_HEALTH_URL="${JUDGE_HEALTH_URL:-${JUDGE_HEALTH_URL_DEFAULT}}"
JUDGE_BASE_HOSTPORT="${JUDGE_BASE_URL#http://}"
JUDGE_BASE_HOSTPORT="${JUDGE_BASE_HOSTPORT#https://}"
JUDGE_BASE_HOSTPORT="${JUDGE_BASE_HOSTPORT%%/*}"
if [[ "${JUDGE_BASE_HOSTPORT}" == *:* ]]; then
    JUDGE_BASE_PORT="${JUDGE_BASE_HOSTPORT##*:}"
else
    JUDGE_BASE_PORT=""
fi

# Match the SFT data collector's resident 32B teacher/proxy launch path.
# If the judge endpoint is down, the launcher can start:
#   1) SGLang backend on BACKEND_PORT
#   2) rollout_reward_proxy.py on PROXY_PORT, exposing /v1/chat/completions
SFT_JUDGE_AUTO_START="${SFT_JUDGE_AUTO_START:-1}"
HF_CKPT="${HF_CKPT:-${REPO_ROOT}/models/Qwen/Qwen3-32B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${JUDGE_MODEL}}"
SGLANG_API_KEY="${SGLANG_API_KEY:-${JUDGE_API_KEY}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
TP="${TP:-2}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-4140}"
PROXY_BIND_HOST="${PROXY_BIND_HOST:-0.0.0.0}"
PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-30000}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-32768}"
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
export CUDA_VISIBLE_DEVICES HF_CKPT SERVED_MODEL_NAME SGLANG_API_KEY
export HOST="${PROXY_BIND_HOST}"
export PORT="${PROXY_PORT}"
export OPENCLAW_RECORD_ENABLED="${OPENCLAW_RECORD_ENABLED:-0}"
export GRPO_AUDIT_ENABLED="${GRPO_AUDIT_ENABLED:-0}"
export OPENCLAW_WAIT_FOR_SUBMISSION_RESUME="${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME:-0}"
export GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION="${GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION:-1}"
export GRPO_DEFER_REWARD_EVALUATION="${GRPO_DEFER_REWARD_EVALUATION:-1}"
export GRPO_DISABLE_DISTILL="${GRPO_DISABLE_DISTILL:-1}"
export GRPO_PRM_ENABLE="${GRPO_PRM_ENABLE:-1}"
export OPENCLAW_PRM_CONTEXT_LENGTH

SFT_CANDIDATE_CORRECTNESS_KEY="${SFT_CANDIDATE_CORRECTNESS_KEY:-raw_correct}"
SFT_PASS_SCORE_MIN="${SFT_PASS_SCORE_MIN:-1}"
SFT_UNKNOWN_POLICY="${SFT_UNKNOWN_POLICY:-drop}"
SFT_START_INDEX="${SFT_START_INDEX:-1}"
SFT_MAX_SAMPLES="${SFT_MAX_SAMPLES:-0}"
SFT_PROGRESS_EVERY="${SFT_PROGRESS_EVERY:-20}"
SFT_DISABLE_THINKING="${SFT_DISABLE_THINKING:-1}"
SFT_DRY_RUN="${SFT_DRY_RUN:-0}"
SFT_APPEND_JUDGE_METADATA="${SFT_APPEND_JUDGE_METADATA:-1}"
SFT_JUDGE_PREFLIGHT="${SFT_JUDGE_PREFLIGHT:-1}"
SFT_JUDGE_FAIL_FAST_ON_REQUEST_ERROR="${SFT_JUDGE_FAIL_FAST_ON_REQUEST_ERROR:-1}"
SFT_JUDGE_DISABLE_ENV_PROXIES="${SFT_JUDGE_DISABLE_ENV_PROXIES:-1}"
if [ "${SFT_JUDGE_DISABLE_ENV_PROXIES}" = "1" ]; then
    export NO_PROXY="127.0.0.1,localhost,::1,${NO_PROXY:-}"
    export no_proxy="${NO_PROXY}"
fi

mkdir -p "${output_dir}"

SFT_JUDGE_LOG_DIR="${SFT_JUDGE_LOG_DIR:-${output_dir}/judge_service_logs}"
SFT_JUDGE_SGLANG_LOG_FILE="${SFT_JUDGE_SGLANG_LOG_FILE:-${SFT_JUDGE_LOG_DIR}/sglang.log}"
SFT_JUDGE_PROXY_LOG_FILE="${SFT_JUDGE_PROXY_LOG_FILE:-${SFT_JUDGE_LOG_DIR}/proxy.log}"
mkdir -p "${SFT_JUDGE_LOG_DIR}"

curl_probe() {
    local url="$1"
    local curl_args=(-fsS --max-time 10)
    if [ "${SFT_JUDGE_DISABLE_ENV_PROXIES}" = "1" ]; then
        curl_args+=(--noproxy '*')
    fi
    curl "${curl_args[@]}" "${url}" >/dev/null
}

dump_judge_service_logs() {
    local label="$1"
    echo "[SFT-JUDGE][DIAG] ${label}: SGLang log tail=${SFT_JUDGE_SGLANG_LOG_FILE}" >&2
    tail -n 120 "${SFT_JUDGE_SGLANG_LOG_FILE}" 2>/dev/null >&2 || true
    echo "[SFT-JUDGE][DIAG] ${label}: proxy log tail=${SFT_JUDGE_PROXY_LOG_FILE}" >&2
    tail -n 120 "${SFT_JUDGE_PROXY_LOG_FILE}" 2>/dev/null >&2 || true
}

cleanup_judge_services() {
    local code=$?
    if [ "${SFT_JUDGE_KEEP_SERVICE_ALIVE:-0}" = "1" ]; then
        echo "[SFT-JUDGE] keeping auto-started judge service alive: backend_pid=${SFT_JUDGE_SGLANG_PID:-} proxy_pid=${SFT_JUDGE_PROXY_PID:-}"
        exit "${code}"
    fi
    for pid in ${SFT_JUDGE_PROXY_PID:-} ${SFT_JUDGE_SGLANG_PID:-}; do
        if [ -n "${pid}" ]; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    exit "${code}"
}

launch_judge_services() {
    if ! "${INFER_PYTHON}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang.launch_server') else 1)"; then
        echo "[SFT-JUDGE][FATAL] sglang.launch_server is not importable in ${INFER_CONDA_ENV_DIR}." >&2
        exit 1
    fi
    if [ ! -f "${SCRIPT_DIR}/rollout_reward_proxy.py" ]; then
        echo "[SFT-JUDGE][FATAL] proxy script not found: ${SCRIPT_DIR}/rollout_reward_proxy.py" >&2
        exit 1
    fi

    local reasoning_args=()
    if [ -n "${REASONING_PARSER}" ]; then
        reasoning_args=(--reasoning-parser "${REASONING_PARSER}")
    fi

    if curl_probe "http://${BACKEND_HOST}:${BACKEND_PORT}/health_generate"; then
        echo "[SFT-JUDGE] reusing existing healthy SGLang backend: http://${BACKEND_HOST}:${BACKEND_PORT}"
    else
        echo "[SFT-JUDGE] auto-starting resident judge SGLang backend..."
        echo "[SFT-JUDGE] judge model=${HF_CKPT}"
        echo "[SFT-JUDGE] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} tp=${TP} backend=http://${BACKEND_HOST}:${BACKEND_PORT}"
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
            > "${SFT_JUDGE_SGLANG_LOG_FILE}" 2>&1 &
        SFT_JUDGE_SGLANG_PID=$!

        until curl_probe "http://${BACKEND_HOST}:${BACKEND_PORT}/health_generate"; do
            if ! kill -0 "${SFT_JUDGE_SGLANG_PID}" 2>/dev/null; then
                echo "[SFT-JUDGE][FATAL] judge SGLang backend exited before becoming healthy." >&2
                dump_judge_service_logs "backend-start-failed"
                exit 1
            fi
            echo "[SFT-JUDGE] waiting for resident judge SGLang backend..."
            tail -n 20 "${SFT_JUDGE_SGLANG_LOG_FILE}" 2>/dev/null || true
            sleep 5
        done
    fi

    echo "[SFT-JUDGE] backend is healthy, launching resident judge proxy..."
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
        > "${SFT_JUDGE_PROXY_LOG_FILE}" 2>&1 &
    SFT_JUDGE_PROXY_PID=$!

    until curl_probe "http://${PROXY_HOST}:${PROXY_PORT}/healthz"; do
        if ! kill -0 "${SFT_JUDGE_PROXY_PID}" 2>/dev/null; then
            echo "[SFT-JUDGE][FATAL] judge proxy exited before becoming healthy." >&2
            dump_judge_service_logs "proxy-start-failed"
            exit 1
        fi
        echo "[SFT-JUDGE] waiting for resident judge proxy..."
        tail -n 20 "${SFT_JUDGE_PROXY_LOG_FILE}" 2>/dev/null || true
        sleep 3
    done
    echo "[SFT-JUDGE] resident judge endpoint ready: http://${PROXY_HOST}:${PROXY_PORT}/v1"
    tail -n 20 "${SFT_JUDGE_PROXY_LOG_FILE}" 2>/dev/null || true
}

args=(
    --input "${SFT_INPUT}"
    --output "${SFT_OUTPUT}"
    --audit-output "${SFT_AUDIT_OUTPUT}"
    --summary-output "${SFT_SUMMARY_OUTPUT}"
    --candidate-correctness-key "${SFT_CANDIDATE_CORRECTNESS_KEY}"
    --pass-score-min "${SFT_PASS_SCORE_MIN}"
    --unknown-policy "${SFT_UNKNOWN_POLICY}"
    --judge-base-url "${JUDGE_BASE_URL}"
    --judge-model "${JUDGE_MODEL}"
    --judge-api-key "${JUDGE_API_KEY}"
    --judge-temperature "${JUDGE_TEMPERATURE}"
    --max-tokens "${JUDGE_MAX_TOKENS}"
    --request-retries "${JUDGE_REQUEST_RETRIES}"
    --retry-sleep-seconds "${JUDGE_RETRY_SLEEP_SECONDS}"
    --request-timeout-seconds "${JUDGE_REQUEST_TIMEOUT_SECONDS}"
    --max-history-turns "${JUDGE_MAX_HISTORY_TURNS}"
    --start-index "${SFT_START_INDEX}"
    --max-samples "${SFT_MAX_SAMPLES}"
    --progress-every "${SFT_PROGRESS_EVERY}"
)

if [ -n "${SFT_PARQUET_OUTPUT}" ]; then
    args+=(--parquet-output "${SFT_PARQUET_OUTPUT}")
fi
if [ "${SFT_DISABLE_THINKING}" = "1" ]; then
    args+=(--disable-thinking)
fi
if [ "${SFT_JUDGE_FULL_HISTORY}" = "1" ]; then
    args+=(--judge-full-history)
else
    args+=(--no-judge-full-history)
fi
if [ "${SFT_JUDGE_INCLUDE_GTCODE}" = "1" ]; then
    args+=(--judge-include-gtcode)
else
    args+=(--no-judge-include-gtcode)
fi
if [ "${SFT_DRY_RUN}" = "1" ]; then
    args+=(--dry-run)
fi
if [ "${SFT_APPEND_JUDGE_METADATA}" != "1" ]; then
    args+=(--no-append-judge-metadata)
fi
if [ "${SFT_JUDGE_PREFLIGHT}" = "1" ]; then
    args+=(--preflight)
else
    args+=(--no-preflight)
fi
if [ "${SFT_JUDGE_FAIL_FAST_ON_REQUEST_ERROR}" = "1" ]; then
    args+=(--fail-fast-on-request-error)
else
    args+=(--no-fail-fast-on-request-error)
fi
if [ "${SFT_JUDGE_DISABLE_ENV_PROXIES}" = "1" ]; then
    args+=(--disable-env-proxies)
else
    args+=(--no-disable-env-proxies)
fi

echo "============================================================"
echo "[SFT-JUDGE] filter SFT with RL groundedness judge"
echo "[SFT-JUDGE] input: ${SFT_INPUT}"
echo "[SFT-JUDGE] output jsonl: ${SFT_OUTPUT}"
echo "[SFT-JUDGE] output parquet: ${SFT_PARQUET_OUTPUT:-disabled}"
echo "[SFT-JUDGE] audit: ${SFT_AUDIT_OUTPUT}"
echo "[SFT-JUDGE] summary: ${SFT_SUMMARY_OUTPUT}"
echo "[SFT-JUDGE] judge: model=${JUDGE_MODEL} base_url=${JUDGE_BASE_URL} disable_thinking=${SFT_DISABLE_THINKING}"
echo "[SFT-JUDGE] judge prompt: full_history=${SFT_JUDGE_FULL_HISTORY} include_gtcode=${SFT_JUDGE_INCLUDE_GTCODE} max_history_turns=${JUDGE_MAX_HISTORY_TURNS}"
echo "[SFT-JUDGE] judge health url: ${JUDGE_HEALTH_URL}"
echo "[SFT-JUDGE] judge auto-start: enabled=${SFT_JUDGE_AUTO_START} hf_ckpt=${HF_CKPT} cuda=${CUDA_VISIBLE_DEVICES} tp=${TP} backend=http://${BACKEND_HOST}:${BACKEND_PORT} proxy=http://${PROXY_HOST}:${PROXY_PORT}/v1"
echo "[SFT-JUDGE] judge context: rollout_max_context_len=${ROLLOUT_MAX_CONTEXT_LEN} sglang_context_length=${SGLANG_CONTEXT_LENGTH}"
echo "[SFT-JUDGE] judge service logs: ${SFT_JUDGE_LOG_DIR}"
echo "[SFT-JUDGE] judge safeguards: preflight=${SFT_JUDGE_PREFLIGHT} fail_fast_on_request_error=${SFT_JUDGE_FAIL_FAST_ON_REQUEST_ERROR} disable_env_proxies=${SFT_JUDGE_DISABLE_ENV_PROXIES}"
echo "[SFT-JUDGE] policy: correctness_key=${SFT_CANDIDATE_CORRECTNESS_KEY} pass_score_min=${SFT_PASS_SCORE_MIN} unknown_policy=${SFT_UNKNOWN_POLICY}"
echo "[SFT-JUDGE] range: start_index=${SFT_START_INDEX} max_samples=${SFT_MAX_SAMPLES}"
echo "============================================================"

cd "${REPO_ROOT}"
if [ "${SFT_DRY_RUN}" != "1" ] && [ "${SFT_JUDGE_PREFLIGHT}" = "1" ] && command -v curl >/dev/null 2>&1; then
    if curl_probe "${JUDGE_HEALTH_URL}"; then
        echo "[SFT-JUDGE] shell health check OK: ${JUDGE_HEALTH_URL}"
    else
        echo "[SFT-JUDGE][WARN] shell health check failed or unsupported: ${JUDGE_HEALTH_URL}" >&2
        if [ "${SFT_JUDGE_AUTO_START}" = "1" ] && [ "${JUDGE_BASE_PORT}" = "${PROXY_PORT}" ]; then
            launch_judge_services
            trap cleanup_judge_services EXIT INT TERM
        elif [ "${SFT_JUDGE_AUTO_START}" = "1" ]; then
            echo "[SFT-JUDGE][WARN] auto-start skipped because JUDGE_BASE_URL=${JUDGE_BASE_URL} does not target local PROXY_PORT=${PROXY_PORT}" >&2
            echo "[SFT-JUDGE][WARN] set JUDGE_BASE_URL=http://127.0.0.1:${PROXY_PORT}/v1 or SFT_JUDGE_AUTO_START=0 explicitly." >&2
        else
            echo "[SFT-JUDGE][WARN] auto-start disabled: SFT_JUDGE_AUTO_START=${SFT_JUDGE_AUTO_START}" >&2
        fi
    fi
fi
set +e
"${PYTHON_BIN}" "${SCRIPT_DIR}/filter_sft_with_rl_judge.py" "${args[@]}"
status=$?
set -e
exit "${status}"
