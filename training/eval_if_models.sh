#!/bin/bash
# Run Instruction-Following (IF) evals with compact launch commands.
#
# Usage:
#   bash training/eval_if_models.sh 4b
#   bash training/eval_if_models.sh 8b
#   bash training/eval_if_models.sh 32b

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-${REPO_ROOT:-$PWD}}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
if [ ! -d "${ROOT_DIR}" ]; then
    ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
fi

TARGET="${1:-}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
EVAL_SCRIPT="${EVAL_SCRIPT:-${ROOT_DIR}/training/eval_single_checkpoint.sh}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/training/if_eval_runs/${TARGET}_${STAMP}}"
PIPELINE_TAG="${PIPELINE_TAG:-qwen3-32b-mid-plan-sft-pipeline-20260605_111513}"

NUM_QUESTIONS="${NUM_QUESTIONS:-188}"
EVAL_MAX_TURNS="${EVAL_MAX_TURNS:-25}"
EVAL_MAX_OUTPUT_TOKENS="${EVAL_MAX_OUTPUT_TOKENS:-4096}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.1}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"

QWEN_ROOT="${QWEN_ROOT:-${ROOT_DIR}/models/Qwen}"
MODEL_4B_BASE="${MODEL_4B_BASE:-${QWEN_ROOT}/Qwen3-4B-Instruct-2507}"
if [ ! -d "${MODEL_4B_BASE}" ] && [ -d "${QWEN_ROOT}/Qwen3-4B-Instruct" ]; then
    MODEL_4B_BASE="${QWEN_ROOT}/Qwen3-4B-Instruct"
fi
MODEL_8B_BASE="${MODEL_8B_BASE:-${QWEN_ROOT}/Qwen3-8B}"
MODEL_32B_BASE="${MODEL_32B_BASE:-${QWEN_ROOT}/Qwen3-32B}"
MODEL_4B_SFT="${MODEL_4B_SFT:-${ROOT_DIR}/ckpt/qwen3-4b-mid-plan-sft-rljudged_${PIPELINE_TAG}_hf/iter_0000549}"
MODEL_8B_SFT="${MODEL_8B_SFT:-${ROOT_DIR}/ckpt/qwen3-8b-mid-plan-sft-rljudged_${PIPELINE_TAG}_hf/iter_0000549}"
MODEL_4B_RL="${MODEL_4B_RL:-${ROOT_DIR}/ckpt/qwen3-4b-turn4b_20260617_085422_hf/iter_0000041}"
MODEL_8B_RL="${MODEL_8B_RL:-${ROOT_DIR}/ckpt/qwen3-8b-turn8b_20260619_003000_hf/iter_0000059}"

mkdir -p "${OUT_ROOT}"

PIDS=()
cleanup() {
    local exit_code=$?
    for pid in "${PIDS[@]:-}"; do
        if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
    exit "${exit_code}"
}
trap cleanup INT TERM

run_one() {
    local label="$1"
    local ckpt="$2"
    local gpu="$3"
    local backend_port="$4"
    local proxy_port="$5"
    local served_name="$6"
    local reasoning_parser="$7"
    local mem_fraction="$8"
    local tp="$9"

    echo "[IF-EVAL] launch ${label}: gpu=${gpu} tp=${tp} ckpt=${ckpt}"
    (
        SKILLS_AGENT_EVAL_QUESTION_VARIANT=if \
        CHECKPOINT_DIR="${ckpt}" \
        EVAL_GPU="${gpu}" \
        TP="${tp}" \
        SERVED_MODEL_NAME="${served_name}" \
        EVAL_ROOT="${OUT_ROOT}/${label}" \
        NUM_QUESTIONS="${NUM_QUESTIONS}" \
        EVAL_MAX_TURNS="${EVAL_MAX_TURNS}" \
        EVAL_MAX_OUTPUT_TOKENS="${EVAL_MAX_OUTPUT_TOKENS}" \
        EVAL_TEMPERATURE="${EVAL_TEMPERATURE}" \
        CONTEXT_LENGTH="${CONTEXT_LENGTH}" \
        SGLANG_DTYPE="${SGLANG_DTYPE}" \
        MEM_FRACTION_STATIC="${mem_fraction}" \
        BACKEND_PORT="${backend_port}" \
        PROXY_PORT="${proxy_port}" \
        PROXY_HOST="127.0.0.1" \
        REASONING_PARSER="${reasoning_parser}" \
        TOOL_CALL_PARSER="qwen" \
        bash "${EVAL_SCRIPT}"
    ) > "${OUT_ROOT}/${label}.log" 2>&1 &
    PIDS+=("$!")
}

wait_all() {
    local failed=0
    local pid
    for pid in "${PIDS[@]}"; do
        if ! wait "${pid}"; then
            failed=1
        fi
    done
    echo "[IF-EVAL] output=${OUT_ROOT}"
    exit "${failed}"
}

case "${TARGET}" in
    4b)
        run_one "4b" "${MODEL_4B_BASE}" "${GPU_4B_BASE:-0}" 4260 31200 "qwen3-4b-if" "" "${MEM_FRACTION_4B:-0.80}" "${TP_4B:-1}"
        run_one "4b_sft" "${MODEL_4B_SFT}" "${GPU_4B_SFT:-1}" 4262 31202 "qwen3-4b-sft-if" "" "${MEM_FRACTION_4B:-0.80}" "${TP_4B:-1}"
        run_one "4b_rl" "${MODEL_4B_RL}" "${GPU_4B_RL:-2}" 4264 31204 "qwen3-4b-rl-if" "" "${MEM_FRACTION_4B:-0.80}" "${TP_4B:-1}"
        wait_all
        ;;
    8b)
        run_one "8b" "${MODEL_8B_BASE}" "${GPU_8B_BASE:-0}" 4260 31200 "qwen3-8b-if" "qwen3" "${MEM_FRACTION_8B:-0.88}" "${TP_8B:-1}"
        run_one "8b_sft" "${MODEL_8B_SFT}" "${GPU_8B_SFT:-1}" 4262 31202 "qwen3-8b-sft-if" "qwen3" "${MEM_FRACTION_8B:-0.88}" "${TP_8B:-1}"
        run_one "8b_rl" "${MODEL_8B_RL}" "${GPU_8B_RL:-2}" 4264 31204 "qwen3-8b-rl-if" "qwen3" "${MEM_FRACTION_8B:-0.88}" "${TP_8B:-1}"
        wait_all
        ;;
    32b)
        run_one "32b" "${MODEL_32B_BASE}" "${GPU_32B:-0,1}" 4260 31200 "qwen3-32b-if" "qwen3" "${MEM_FRACTION_32B:-0.88}" "${TP_32B:-2}"
        wait_all
        ;;
    *)
        echo "Usage: bash training/eval_if_models.sh {4b|8b|32b}" >&2
        exit 2
        ;;
esac
