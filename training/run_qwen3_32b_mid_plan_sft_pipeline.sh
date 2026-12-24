#!/bin/bash
# End-to-end fixed mid-plan SFT pipeline:
#   1) collect 32B no-thinking mid-plan SFT data
#   2) judge/filter collected SFT rows with 32B
#   3) train Qwen3-4B SFT
#   4) train Qwen3-8B SFT

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-${REPO_ROOT}/slime}"
SKILLS_AGENT_DIR="${SKILLS_AGENT_DIR:-${REPO_ROOT}/skills_agent}"

PIPELINE_TAG="${PIPELINE_TAG:-qwen3-32b-mid-plan-sft-pipeline-$(date +%Y%m%d_%H%M%S)}"
PIPELINE_ROOT="${PIPELINE_ROOT:-${REPO_ROOT}/training/sft_pipelines/${PIPELINE_TAG}}"
PIPELINE_LOG_DIR="${PIPELINE_LOG_DIR:-${PIPELINE_ROOT}/logs}"
PIPELINE_STATE_DIR="${PIPELINE_STATE_DIR:-${PIPELINE_ROOT}/state}"
PIPELINE_LOG="${PIPELINE_LOG:-${PIPELINE_LOG_DIR}/pipeline.log}"
PIPELINE_STATUS_TSV="${PIPELINE_STATUS_TSV:-${PIPELINE_ROOT}/pipeline_status.tsv}"
PIPELINE_CURRENT_STAGE_FILE="${PIPELINE_CURRENT_STAGE_FILE:-${PIPELINE_ROOT}/CURRENT_STAGE}"
PIPELINE_MANIFEST="${PIPELINE_MANIFEST:-${PIPELINE_ROOT}/pipeline_manifest.env}"
PIPELINE_STREAM_STAGE_LOGS="${PIPELINE_STREAM_STAGE_LOGS:-1}"
RESUME_PIPELINE="${RESUME_PIPELINE:-1}"
PIPELINE_STAGES="${PIPELINE_STAGES:-collect_sft_data judge_sft_data train_4b_sft train_8b_sft}"

mkdir -p "${PIPELINE_ROOT}" "${PIPELINE_LOG_DIR}" "${PIPELINE_STATE_DIR}"

if [ "${PIPELINE_DISABLE_TEE_LOG:-0}" != "1" ] && [ "${PIPELINE_LOG_REDIRECTED:-0}" != "1" ]; then
    export PIPELINE_LOG_REDIRECTED=1
    exec > >(tee -a "${PIPELINE_LOG}") 2>&1
fi

timestamp() { date '+%F %T'; }

normalize_bool_flag() {
    local name="$1"
    local value="${2:-}"
    local normalized="${value,,}"
    case "${normalized}" in
        1|true|yes|y|on)
            echo "1"
            ;;
        0|false|no|n|off)
            echo "0"
            ;;
        *)
            echo "[PIPELINE][ERROR] ${name} must be one of 1/0, true/false, yes/no, on/off; got '${value}'" >&2
            exit 1
            ;;
    esac
}

record_current_stage() {
    printf '%s\t%s\n' "$(timestamp)" "$1" > "${PIPELINE_CURRENT_STAGE_FILE}"
}

record_status() {
    local stage="$1" status="$2" exit_code="$3" log_file="$4"
    if [ ! -f "${PIPELINE_STATUS_TSV}" ]; then
        printf 'timestamp\tstage\tstatus\texit_code\tlog_file\n' > "${PIPELINE_STATUS_TSV}"
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$(timestamp)" "${stage}" "${status}" "${exit_code}" "${log_file}" >> "${PIPELINE_STATUS_TSV}"
}

stage_log_path() { printf '%s/%s.log' "${PIPELINE_LOG_DIR}" "$1"; }
stage_done_marker() { printf '%s/%s.done' "${PIPELINE_STATE_DIR}" "$1"; }
stage_failed_marker() { printf '%s/%s.failed' "${PIPELINE_STATE_DIR}" "$1"; }

run_stage() {
    local stage="$1" fn_name="$2" log_file done_marker failed_marker status
    log_file="$(stage_log_path "${stage}")"
    done_marker="$(stage_done_marker "${stage}")"
    failed_marker="$(stage_failed_marker "${stage}")"

    if [ "${RESUME_PIPELINE}" = "1" ] && [ -f "${done_marker}" ]; then
        echo "[PIPELINE] skip completed stage=${stage} marker=${done_marker}"
        record_status "${stage}" "skipped_completed" "0" "${log_file}"
        return 0
    fi

    rm -f "${failed_marker}"
    record_current_stage "${stage}"
    record_status "${stage}" "started" "" "${log_file}"
    printf '%s\tstarted\n' "$(timestamp)" > "${PIPELINE_STATE_DIR}/${stage}.started"

    echo "============================================================"
    echo "[PIPELINE] stage=${stage} started at $(timestamp)"
    echo "[PIPELINE] log=${log_file}"
    echo "============================================================"

    set +e
    if [ "${PIPELINE_STREAM_STAGE_LOGS}" = "1" ]; then
        ( "${fn_name}" ) 2>&1 | tee -a "${log_file}"
        status=${PIPESTATUS[0]}
    else
        ( "${fn_name}" ) > "${log_file}" 2>&1
        status=$?
    fi
    set -e

    if [ "${status}" -ne 0 ]; then
        printf '%s\tfailed\t%s\n' "$(timestamp)" "${status}" > "${failed_marker}"
        record_status "${stage}" "failed" "${status}" "${log_file}"
        echo "[PIPELINE][ERROR] stage=${stage} failed exit_code=${status}"
        echo "[PIPELINE][ERROR] failed marker=${failed_marker}"
        tail -n 80 "${log_file}" 2>/dev/null || true
        exit "${status}"
    fi

    printf '%s\tcompleted\n' "$(timestamp)" > "${done_marker}"
    record_status "${stage}" "completed" "0" "${log_file}"
    echo "[PIPELINE] stage=${stage} completed at $(timestamp)"
}

require_file() {
    if [ ! -f "$1" ]; then
        echo "[PIPELINE][ERROR] $2 not found: $1" >&2
        return 1
    fi
}

require_dir() {
    if [ ! -d "$1" ]; then
        echo "[PIPELINE][ERROR] $2 not found: $1" >&2
        return 1
    fi
}

cleanup_inference_services() {
    local label="${1:-stage-boundary}"
    if [ "${PIPELINE_CLEAN_INFERENCE_SERVICES:-1}" != "1" ]; then
        echo "[PIPELINE] inference service cleanup skipped for ${label}: PIPELINE_CLEAN_INFERENCE_SERVICES=${PIPELINE_CLEAN_INFERENCE_SERVICES}"
        return 0
    fi

    echo "[PIPELINE] cleaning inference services before ${label}..."
    pkill -9 -f "sglang.launch_server" 2>/dev/null || true
    pkill -9 -f "infer_only_proxy.py" 2>/dev/null || true
    pkill -9 -f "rollout_reward_proxy.py" 2>/dev/null || true
    pkill -9 -f "${SKILLS_AGENT_DIR}/run_agent.py" 2>/dev/null || true
    sleep "${PIPELINE_CLEANUP_SLEEP_SECONDS:-3}"
}

COLLECT_SCRIPT="${COLLECT_SCRIPT:-${SCRIPT_DIR}/collect_qwen3_32b_mid_plan_sft_data.sh}"
JUDGE_SCRIPT="${JUDGE_SCRIPT:-${SCRIPT_DIR}/filter_sft_with_rl_judge.sh}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-${SCRIPT_DIR}/run_qwen3_small_sft.sh}"

COLLECT_RUN_NAME="${COLLECT_RUN_NAME:-${PIPELINE_TAG}_collect}"
COLLECT_RUN_ROOT="${COLLECT_RUN_ROOT:-${REPO_ROOT}/skills_agent/sft_data_runs}"
COLLECT_BATCH_DIR="${COLLECT_BATCH_DIR:-${COLLECT_RUN_ROOT}/${COLLECT_RUN_NAME}}"
COLLECT_SFT_DIR="${COLLECT_SFT_DIR:-${COLLECT_BATCH_DIR}/sft}"
RAW_SFT_JSONL="${RAW_SFT_JSONL:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.jsonl}"
RAW_SFT_PARQUET="${RAW_SFT_PARQUET:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.parquet}"
RAW_SFT_TRAIN_PARQUET="${RAW_SFT_TRAIN_PARQUET:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.train.parquet}"
RAW_SFT_VAL_PARQUET="${RAW_SFT_VAL_PARQUET:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.val.parquet}"
RAW_SFT_TRAIN_JSONL="${RAW_SFT_TRAIN_JSONL:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.train.jsonl}"
RAW_SFT_VAL_JSONL="${RAW_SFT_VAL_JSONL:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.val.jsonl}"

JUDGE_INPUT="${JUDGE_INPUT:-${RAW_SFT_JSONL}}"
JUDGED_SFT_JSONL="${JUDGED_SFT_JSONL:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.rl_judged.jsonl}"
JUDGED_SFT_PARQUET="${JUDGED_SFT_PARQUET:-${COLLECT_SFT_DIR}/qwen3_32b_mid_plan_correct_sft.rl_judged.parquet}"
JUDGE_OUTPUT_DIR="$(dirname -- "${JUDGED_SFT_JSONL}")"

QWEN_ROOT="${QWEN_ROOT:-${REPO_ROOT}/models/Qwen}"
JUDGE_HF_CKPT="${JUDGE_HF_CKPT:-${QWEN_ROOT}/Qwen3-32B}"
JUDGE_MODEL="${JUDGE_MODEL:-qwen3-32b}"
COLLECT_CUDA_VISIBLE_DEVICES="${COLLECT_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1}}"
COLLECT_TP="${COLLECT_TP:-${TP:-2}}"
JUDGE_CUDA_VISIBLE_DEVICES="${JUDGE_CUDA_VISIBLE_DEVICES:-${COLLECT_CUDA_VISIBLE_DEVICES:-0,1}}"
JUDGE_TP="${JUDGE_TP:-${COLLECT_TP:-2}}"
JUDGE_BACKEND_PORT="${JUDGE_BACKEND_PORT:-4140}"
JUDGE_PROXY_PORT="${JUDGE_PROXY_PORT:-30000}"

MODEL_4B_CONFIG_DEFAULT="${SLIME_DIR}/scripts/models/qwen3-4B-Instruct-2507.sh"
if [ ! -f "${MODEL_4B_CONFIG_DEFAULT}" ]; then
    MODEL_4B_CONFIG_DEFAULT="${SLIME_DIR}/scripts/models/qwen3-4B.sh"
fi
MODEL_8B_CONFIG_DEFAULT="${SLIME_DIR}/scripts/models/qwen3-8B.sh"
MODEL_4B_CONFIG_PATH="${MODEL_4B_CONFIG_PATH:-${MODEL_4B_CONFIG_DEFAULT}}"
MODEL_8B_CONFIG_PATH="${MODEL_8B_CONFIG_PATH:-${MODEL_8B_CONFIG_DEFAULT}}"

HF_CKPT_4B="${HF_CKPT_4B:-${QWEN_ROOT}/Qwen3-4B-Instruct-2507}"
if [ ! -d "${HF_CKPT_4B}" ] && [ -d "${QWEN_ROOT}/Qwen3-4B" ]; then
    HF_CKPT_4B="${QWEN_ROOT}/Qwen3-4B"
fi
HF_CKPT_8B="${HF_CKPT_8B:-${QWEN_ROOT}/Qwen3-8B}"
REF_LOAD_4B="${REF_LOAD_4B:-${HF_CKPT_4B}_torch_dist}"
REF_LOAD_8B="${REF_LOAD_8B:-${HF_CKPT_8B}_torch_dist}"

SFT_RUN_ROOT="${SFT_RUN_ROOT:-${PIPELINE_ROOT}/sft_runs}"
RUN_TAG_4B="${RUN_TAG_4B:-${PIPELINE_TAG}_4b}"
RUN_TAG_8B="${RUN_TAG_8B:-${PIPELINE_TAG}_8b}"
SFT_EXPERIMENT_ROOT_4B="${SFT_EXPERIMENT_ROOT_4B:-${SFT_RUN_ROOT}/4b}"
SFT_EXPERIMENT_ROOT_8B="${SFT_EXPERIMENT_ROOT_8B:-${SFT_RUN_ROOT}/8b}"
SAVE_CKPT_4B="${SAVE_CKPT_4B:-${REPO_ROOT}/ckpt/qwen3-4b-mid-plan-sft-rljudged_${PIPELINE_TAG}}"
SAVE_CKPT_8B="${SAVE_CKPT_8B:-${REPO_ROOT}/ckpt/qwen3-8b-mid-plan-sft-rljudged_${PIPELINE_TAG}}"
SAVE_HF_ROOT_4B="${SAVE_HF_ROOT_4B:-${SAVE_CKPT_4B}_hf}"
SAVE_HF_ROOT_8B="${SAVE_HF_ROOT_8B:-${SAVE_CKPT_8B}_hf}"

SFT_ENABLE_VAL="${SFT_ENABLE_VAL:-0}"
SFT_EXPORT_HF="${SFT_EXPORT_HF:-1}"
SFT_EXPORT_ALL_HF="${SFT_EXPORT_ALL_HF:-1}"
SFT_MASK_ERROR_TURNS="$(normalize_bool_flag SFT_MASK_ERROR_TURNS "${SFT_MASK_ERROR_TURNS:-1}")"
if [ "${SFT_MASK_ERROR_TURNS}" = "1" ]; then
    SFT_MASK_MODE="error_masked"
else
    SFT_MASK_MODE="error_unmasked"
fi
USE_TENSORBOARD="${USE_TENSORBOARD:-1}"
USE_WANDB="${USE_WANDB:-0}"
CLEAN_RAY_ON_START="${CLEAN_RAY_ON_START:-1}"

NUM_GPUS_4B="${NUM_GPUS_4B:-${NUM_GPUS:-2}}"
NUM_GPUS_8B="${NUM_GPUS_8B:-${NUM_GPUS:-2}}"
CUDA_VISIBLE_DEVICES_4B="${CUDA_VISIBLE_DEVICES_4B:-${SFT_CUDA_VISIBLE_DEVICES_4B:-}}"
CUDA_VISIBLE_DEVICES_8B="${CUDA_VISIBLE_DEVICES_8B:-${SFT_CUDA_VISIBLE_DEVICES_8B:-}}"
SFT_NUM_EPOCH_4B="${SFT_NUM_EPOCH_4B:-${SFT_NUM_EPOCH:-2}}"
SFT_NUM_EPOCH_8B="${SFT_NUM_EPOCH_8B:-${SFT_NUM_EPOCH:-2}}"
SFT_ROLLOUT_BATCH_SIZE_4B="${SFT_ROLLOUT_BATCH_SIZE_4B:-${SFT_ROLLOUT_BATCH_SIZE:-4}}"
SFT_ROLLOUT_BATCH_SIZE_8B="${SFT_ROLLOUT_BATCH_SIZE_8B:-${SFT_ROLLOUT_BATCH_SIZE:-4}}"
SFT_GLOBAL_BATCH_SIZE_4B="${SFT_GLOBAL_BATCH_SIZE_4B:-${SFT_GLOBAL_BATCH_SIZE:-4}}"
SFT_GLOBAL_BATCH_SIZE_8B="${SFT_GLOBAL_BATCH_SIZE_8B:-${SFT_GLOBAL_BATCH_SIZE:-4}}"
SFT_MAX_TOKENS_PER_GPU_4B="${SFT_MAX_TOKENS_PER_GPU_4B:-${SFT_MAX_TOKENS_PER_GPU:-20480}}"
SFT_MAX_TOKENS_PER_GPU_8B="${SFT_MAX_TOKENS_PER_GPU_8B:-${SFT_MAX_TOKENS_PER_GPU:-20480}}"
SFT_TENSOR_MODEL_PARALLEL_SIZE_4B="${SFT_TENSOR_MODEL_PARALLEL_SIZE_4B:-${SFT_TENSOR_MODEL_PARALLEL_SIZE:-1}}"
SFT_TENSOR_MODEL_PARALLEL_SIZE_8B="${SFT_TENSOR_MODEL_PARALLEL_SIZE_8B:-${SFT_TENSOR_MODEL_PARALLEL_SIZE:-1}}"

cat > "${PIPELINE_MANIFEST}" <<EOF
PIPELINE_TAG=${PIPELINE_TAG}
PIPELINE_ROOT=${PIPELINE_ROOT}
PIPELINE_STAGES=${PIPELINE_STAGES}
COLLECT_BATCH_DIR=${COLLECT_BATCH_DIR}
RAW_SFT_JSONL=${RAW_SFT_JSONL}
JUDGED_SFT_JSONL=${JUDGED_SFT_JSONL}
JUDGED_SFT_PARQUET=${JUDGED_SFT_PARQUET}
SFT_MASK_ERROR_TURNS=${SFT_MASK_ERROR_TURNS}
SFT_MASK_MODE=${SFT_MASK_MODE}
SAVE_HF_ROOT_4B=${SAVE_HF_ROOT_4B}
SAVE_HF_ROOT_8B=${SAVE_HF_ROOT_8B}
EOF

collect_sft_data() {
    require_file "${COLLECT_SCRIPT}" "collect script"
    mkdir -p "${COLLECT_SFT_DIR}"
    RUN_NAME="${COLLECT_RUN_NAME}" \
    RUN_ROOT="${COLLECT_RUN_ROOT}" \
    BATCH_DIR="${COLLECT_BATCH_DIR}" \
    SFT_OUTPUT_DIR="${COLLECT_SFT_DIR}" \
    SFT_JSONL="${RAW_SFT_JSONL}" \
    SFT_PARQUET="${RAW_SFT_PARQUET}" \
    SFT_TRAIN_PARQUET="${RAW_SFT_TRAIN_PARQUET}" \
    SFT_VAL_PARQUET="${RAW_SFT_VAL_PARQUET}" \
    SFT_TRAIN_JSONL="${RAW_SFT_TRAIN_JSONL}" \
    SFT_VAL_JSONL="${RAW_SFT_VAL_JSONL}" \
    CUDA_VISIBLE_DEVICES="${COLLECT_CUDA_VISIBLE_DEVICES}" \
    TP="${COLLECT_TP}" \
    bash "${COLLECT_SCRIPT}"
    require_file "${RAW_SFT_JSONL}" "collected SFT jsonl"
}

judge_sft_data() {
    require_file "${JUDGE_SCRIPT}" "judge script"
    require_file "${JUDGE_INPUT}" "judge input SFT data"
    mkdir -p "${JUDGE_OUTPUT_DIR}"
    SFT_INPUT="${JUDGE_INPUT}" \
    SFT_OUTPUT="${JUDGED_SFT_JSONL}" \
    SFT_PARQUET_OUTPUT="${JUDGED_SFT_PARQUET}" \
    HF_CKPT="${JUDGE_HF_CKPT}" \
    PRM_MODEL_PATH="${JUDGE_HF_CKPT}" \
    JUDGE_MODEL="${JUDGE_MODEL}" \
    SERVED_MODEL_NAME="${JUDGE_MODEL}" \
    CUDA_VISIBLE_DEVICES="${JUDGE_CUDA_VISIBLE_DEVICES}" \
    TP="${JUDGE_TP}" \
    BACKEND_PORT="${JUDGE_BACKEND_PORT}" \
    PROXY_PORT="${JUDGE_PROXY_PORT}" \
    SFT_DISABLE_THINKING="${SFT_DISABLE_THINKING:-1}" \
    bash "${JUDGE_SCRIPT}"
    require_file "${JUDGED_SFT_JSONL}" "RL-judged SFT jsonl"
    if [ -n "${JUDGED_SFT_PARQUET}" ] && [ "${JUDGED_SFT_PARQUET}" != "0" ] && [ "${JUDGED_SFT_PARQUET}" != "none" ]; then
        require_file "${JUDGED_SFT_PARQUET}" "RL-judged SFT parquet"
    fi
}

train_one_sft_model() {
    local short_name="$1" model_label="$2" model_config_path="$3" hf_ckpt="$4"
    local ref_load="$5" run_tag="$6" experiment_root="$7" save_ckpt="$8"
    local save_hf_root="$9" num_gpus="${10}" cuda_visible_devices="${11}"
    local num_epoch="${12}" rollout_batch_size="${13}" global_batch_size="${14}"
    local max_tokens_per_gpu="${15}" tensor_model_parallel_size="${16}"
    local train_data

    require_file "${TRAIN_SCRIPT}" "SFT train script"
    require_file "${model_config_path}" "${short_name} model config"
    require_dir "${hf_ckpt}" "${short_name} HF checkpoint"
    train_data="${TRAIN_SFT_DATA:-${JUDGED_SFT_PARQUET}}"
    if [ ! -f "${train_data}" ]; then
        train_data="${JUDGED_SFT_JSONL}"
    fi
    require_file "${train_data}" "${short_name} train SFT data"
    cleanup_inference_services "${short_name} SFT training"

    RUN_TAG="${run_tag}" \
    SFT_EXPERIMENT_ROOT="${experiment_root}" \
    MODEL_LABEL="${model_label}" \
    MODEL_CONFIG_PATH="${model_config_path}" \
    HF_CKPT="${hf_ckpt}" \
    REF_LOAD="${ref_load}" \
    ORIGIN_HF_DIR="${hf_ckpt}" \
    SAVE_CKPT="${save_ckpt}" \
    SAVE_HF_ROOT="${save_hf_root}" \
    NUM_GPUS="${num_gpus}" \
    CUDA_VISIBLE_DEVICES="${cuda_visible_devices}" \
    SFT_ENABLE_VAL="${SFT_ENABLE_VAL}" \
    SFT_EXPORT_HF="${SFT_EXPORT_HF}" \
    SFT_EXPORT_ALL_HF="${SFT_EXPORT_ALL_HF}" \
    SFT_MASK_ERROR_TURNS="${SFT_MASK_ERROR_TURNS}" \
    USE_TENSORBOARD="${USE_TENSORBOARD}" \
    USE_WANDB="${USE_WANDB}" \
    CLEAN_RAY_ON_START="${CLEAN_RAY_ON_START}" \
    SFT_NUM_EPOCH="${num_epoch}" \
    SFT_ROLLOUT_BATCH_SIZE="${rollout_batch_size}" \
    SFT_GLOBAL_BATCH_SIZE="${global_batch_size}" \
    SFT_MAX_TOKENS_PER_GPU="${max_tokens_per_gpu}" \
    SFT_TENSOR_MODEL_PARALLEL_SIZE="${tensor_model_parallel_size}" \
    SFT_DATA="${train_data}" \
    SFT_DATA_RUN_DIR="${COLLECT_BATCH_DIR}" \
    SFT_DATA_DIR="${COLLECT_SFT_DIR}" \
    SFT_RL_JUDGED_JSONL="${JUDGED_SFT_JSONL}" \
    SFT_RL_JUDGED_PARQUET="${JUDGED_SFT_PARQUET}" \
    bash "${TRAIN_SCRIPT}"
}

train_4b_sft() {
    train_one_sft_model "4b" "${MODEL_LABEL_4B:-qwen3-4b-mid-plan-sft-rljudged}" \
        "${MODEL_4B_CONFIG_PATH}" "${HF_CKPT_4B}" "${REF_LOAD_4B}" \
        "${RUN_TAG_4B}" "${SFT_EXPERIMENT_ROOT_4B}" "${SAVE_CKPT_4B}" \
        "${SAVE_HF_ROOT_4B}" "${NUM_GPUS_4B}" "${CUDA_VISIBLE_DEVICES_4B}" \
        "${SFT_NUM_EPOCH_4B}" "${SFT_ROLLOUT_BATCH_SIZE_4B}" \
        "${SFT_GLOBAL_BATCH_SIZE_4B}" "${SFT_MAX_TOKENS_PER_GPU_4B}" \
        "${SFT_TENSOR_MODEL_PARALLEL_SIZE_4B}"
}

train_8b_sft() {
    train_one_sft_model "8b" "${MODEL_LABEL_8B:-qwen3-8b-mid-plan-sft-rljudged}" \
        "${MODEL_8B_CONFIG_PATH}" "${HF_CKPT_8B}" "${REF_LOAD_8B}" \
        "${RUN_TAG_8B}" "${SFT_EXPERIMENT_ROOT_8B}" "${SAVE_CKPT_8B}" \
        "${SAVE_HF_ROOT_8B}" "${NUM_GPUS_8B}" "${CUDA_VISIBLE_DEVICES_8B}" \
        "${SFT_NUM_EPOCH_8B}" "${SFT_ROLLOUT_BATCH_SIZE_8B}" \
        "${SFT_GLOBAL_BATCH_SIZE_8B}" "${SFT_MAX_TOKENS_PER_GPU_8B}" \
        "${SFT_TENSOR_MODEL_PARALLEL_SIZE_8B}"
}

echo "============================================================"
echo "[PIPELINE] Qwen3 32B mid-plan no-thinking SFT pipeline"
echo "[PIPELINE] tag: ${PIPELINE_TAG}"
echo "[PIPELINE] root: ${PIPELINE_ROOT}"
echo "[PIPELINE] log: ${PIPELINE_LOG}"
echo "[PIPELINE] status: ${PIPELINE_STATUS_TSV}"
echo "[PIPELINE] current stage file: ${PIPELINE_CURRENT_STAGE_FILE}"
echo "[PIPELINE] stages: ${PIPELINE_STAGES}"
echo "[PIPELINE] resume: ${RESUME_PIPELINE}"
echo "[PIPELINE] collect output: ${RAW_SFT_JSONL}"
echo "[PIPELINE] judged output: ${JUDGED_SFT_PARQUET}"
echo "[PIPELINE] SFT mask error turns: ${SFT_MASK_ERROR_TURNS} mode=${SFT_MASK_MODE}"
echo "[PIPELINE] 4B save HF: ${SAVE_HF_ROOT_4B}"
echo "[PIPELINE] 8B save HF: ${SAVE_HF_ROOT_8B}"
echo "============================================================"

for stage in ${PIPELINE_STAGES}; do
    case "${stage}" in
        collect_sft_data)
            run_stage "collect_sft_data" collect_sft_data
            ;;
        judge_sft_data)
            run_stage "judge_sft_data" judge_sft_data
            ;;
        train_4b_sft)
            run_stage "train_4b_sft" train_4b_sft
            ;;
        train_8b_sft)
            run_stage "train_8b_sft" train_8b_sft
            ;;
        *)
            echo "[PIPELINE][ERROR] unknown stage in PIPELINE_STAGES: ${stage}" >&2
            exit 2
            ;;
    esac
done

record_current_stage "completed"
record_status "pipeline" "completed" "0" "${PIPELINE_LOG}"

echo "============================================================"
echo "[PIPELINE] completed successfully"
echo "[PIPELINE] raw SFT jsonl: ${RAW_SFT_JSONL}"
echo "[PIPELINE] judged SFT jsonl: ${JUDGED_SFT_JSONL}"
echo "[PIPELINE] judged SFT parquet: ${JUDGED_SFT_PARQUET}"
echo "[PIPELINE] 4B Megatron: ${SAVE_CKPT_4B}"
echo "[PIPELINE] 4B HF: ${SAVE_HF_ROOT_4B}"
echo "[PIPELINE] 8B Megatron: ${SAVE_CKPT_8B}"
echo "[PIPELINE] 8B HF: ${SAVE_HF_ROOT_8B}"
echo "[PIPELINE] status: ${PIPELINE_STATUS_TSV}"
echo "============================================================"
