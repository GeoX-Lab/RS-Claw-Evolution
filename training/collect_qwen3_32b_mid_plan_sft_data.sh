#!/bin/bash
# Fixed mid-plan, no-thinking 32B SFT data collection entrypoint.
#
# This wrapper reuses collect_qwen3_32b_plan_sft_data.sh, but pins the teacher
# to the plan-mid curriculum stage and disables the low-accuracy fallback that
# would otherwise switch a question back to the full plan.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

QWEN_ROOT="${QWEN_ROOT:-${REPO_ROOT:-$PWD}/models/Qwen}"
DEFAULT_QWEN3_32B="${QWEN_ROOT}/Qwen3-32B"

export RUN_NAME="${RUN_NAME:-qwen3_32b_mid_plan_sft_data_$(date +%Y%m%d_%H%M%S)}"
export RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/skills_agent/sft_data_runs}"
export BATCH_DIR="${BATCH_DIR:-${RUN_ROOT}/${RUN_NAME}}"
export SFT_OUTPUT_DIR="${SFT_OUTPUT_DIR:-${BATCH_DIR}/sft}"

export SFT_PARQUET="${SFT_PARQUET:-${SFT_OUTPUT_DIR}/qwen3_32b_mid_plan_correct_sft.parquet}"
export SFT_JSONL="${SFT_JSONL:-${SFT_OUTPUT_DIR}/qwen3_32b_mid_plan_correct_sft.jsonl}"
export SFT_TRAIN_PARQUET="${SFT_TRAIN_PARQUET:-${SFT_OUTPUT_DIR}/qwen3_32b_mid_plan_correct_sft.train.parquet}"
export SFT_VAL_PARQUET="${SFT_VAL_PARQUET:-${SFT_OUTPUT_DIR}/qwen3_32b_mid_plan_correct_sft.val.parquet}"
export SFT_TRAIN_JSONL="${SFT_TRAIN_JSONL:-${SFT_OUTPUT_DIR}/qwen3_32b_mid_plan_correct_sft.train.jsonl}"
export SFT_VAL_JSONL="${SFT_VAL_JSONL:-${SFT_OUTPUT_DIR}/qwen3_32b_mid_plan_correct_sft.val.jsonl}"

export HF_CKPT="${HF_CKPT:-${DEFAULT_QWEN3_32B}}"
export PRM_MODEL_PATH="${PRM_MODEL_PATH:-${HF_CKPT}}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-32b-mid-plan}"
export RUN_LABEL="${RUN_LABEL:-Qwen3-32B-mid-plan-sft-data-no-think}"
export CONFIG_NAME="${CONFIG_NAME:-qwen3_32b_mid_plan_sft_data}"
export CONFIG_PATH="${CONFIG_PATH:-${BATCH_DIR}/resident_service_logs/config.qwen3_32b_mid_plan_sft_data.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TP="${TP:-2}"
export ROLLOUT_WORKERS="${ROLLOUT_WORKERS:-2}"
export SKILLS_AGENT_TRAIN_TEMPERATURE="${SKILLS_AGENT_TRAIN_TEMPERATURE:-1.0}"
export SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE="${SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE:-${SKILLS_AGENT_TRAIN_TEMPERATURE}}"
export REASONING_PARSER="${REASONING_PARSER:-qwen3}"

export SKILLS_AGENT_ENABLE_PLAN_HINT="${SKILLS_AGENT_ENABLE_PLAN_HINT:-1}"
export SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS="${SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS:-1000000}"
export SKILLS_AGENT_CURRICULUM_ENABLED="${SKILLS_AGENT_CURRICULUM_ENABLED:-1}"
export SKILLS_AGENT_CANONICALIZE_FIRST_FILELIST_TURN="${SKILLS_AGENT_CANONICALIZE_FIRST_FILELIST_TURN:-1}"
export SKILLS_AGENT_CANONICAL_FIRST_FILELIST_SAMPLE_COUNT="${SKILLS_AGENT_CANONICAL_FIRST_FILELIST_SAMPLE_COUNT:-10}"
# This entrypoint is intentionally fixed to plan-mid. Do not let an inherited
# environment accidentally move it back to full-plan guided_bootstrap.
export SKILLS_AGENT_CURRICULUM_INITIAL_STAGE="unguided_consolidation"
export SKILLS_AGENT_CURRICULUM_STATE_FILE="${SKILLS_AGENT_CURRICULUM_STATE_FILE:-${BATCH_DIR}/mid_plan_curriculum_state.json}"
export SKILLS_AGENT_ALLOW_CURRICULUM_PLAN_FALLBACK="0"
export SKILLS_AGENT_FAIL_ON_MISSING_CURRICULUM_PLAN="1"

export SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED="0"
export SFT_LOW_ACCURACY_PLAN_STAGE="unguided_consolidation"
export SFT_FORCE_FIXED_CURRICULUM_STAGE="1"

export OPENCLAW_RECORD_FILE="${OPENCLAW_RECORD_FILE:-${BATCH_DIR}/qwen3_32b_mid_plan_sft_record.jsonl}"
export OPENCLAW_PRM_RECORD_FILE="${OPENCLAW_PRM_RECORD_FILE:-${BATCH_DIR}/qwen3_32b_mid_plan_sft_prm.jsonl}"
export GRPO_AUDIT_FILE="${GRPO_AUDIT_FILE:-${BATCH_DIR}/qwen3_32b_mid_plan_sft_audit.jsonl}"
export GRPO_SESSION_AUDIT_FILE="${GRPO_SESSION_AUDIT_FILE:-${BATCH_DIR}/qwen3_32b_mid_plan_sft_session_audit.jsonl}"

echo "[32B-MID-PLAN-SFT-DATA] model=${HF_CKPT}"
echo "[32B-MID-PLAN-SFT-DATA] cuda=${CUDA_VISIBLE_DEVICES} tp=${TP} workers=${ROLLOUT_WORKERS}"
echo "[32B-MID-PLAN-SFT-DATA] stage=${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE} plan_key=plan-mid plan_switch=${SFT_LOW_ACCURACY_PLAN_SWITCH_ENABLED} fixed_stage=${SFT_FORCE_FIXED_CURRICULUM_STAGE}"
echo "[32B-MID-PLAN-SFT-DATA] no_think=true temperature=${SKILLS_AGENT_TRAIN_TEMPERATURE} curriculum_temperature=${SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE} output=${SFT_PARQUET}"
echo "[32B-MID-PLAN-SFT-DATA] canonical_first_filelist=${SKILLS_AGENT_CANONICALIZE_FIRST_FILELIST_TURN} sample_count=${SKILLS_AGENT_CANONICAL_FIRST_FILELIST_SAMPLE_COUNT}"

exec bash "${SCRIPT_DIR}/collect_qwen3_32b_plan_sft_data.sh"
