#!/bin/bash

export CONDA_ENV_DIR="${CONDA_ENV_DIR:-/opt/conda/envs/openclaw-rl}"
export CUDA_HOME="${CUDA_HOME:-${CONDA_ENV_DIR}}"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"

rm -rf ~/.triton/cache

pkill -9 sglang
sleep 3
ray stop --force
pkill -9 ray
pgrep -f "slime|megatron|sglang" | xargs -r kill -9

set -ex

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-${PYTORCH_ALLOC_CONF:-expandable_segments:True}}"
export SKILLS_AGENT_TRAIN_TEMPERATURE="${SKILLS_AGENT_TRAIN_TEMPERATURE:-1.0}"
export SKILLS_AGENT_TRAIN_TOP_P="${SKILLS_AGENT_TRAIN_TOP_P:-0.95}"
export SKILLS_AGENT_TRAIN_TOP_K="${SKILLS_AGENT_TRAIN_TOP_K:-50}"
export SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE="${SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE:-1.0}"
export SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF="${SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF:-0.001}"
export SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF="${SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF:-0.0}"
export PYTORCH_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}"

NUM_GPUS=${NUM_GPUS:-4}
ACTOR_GPUS=${ACTOR_GPUS:-2}
ROLLOUT_GPUS=${ROLLOUT_GPUS:-1}
GRPO_PRM_ENABLE="${GRPO_PRM_ENABLE:-1}"
case "${GRPO_PRM_ENABLE}" in
    1|true|TRUE|yes|YES|on|ON)
        GRPO_PRM_ENABLE="1"
        PRM_GPUS=${PRM_GPUS:-1}
        ;;
    0|false|FALSE|no|NO|off|OFF)
        GRPO_PRM_ENABLE="0"
        PRM_GPUS=0
        ;;
    *)
        echo "Error: GRPO_PRM_ENABLE must be 1/0, true/false, yes/no, or on/off."
        echo "Current: GRPO_PRM_ENABLE=${GRPO_PRM_ENABLE}"
        exit 1
        ;;
esac
export GRPO_PRM_ENABLE
if (( ACTOR_GPUS + ROLLOUT_GPUS + PRM_GPUS > NUM_GPUS )); then
    echo "错误: ACTOR_GPUS + ROLLOUT_GPUS + PRM_GPUS 必须 <= NUM_GPUS"
    echo "当前: ACTOR_GPUS=${ACTOR_GPUS}, ROLLOUT_GPUS=${ROLLOUT_GPUS}, PRM_GPUS=${PRM_GPUS}, NUM_GPUS=${NUM_GPUS}"
    exit 1
fi

export RAY_health_check_failure_threshold=20
export RAY_health_check_period_ms=5000
export RAY_health_check_timeout_ms=30000
export RAY_num_heartbeats_timeout=60
export RAY_TMPDIR="${RAY_TMPDIR:-${TMPDIR:-/tmp}/ray}"
export TMPDIR="${TMPDIR:-${RAY_TMPDIR}}"
export TEMP="${TEMP:-${RAY_TMPDIR}}"
export TMP="${TMP:-${RAY_TMPDIR}}"
mkdir -p "${RAY_TMPDIR}"

check_transformer_engine_versions() {
python3 - <<'PY'
from importlib.metadata import PackageNotFoundError, version
import importlib
import sys

pkgs = ["transformer-engine", "transformer-engine-cu12"]
versions = {}
missing = []
for pkg in pkgs:
    try:
        versions[pkg] = version(pkg)
    except PackageNotFoundError:
        missing.append(pkg)

if missing:
    print("[FATAL] Missing required packages: " + ", ".join(missing))
    sys.exit(1)

te = versions["transformer-engine"]
te_cu12 = versions["transformer-engine-cu12"]
print(f"[CHECK] transformer-engine={te}, transformer-engine-cu12={te_cu12}")

if te != te_cu12:
    print("[FATAL] Transformer Engine package version mismatch.")
    sys.exit(1)

try:
    mod = importlib.import_module("transformer_engine.pytorch")
except Exception as exc:
    print(f"[FATAL] Failed to import transformer_engine.pytorch: {type(exc).__name__}: {exc}")
    sys.exit(1)
else:
    print(f"[CHECK] transformer_engine.pytorch import OK: {getattr(mod, '__file__', 'unknown')}")
PY
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../slime" &>/dev/null && pwd)"
MEGATRON_ROOT="$(cd -- "${SCRIPT_DIR}/../Megatron-LM" &>/dev/null && pwd)"
GRPO_RL_ONLY_RESULTS_DIR="${GRPO_RL_ONLY_RESULTS_DIR:-${SCRIPT_DIR}/results_rl_only}"
SKILLS_AGENT_RUN_ROOT="${SKILLS_AGENT_RUN_ROOT:-${REPO_ROOT}/skills_agent/epoch_runs}"
RESET_GRPO_RL_ONLY_RESULTS_ON_START="${RESET_GRPO_RL_ONLY_RESULTS_ON_START:-1}"
RESET_SKILLS_AGENT_EPOCH_RUNS_ON_START="${RESET_SKILLS_AGENT_EPOCH_RUNS_ON_START:-1}"

MODEL_CONFIG_SCRIPT="${MODEL_CONFIG_SCRIPT:-qwen3-8B.sh}"
source "${SLIME_ROOT}/scripts/models/${MODEL_CONFIG_SCRIPT}"
check_transformer_engine_versions

check_megatron_training_import() {
PYTHONPATH="${MEGATRON_ROOT}:${SCRIPT_DIR}:${SLIME_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}" python3 - <<'PY'
import importlib
import sys

try:
    mod = importlib.import_module("megatron.training")
except Exception as exc:
    print(f"[FATAL] Failed to import megatron.training: {type(exc).__name__}: {exc}")
    sys.exit(1)
else:
    print(f"[CHECK] megatron.training import OK: {getattr(mod, '__file__', 'unknown')}")
PY
}
check_megatron_training_import

DEFAULT_QWEN3_8B_RL_INIT="${DEFAULT_QWEN3_8B_RL_INIT:-${REPO_ROOT:-$PWD}/ckpt/qwen3-8b-sft-rljudged-plan-sft_qwen3-8b-sft-rljudged-2gpu-tp2-cap16384-bsz4-cpuoffload-bf16opt-20260528_133252_hf/iter_0000296}"
if [ ! -d "${DEFAULT_QWEN3_8B_RL_INIT}" ]; then
   echo "[WARN] selected 8B SFT init not found, falling back to base model: ${DEFAULT_QWEN3_8B_RL_INIT}" >&2
   DEFAULT_QWEN3_8B_RL_INIT="${REPO_ROOT:-$PWD}/models/Qwen/Qwen3-8B"
fi
HF_CKPT=${HF_CKPT:-${DEFAULT_QWEN3_8B_RL_INIT}}
REF_LOAD=${REF_LOAD:-${HF_CKPT}}
INIT_LOAD=${INIT_LOAD:-${REF_LOAD}}
TRAIN_LR="${TRAIN_LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
LR_DECAY_STYLE="${LR_DECAY_STYLE:-constant}"
MIN_LR="${MIN_LR:-0.0}"
LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-0}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-}"
ENTROPY_COEF="${ENTROPY_COEF:-0.0}"
SAVE_CKPT=${SAVE_CKPT:-${REPO_ROOT:-$PWD}/ckpt/qwen3-8b-grpo-rl-only}
PRM_MODEL_PATH=${PRM_MODEL_PATH:-${REPO_ROOT:-$PWD}/models/Qwen/Qwen3-32B}
EXPORT_HF_CHECKPOINTS_FOR_EVAL="${EXPORT_HF_CHECKPOINTS_FOR_EVAL:-1}"
SAVE_HF_ROOT="${SAVE_HF_ROOT:-${SAVE_CKPT}_hf}"

export SGLANG_API_KEY="${SGLANG_API_KEY}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-8b}"
export HOST="0.0.0.0"
export PORT="30000"
export OPENCLAW_RECORD_ENABLED="${OPENCLAW_RECORD_ENABLED:-1}"
export OPENCLAW_RECORD_FILE="${OPENCLAW_RECORD_FILE:-${GRPO_RL_ONLY_RESULTS_DIR}/qwen3_8b_grpo_rl_only_record.jsonl}"
if [ "${GRPO_PRM_ENABLE}" = "1" ]; then
    export OPENCLAW_PRM_RECORD_FILE="${OPENCLAW_PRM_RECORD_FILE:-${GRPO_RL_ONLY_RESULTS_DIR}/qwen3_8b_grpo_rl_only_prm.jsonl}"
else
    export OPENCLAW_PRM_RECORD_FILE="${OPENCLAW_PRM_RECORD_FILE:-}"
fi
export OPENCLAW_PURGE_RECORD_FILES_ON_PAUSE="${OPENCLAW_PURGE_RECORD_FILES_ON_PAUSE:-0}"
export OPENCLAW_WAIT_FOR_SUBMISSION_RESUME="${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME:-1}"
export SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS="${SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS:-7}"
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
export SKILLS_AGENT_INVALID_ACTION_WARNING_REWARD_DELTA="${SKILLS_AGENT_INVALID_ACTION_WARNING_REWARD_DELTA:--0.05}"
export SKILLS_AGENT_MAX_INVALID_ACTION_WARNING_REWARD_PENALTY="${SKILLS_AGENT_MAX_INVALID_ACTION_WARNING_REWARD_PENALTY:-0.25}"
export SLIME_DYNAMIC_STEPS_BY_SAMPLE_COUNT="${SLIME_DYNAMIC_STEPS_BY_SAMPLE_COUNT:-1}"
export SLIME_DYNAMIC_STEPS_THRESHOLDS="${SLIME_DYNAMIC_STEPS_THRESHOLDS:-24,48,72}"
export SLIME_DYNAMIC_STEPS_VALUES="${SLIME_DYNAMIC_STEPS_VALUES:-1,2,3,4}"
export OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_TIMEOUT_SECONDS="${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_TIMEOUT_SECONDS:-600}"
export OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_POLL_SECONDS="${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_POLL_SECONDS:-0.25}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${SCRIPT_DIR}/tensorboard/qwen3_8b_grpo_rl_only}"
PRM_MAX_NEW_TOKENS="${PRM_MAX_NEW_TOKENS:-4096}"
export OPENCLAW_PRM_CONTEXT_LENGTH="${OPENCLAW_PRM_CONTEXT_LENGTH:-32768}"
DEFAULT_OPENCLAW_PRM_PROMPT_RESERVE_TOKENS=$((PRM_MAX_NEW_TOKENS + 64))
export OPENCLAW_PRM_PROMPT_RESERVE_TOKENS="${OPENCLAW_PRM_PROMPT_RESERVE_TOKENS:-${DEFAULT_OPENCLAW_PRM_PROMPT_RESERVE_TOKENS}}"
export OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS="${OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS:-2048}"
export TP="1"
export CONTEXT_LENGTH="13312"
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.9}"
if [ -z "${REASONING_PARSER+x}" ]; then
    export REASONING_PARSER="qwen3"
else
    export REASONING_PARSER
fi
export TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen}"
export PRM_M="${PRM_M:-1}"
export OPENCLAW_TEACHER_LP_MAX_CONCURRENCY="${OPENCLAW_TEACHER_LP_MAX_CONCURRENCY:-1}"
export GRPO_DISABLE_DISTILL="${GRPO_DISABLE_DISTILL:-1}"
export GRPO_W_RL="${GRPO_W_RL:-1.0}"
export GRPO_W_DISTILL="${GRPO_W_DISTILL:-1.0}"
export GRPO_TEACHER_ADV_TANH_CLIP="${GRPO_TEACHER_ADV_TANH_CLIP:-3.0}"
export GRPO_RL_ADV_TANH_CLIP="${GRPO_RL_ADV_TANH_CLIP:-0.0}"
export GRPO_NUMERIC_SANITIZE_ABS_CLIP="${GRPO_NUMERIC_SANITIZE_ABS_CLIP:-100.0}"
export GRPO_LOGITS_SANITIZE_ABS_CLIP="${GRPO_LOGITS_SANITIZE_ABS_CLIP:-100.0}"
export GRPO_LOGPROB_SANITIZE_ABS_CLIP="${GRPO_LOGPROB_SANITIZE_ABS_CLIP:-10000.0}"
export GRPO_POLICY_LOG_RATIO_CLIP="${GRPO_POLICY_LOG_RATIO_CLIP:-20.0}"
export GRPO_KL_LOG_RATIO_CLIP="${GRPO_KL_LOG_RATIO_CLIP:-20.0}"
export GRPO_DROP_POSITIVE_CONFIRMED_ERROR_TURN_ADVANTAGE_SAMPLES="${GRPO_DROP_POSITIVE_CONFIRMED_ERROR_TURN_ADVANTAGE_SAMPLES:-1}"
export GRPO_RECOVERY_ADVANTAGE_FLOOR_ENABLED="${GRPO_RECOVERY_ADVANTAGE_FLOOR_ENABLED:-0}"
export GRPO_RECOVERY_ADVANTAGE_FLOOR="${GRPO_RECOVERY_ADVANTAGE_FLOOR:-0.0}"
export GRPO_RECOVERY_ADVANTAGE_FINAL_CORRECT_ONLY="${GRPO_RECOVERY_ADVANTAGE_FINAL_CORRECT_ONLY:-1}"
export GRPO_REWARD_MODE="${GRPO_REWARD_MODE:-direction_locked_smooth}"
export GRPO_PURE_GRPO_EPISODE_REWARD_ONLY="${GRPO_PURE_GRPO_EPISODE_REWARD_ONLY:-0}"
export GRPO_DIRECTION_LOCKED_MAG_FLOOR="${GRPO_DIRECTION_LOCKED_MAG_FLOOR:-0.5}"
export GRPO_DIRECTION_LOCKED_STEP_TANH_TEMP="${GRPO_DIRECTION_LOCKED_STEP_TANH_TEMP:-0.75}"
export GRPO_FINAL_REWARD_RAW_SCALE="${GRPO_FINAL_REWARD_RAW_SCALE:-0.2}"
export GRPO_FINAL_REWARD_GROUP_BONUS_SCALE="${GRPO_FINAL_REWARD_GROUP_BONUS_SCALE:-1.0}"
export GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_ENABLED="${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_ENABLED:-1}"
export GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_MODE="${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_MODE:-shared_budget}"
export GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_POWER="${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_POWER:-1.0}"
export GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_FLOOR="${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_FLOOR:-0.0}"
export GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_ENABLED="${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_ENABLED:-0}"
export GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_MODE="${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_MODE:-shared_budget}"
export GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_POWER="${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_POWER:-1.0}"
export GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_FLOOR="${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_FLOOR:-0.0}"
export GRPO_FAILED_EPISODE_PROGRESS_REWARD_SCALE="${GRPO_FAILED_EPISODE_PROGRESS_REWARD_SCALE:-1.0}"
export GRPO_FAILED_EPISODE_DOC_REFERENCE_REWARD_SCALE="${GRPO_FAILED_EPISODE_DOC_REFERENCE_REWARD_SCALE:-0.10}"
export GRPO_FAILED_EPISODE_KIT_REFERENCE_AUX_WEIGHT="${GRPO_FAILED_EPISODE_KIT_REFERENCE_AUX_WEIGHT:-0.25}"
export GRPO_FAILED_EPISODE_TOOL_REFERENCE_REWARD_SCALE="${GRPO_FAILED_EPISODE_TOOL_REFERENCE_REWARD_SCALE:-0.20}"
export GRPO_EQUALIZE_FAILED_EPISODE_BASE_REWARD="${GRPO_EQUALIZE_FAILED_EPISODE_BASE_REWARD:-0}"
export GRPO_FAILED_EPISODE_BASE_REWARD="${GRPO_FAILED_EPISODE_BASE_REWARD:-${SKILLS_AGENT_FAILURE_FINAL_REWARD:--1.0}}"
export GRPO_EQUALIZE_FAILED_EPISODE_SKIP_NEGATIVE_SHAPING="${GRPO_EQUALIZE_FAILED_EPISODE_SKIP_NEGATIVE_SHAPING:-${GRPO_EQUALIZE_FAILED_EPISODE_BASE_REWARD}}"
export GRPO_PRM_RESIDUAL_SCALE="${GRPO_PRM_RESIDUAL_SCALE:-0.2}"
export GRPO_VERIFIED_FILELIST_BONUS="${GRPO_VERIFIED_FILELIST_BONUS:-0.05}"
export GRPO_VERIFIED_PLAN_SKILL_BONUS="${GRPO_VERIFIED_PLAN_SKILL_BONUS:-0.03}"
export GRPO_VERIFIED_PLAN_TOOLS_BONUS="${GRPO_VERIFIED_PLAN_TOOLS_BONUS:-0.03}"
export GRPO_VERIFIED_PLAN_DOC_BONUS="${GRPO_VERIFIED_PLAN_DOC_BONUS:-0.04}"
export GRPO_VERIFIED_REPEAT_OBSERVE_PENALTY="${GRPO_VERIFIED_REPEAT_OBSERVE_PENALTY:-0.02}"
export GRPO_VERIFIED_WRONG_OBSERVE_PENALTY="${GRPO_VERIFIED_WRONG_OBSERVE_PENALTY:-0.04}"
export GRPO_VERIFIED_PROGRESS_NEGATIVE_PENALTY="${GRPO_VERIFIED_PROGRESS_NEGATIVE_PENALTY:-0.10}"
export GRPO_VERIFIED_GROUP_RARITY_DECAY_ENABLED="${GRPO_VERIFIED_GROUP_RARITY_DECAY_ENABLED:-1}"
export GRPO_VERIFIED_GROUP_RARITY_DECAY_MODE="${GRPO_VERIFIED_GROUP_RARITY_DECAY_MODE:-shared_budget}"
export GRPO_VERIFIED_GROUP_RARITY_DECAY_POWER="${GRPO_VERIFIED_GROUP_RARITY_DECAY_POWER:-1.0}"
export GRPO_VERIFIED_GROUP_RARITY_DECAY_FLOOR="${GRPO_VERIFIED_GROUP_RARITY_DECAY_FLOOR:-0.0}"
export GRPO_VERIFIED_PROCESS_REWARD_FLOOR="${GRPO_VERIFIED_PROCESS_REWARD_FLOOR:-0.005}"
export GRPO_TRUNCATION_MAX_STEP_PENALTY_STEPS="${GRPO_TRUNCATION_MAX_STEP_PENALTY_STEPS:-15}"
export GRPO_TRUNCATION_MAX_STEP_PENALTY_PER_STEP="${GRPO_TRUNCATION_MAX_STEP_PENALTY_PER_STEP:-0.01}"
export GRPO_NON_TERMINAL_TURN_COST="${GRPO_NON_TERMINAL_TURN_COST:-0.0}"
export GRPO_SUCCESS_LENGTH_PENALTY_PER_TURN="${GRPO_SUCCESS_LENGTH_PENALTY_PER_TURN:-0.01}"
export GRPO_SUCCESS_LENGTH_PENALTY_MIN_REWARD="${GRPO_SUCCESS_LENGTH_PENALTY_MIN_REWARD:-0.01}"
export GRPO_SUCCESS_LENGTH_PENALTY_GROUP_ACCURACY_THRESHOLD="${GRPO_SUCCESS_LENGTH_PENALTY_GROUP_ACCURACY_THRESHOLD:-0.0}"
export GRPO_PLAN_DOC_SUCCESS_BONUS="${GRPO_PLAN_DOC_SUCCESS_BONUS:-0.0}"
export GRPO_PLAN_CALL_SUCCESS_BONUS="${GRPO_PLAN_CALL_SUCCESS_BONUS:-0.02}"
export GRPO_PLAN_PROGRESS_BUDGET="${GRPO_PLAN_PROGRESS_BUDGET:-0.2}"
export GRPO_DATAFLOW_EXEC_ERROR_PROGRESS_BONUS_MULTIPLIER="${GRPO_DATAFLOW_EXEC_ERROR_PROGRESS_BONUS_MULTIPLIER:-0.5}"
export GRPO_EXECUTION_ERROR_TURN_PENALTY="${GRPO_EXECUTION_ERROR_TURN_PENALTY:-0.10}"
export GRPO_GROUP_NORMALIZATION_SOURCE_MODE="${GRPO_GROUP_NORMALIZATION_SOURCE_MODE:-quality_adjusted}"
export GRPO_GROUP_NORMALIZATION_EXEC_ERROR_PENALTY="${GRPO_GROUP_NORMALIZATION_EXEC_ERROR_PENALTY:-0.25}"
export GRPO_GROUP_NORMALIZATION_RETRY_FORMAT_ERROR_PENALTY="${GRPO_GROUP_NORMALIZATION_RETRY_FORMAT_ERROR_PENALTY:-0.25}"
export GRPO_GROUP_NORMALIZATION_FINAL_FORMAT_ERROR_PENALTY="${GRPO_GROUP_NORMALIZATION_FINAL_FORMAT_ERROR_PENALTY:-0.50}"
export GRPO_GROUP_NORMALIZATION_PREMATURE_FINAL_PENALTY="${GRPO_GROUP_NORMALIZATION_PREMATURE_FINAL_PENALTY:-2.0}"
export GRPO_GROUP_NORMALIZATION_QUALITY_PENALTY_GROUP_ACCURACY_THRESHOLD="${GRPO_GROUP_NORMALIZATION_QUALITY_PENALTY_GROUP_ACCURACY_THRESHOLD:-0.0}"
export GRPO_SUCCESS_REPLAY_ENABLED="${GRPO_SUCCESS_REPLAY_ENABLED:-0}"
export GRPO_SUCCESS_REPLAY_MODE="${GRPO_SUCCESS_REPLAY_MODE:-replace_one}"
export GRPO_SUCCESS_REPLAY_ONLY_ALL_WRONG="${GRPO_SUCCESS_REPLAY_ONLY_ALL_WRONG:-1}"
export GRPO_SUCCESS_REPLAY_MIN_CORRECTED_REWARD="${GRPO_SUCCESS_REPLAY_MIN_CORRECTED_REWARD:-0.0}"
export SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_ACCURACY_THRESHOLD="${SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_ACCURACY_THRESHOLD:-0.8333333333}"
export SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_STREAK="${SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_STREAK:-3}"
export SKILLS_AGENT_CURRICULUM_INITIAL_STAGE="${SKILLS_AGENT_CURRICULUM_INITIAL_STAGE:-relative_refinement}"
export SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_COUNT="${SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_COUNT:-0}"
export SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_ACCURACY_THRESHOLD="${SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_ACCURACY_THRESHOLD:-0.8333333333}"
export SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_STREAK="${SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_STREAK:-3}"
export SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_COUNT="${SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_COUNT:-0}"
export SKILLS_AGENT_CURRICULUM_STAGE_TRANSITION_MIN_EPOCH="${SKILLS_AGENT_CURRICULUM_STAGE_TRANSITION_MIN_EPOCH:-0}"
export SKILLS_AGENT_CURRICULUM_RELATIVE_STAGE_TRANSITION_MIN_EPOCH="${SKILLS_AGENT_CURRICULUM_RELATIVE_STAGE_TRANSITION_MIN_EPOCH:-0}"
export SKILLS_AGENT_CURRICULUM_ENABLE_ROLLBACK="${SKILLS_AGENT_CURRICULUM_ENABLE_ROLLBACK:-0}"
export SKILLS_AGENT_CURRICULUM_RELATIVE_REWARDS_NORMALIZATION="${SKILLS_AGENT_CURRICULUM_RELATIVE_REWARDS_NORMALIZATION:-0}"
export SKILLS_AGENT_CURRICULUM_SINGLE_GROUP_RELATIVE_REWARD_OVERRIDE_ENABLED="${SKILLS_AGENT_CURRICULUM_SINGLE_GROUP_RELATIVE_REWARD_OVERRIDE_ENABLED:-0}"
export GRPO_ZERO_ACCURACY_RESAMPLE_ENABLED="${GRPO_ZERO_ACCURACY_RESAMPLE_ENABLED:-0}"
export GRPO_ZERO_ACCURACY_MAX_ATTEMPTS="${GRPO_ZERO_ACCURACY_MAX_ATTEMPTS:-3}"
export GRPO_ZERO_ACCURACY_MIN_CORRECT="${GRPO_ZERO_ACCURACY_MIN_CORRECT:-1}"
export GRPO_LOCAL_STEP_SCORE_ABS_CLIP="${GRPO_LOCAL_STEP_SCORE_ABS_CLIP:-}"
export GRPO_ENABLE_EPISODE_GROUNDEDNESS_JUDGE="${GRPO_ENABLE_EPISODE_GROUNDEDNESS_JUDGE:-1}"
export GRPO_EPISODE_GROUNDEDNESS_DISABLE_THINKING="${GRPO_EPISODE_GROUNDEDNESS_DISABLE_THINKING:-1}"
export GRPO_EPISODE_GUESS_PENALTY_REWARD="${GRPO_EPISODE_GUESS_PENALTY_REWARD:--1.0}"
export GRPO_FINAL_ANSWER_TURN_REWARD_SCALE="${GRPO_FINAL_ANSWER_TURN_REWARD_SCALE:-0.4}"
export GRPO_WRONG_FINAL_ANSWER_TURN_MIN_PENALTY="${GRPO_WRONG_FINAL_ANSWER_TURN_MIN_PENALTY:-0.10}"
export GRPO_PREMATURE_FINAL_RETRY_REWARD="${GRPO_PREMATURE_FINAL_RETRY_REWARD:--2.0}"
export GRPO_PREMATURE_FINAL_TERMINAL_MIN_REWARD="${GRPO_PREMATURE_FINAL_TERMINAL_MIN_REWARD:--3.0}"
export GRPO_CONFIRMED_ERROR_TURN_REWARD_CEILING="${GRPO_CONFIRMED_ERROR_TURN_REWARD_CEILING:--0.005}"
export GRPO_EPOCH_SYNC_DIR="${GRPO_EPOCH_SYNC_DIR:-${SCRIPT_DIR}/epoch_sync_rl_only}"
export GRPO_AUDIT_ENABLED="${GRPO_AUDIT_ENABLED:-1}"
export GRPO_AUDIT_FILE="${GRPO_AUDIT_FILE:-${GRPO_RL_ONLY_RESULTS_DIR}/qwen3_8b_grpo_rl_only_audit.jsonl}"
export GRPO_SESSION_AUDIT_FILE="${GRPO_SESSION_AUDIT_FILE:-${GRPO_RL_ONLY_RESULTS_DIR}/qwen3_8b_grpo_rl_only_session_audit.jsonl}"
export GRPO_NEGATIVE_JUDGE_AUDIT_FILE="${GRPO_NEGATIVE_JUDGE_AUDIT_FILE:-${GRPO_RL_ONLY_RESULTS_DIR}/qwen3_8b_grpo_rl_only_negative_judge.jsonl}"
export GRPO_FINAL_REWARD_GROUP_SIZE="${GRPO_FINAL_REWARD_GROUP_SIZE:-8}"
export GRPO_GROUP_SYNC_ENABLED="${GRPO_GROUP_SYNC_ENABLED:-1}"
export GRPO_TURN_ALIGNED_BATCH_ORDER="${GRPO_TURN_ALIGNED_BATCH_ORDER:-0}"
export GRPO_RANDOM_ALL_TURN_BATCH_ORDER="${GRPO_RANDOM_ALL_TURN_BATCH_ORDER:-0}"
export GRPO_RANDOM_TURN_BATCH_ORDER_SEED="${GRPO_RANDOM_TURN_BATCH_ORDER_SEED:-0}"
export GRPO_BATCH_ORDER_LOG="${GRPO_BATCH_ORDER_LOG:-0}"
export GRPO_FORMAT_ERROR_RETRY_REWARD="${GRPO_FORMAT_ERROR_RETRY_REWARD:--1.5}"
export GRPO_FORMAT_ERROR_FINAL_REWARD="${GRPO_FORMAT_ERROR_FINAL_REWARD:--2.5}"

if [ "${RESET_GRPO_RL_ONLY_RESULTS_ON_START}" = "1" ]; then
    rm -rf "${GRPO_RL_ONLY_RESULTS_DIR}"
fi
mkdir -p "${GRPO_RL_ONLY_RESULTS_DIR}"
mkdir -p "${GRPO_EPOCH_SYNC_DIR}"
mkdir -p "${TENSORBOARD_DIR}"
rm -f "${GRPO_EPOCH_SYNC_DIR}"/epoch_*.ack.json "${GRPO_EPOCH_SYNC_DIR}"/epoch_*.ack.json.tmp
rm -f "${GRPO_EPOCH_SYNC_DIR}"/epoch_*.error.json "${GRPO_EPOCH_SYNC_DIR}"/epoch_*.error.json.tmp
rm -f "${GRPO_EPOCH_SYNC_DIR}"/trainer_state.json "${GRPO_EPOCH_SYNC_DIR}"/trainer_state.json.tmp
rm -f "${GRPO_EPOCH_SYNC_DIR}"/trainer_profile.json "${GRPO_EPOCH_SYNC_DIR}"/trainer_profile.json.tmp
rm -f "${GRPO_EPOCH_SYNC_DIR}"/trainer_profile_applied.json "${GRPO_EPOCH_SYNC_DIR}"/trainer_profile_applied.json.tmp
rm -f "${GRPO_EPOCH_SYNC_DIR}"/trainer_profile_applied_rollout_*.json "${GRPO_EPOCH_SYNC_DIR}"/trainer_profile_applied_rollout_*.json.tmp
python3 - "${GRPO_EPOCH_SYNC_DIR}/control.json" <<'PY'
import json
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "epoch_id": 0,
    "status": "idle",
    "updated_at": time.time(),
}
tmp = path.with_suffix(path.suffix + ".tmp")
tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
tmp.replace(path)
print(f"[INIT] reset epoch sync state: {path}")
PY

python3 - "${GRPO_EPOCH_SYNC_DIR}/eval_manifest.json" "${TRAIN_VARIANT:-grpo_rl_only}" "${SAVE_CKPT}" "${SAVE_HF_ROOT}" "${HF_CKPT}" "${EXPORT_HF_CHECKPOINTS_FOR_EVAL}" <<'PY'
import json
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
train_variant = sys.argv[2]
save_ckpt = sys.argv[3]
save_hf_root = sys.argv[4]
hf_checkpoint = sys.argv[5]
export_hf = str(sys.argv[6]).strip() == "1"
payload = {
    "train_variant": train_variant,
    "save_ckpt": save_ckpt,
    "save_hf_root": save_hf_root,
    "hf_checkpoint": hf_checkpoint,
    "export_hf_checkpoints_for_eval": export_hf,
    "updated_at": time.time(),
}
tmp = path.with_suffix(path.suffix + ".tmp")
tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
tmp.replace(path)
print(f"[INIT] wrote eval manifest: {path}")
PY

if [ "${RESET_SKILLS_AGENT_EPOCH_RUNS_ON_START}" = "1" ]; then
    rm -rf "${SKILLS_AGENT_RUN_ROOT}"
    mkdir -p "${SKILLS_AGENT_RUN_ROOT}"
    echo "[INIT] reset skills_agent epoch run artifacts: ${SKILLS_AGENT_RUN_ROOT}"
fi
if [ "${RESET_GRPO_RL_ONLY_RESULTS_ON_START}" = "1" ]; then
    echo "[INIT] reset grpo_rl_only result artifacts: ${GRPO_RL_ONLY_RESULTS_DIR}"
fi

SAVE_INTERVAL="${SAVE_INTERVAL:-6}"
EVAL_INTERVAL="${EVAL_INTERVAL:-}"
CKPT_FORMAT="${CKPT_FORMAT:-torch}"
CKPT_FULLY_PARALLEL_SAVE="${CKPT_FULLY_PARALLEL_SAVE:-0}"
RESUME_REQUIRE_DISTRIB_OPTIM="${RESUME_REQUIRE_DISTRIB_OPTIM:-1}"

find_resume_checkpoint_step() {
   local checkpoint_root="$1"
   local require_distrib_optim="$2"
   python3 - "${checkpoint_root}" "${require_distrib_optim}" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).expanduser()
require_distrib_optim = str(sys.argv[2]).strip().lower() in {"1", "true", "yes", "on"}
tracker = root / "latest_checkpointed_iteration.txt"


def warn(message: str) -> None:
    print(message, file=sys.stderr)


def iter_number(path: Path) -> int | None:
    match = re.fullmatch(r"iter_(\d{7})", path.name)
    return int(match.group(1)) if match else None


def rank_dirs(iter_dir: Path) -> list[Path]:
    return sorted(
        path for path in iter_dir.iterdir()
        if path.is_dir() and path.name.startswith("mp_rank_")
    )


def missing_files(iter_dir: Path) -> list[str]:
    missing: list[str] = []
    ranks = rank_dirs(iter_dir)
    if not ranks:
        return [f"{iter_dir}: no mp_rank_* directories"]
    for rank_dir in ranks:
        model_state = rank_dir / "model_optim_rng.pt"
        if not model_state.is_file() or model_state.stat().st_size <= 0:
            missing.append(str(model_state))
        if require_distrib_optim:
            distrib_optim = rank_dir / "distrib_optim.pt"
            if not distrib_optim.is_file() or distrib_optim.stat().st_size <= 0:
                missing.append(str(distrib_optim))
    return missing


def is_complete(iter_dir: Path) -> bool:
    return not missing_files(iter_dir)


if not root.is_dir():
    warn(f"[WARN] checkpoint root does not exist: {root}")
    raise SystemExit(2)

iter_dirs = sorted(
    (path for path in root.iterdir() if path.is_dir() and iter_number(path) is not None),
    key=lambda path: iter_number(path) or -1,
    reverse=True,
)
if not iter_dirs:
    warn(f"[WARN] no iter_* checkpoints found under {root}")
    raise SystemExit(2)

latest_step: int | None = None
if tracker.is_file():
    raw = tracker.read_text(encoding="utf-8", errors="ignore").strip()
    try:
        latest_step = int(raw)
    except ValueError:
        warn(f"[WARN] invalid latest_checkpointed_iteration.txt content under {root}: {raw!r}")

if latest_step is not None:
    latest_dir = root / f"iter_{latest_step:07d}"
    if latest_dir.is_dir() and is_complete(latest_dir):
        print("")
        raise SystemExit(0)
    missing = missing_files(latest_dir) if latest_dir.is_dir() else [str(latest_dir)]
    warn(
        "[WARN] latest checkpoint is incomplete and will not be used for resume: "
        f"step={latest_step} missing={missing[:8]}"
    )

for iter_dir in iter_dirs:
    step = iter_number(iter_dir)
    if step is None:
        continue
    if latest_step is not None and step >= latest_step:
        continue
    if is_complete(iter_dir):
        warn(f"[WARN] falling back to previous complete checkpoint step={step} under {root}")
        print(step)
        raise SystemExit(0)

warn(f"[WARN] no complete checkpoint found under {root}; auto-resume disabled")
raise SystemExit(2)
PY
}

CKPT_ARGS=(
   --megatron-to-hf-mode bridge
   --hf-checkpoint "${HF_CKPT}"
   --ref-load "${REF_LOAD}"
   --load "${INIT_LOAD}"
   --save "${SAVE_CKPT}"
   --ckpt-format "${CKPT_FORMAT}"
)
if [ ! -d "${INIT_LOAD}" ]; then
   echo "[FATAL] INIT_LOAD does not exist: ${INIT_LOAD}" >&2
   echo "[FATAL] Set INIT_LOAD to a valid HF checkpoint or Megatron checkpoint root before launching." >&2
   exit 1
fi
echo "[INIT] EXPORT_HF_CHECKPOINTS_FOR_EVAL=${EXPORT_HF_CHECKPOINTS_FOR_EVAL}"
echo "[INIT] HF_CKPT=${HF_CKPT}"
echo "[INIT] REF_LOAD=${REF_LOAD}"
echo "[INIT] INIT_LOAD=${INIT_LOAD}"
echo "[INIT] SAVE_CKPT=${SAVE_CKPT}"
echo "[INIT] SAVE_HF_ROOT=${SAVE_HF_ROOT}"
echo "[INIT] CKPT_FORMAT=${CKPT_FORMAT}"
echo "[INIT] CKPT_FULLY_PARALLEL_SAVE=${CKPT_FULLY_PARALLEL_SAVE}"
echo "[INIT] gpu layout: NUM_GPUS=${NUM_GPUS} ACTOR_GPUS=${ACTOR_GPUS} ROLLOUT_GPUS=${ROLLOUT_GPUS} PRM_GPUS=${PRM_GPUS} GRPO_PRM_ENABLE=${GRPO_PRM_ENABLE}"
echo "[INIT] training defaults: TRAIN_LR=${TRAIN_LR} KL_LOSS_COEF=${KL_LOSS_COEF} ENTROPY_COEF=${ENTROPY_COEF} LR_DECAY_STYLE=${LR_DECAY_STYLE} MIN_LR=${MIN_LR} LR_WARMUP_ITERS=${LR_WARMUP_ITERS} LR_DECAY_ITERS=${LR_DECAY_ITERS:-<auto>} SKILLS_AGENT_TRAIN_TEMPERATURE=${SKILLS_AGENT_TRAIN_TEMPERATURE} SKILLS_AGENT_TRAIN_TOP_P=${SKILLS_AGENT_TRAIN_TOP_P} SKILLS_AGENT_TRAIN_TOP_K=${SKILLS_AGENT_TRAIN_TOP_K} SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE=${SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE} SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF=${SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF} SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF=${SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF}"
echo "[INIT] reward baseline: GRPO_PURE_GRPO_EPISODE_REWARD_ONLY=${GRPO_PURE_GRPO_EPISODE_REWARD_ONLY}"
echo "[INIT] recovery advantage floor: enabled=${GRPO_RECOVERY_ADVANTAGE_FLOOR_ENABLED} floor=${GRPO_RECOVERY_ADVANTAGE_FLOOR} final_correct_only=${GRPO_RECOVERY_ADVANTAGE_FINAL_CORRECT_ONLY}"
if [ "${EXPORT_HF_CHECKPOINTS_FOR_EVAL}" = "1" ]; then
   mkdir -p "${SAVE_HF_ROOT}"
   CKPT_ARGS+=(--save-hf "${SAVE_HF_ROOT}/iter_{rollout_id:07d}")
   echo "[INIT] HF checkpoint export enabled: ${SAVE_HF_ROOT}"
else
   echo "[WARN] HF checkpoint export disabled; post-training all-checkpoint evaluation will not be available."
fi
if [ "${CKPT_FULLY_PARALLEL_SAVE}" != "1" ]; then
   CKPT_ARGS+=(--no-ckpt-fully-parallel-save)
   echo "[INIT] fully parallel distributed checkpoint save disabled for stability"
fi
CKPT_ARGS+=(--save-interval "${SAVE_INTERVAL}")
AUTO_RESUME_SAVE_CKPT="${AUTO_RESUME_SAVE_CKPT:-0}"
FORCE_RESUME_CKPT_STEP="${FORCE_RESUME_CKPT_STEP:-${RESUME_CKPT_STEP:-}}"
echo "[INIT] AUTO_RESUME_SAVE_CKPT=${AUTO_RESUME_SAVE_CKPT} FORCE_RESUME_CKPT_STEP=${FORCE_RESUME_CKPT_STEP:-<none>}"
if [ -n "${FORCE_RESUME_CKPT_STEP}" ]; then
   if [[ ! "${FORCE_RESUME_CKPT_STEP}" =~ ^[0-9]+$ ]]; then
      echo "Error: RESUME_CKPT_STEP/FORCE_RESUME_CKPT_STEP must be a non-negative integer."
      echo "Current: FORCE_RESUME_CKPT_STEP=${FORCE_RESUME_CKPT_STEP}"
      exit 1
   fi
   RESUME_CKPT_STEP="$((10#${FORCE_RESUME_CKPT_STEP}))"
   FORCE_RESUME_CKPT_DIR="$(printf "%s/iter_%07d" "${SAVE_CKPT}" "${RESUME_CKPT_STEP}")"
   if [ ! -d "${FORCE_RESUME_CKPT_DIR}" ]; then
      echo "Error: requested resume checkpoint does not exist: ${FORCE_RESUME_CKPT_DIR}" >&2
      exit 1
   fi
   CKPT_ARGS+=(--load "${SAVE_CKPT}" --ckpt-step "${RESUME_CKPT_STEP}")
   echo "[INIT] forced resume enabled: loading checkpoint step=${RESUME_CKPT_STEP} from ${SAVE_CKPT}"
elif [ "${AUTO_RESUME_SAVE_CKPT}" = "1" ] && [ -f "${SAVE_CKPT}/latest_checkpointed_iteration.txt" ]; then
   if RESUME_CKPT_STEP="$(find_resume_checkpoint_step "${SAVE_CKPT}" "${RESUME_REQUIRE_DISTRIB_OPTIM}")"; then
      CKPT_ARGS+=(--load "${SAVE_CKPT}")
      if [ -n "${RESUME_CKPT_STEP}" ]; then
         CKPT_ARGS+=(--ckpt-step "${RESUME_CKPT_STEP}")
         echo "[INIT] auto-resume enabled: loading fallback complete checkpoint step=${RESUME_CKPT_STEP} from ${SAVE_CKPT}"
      else
         echo "[INIT] auto-resume enabled: loading latest complete checkpoint from ${SAVE_CKPT}"
      fi
   else
      echo "[WARN] auto-resume requested but no complete checkpoint is available under ${SAVE_CKPT}; starting from ref/hf checkpoint"
   fi
elif [ -f "${SAVE_CKPT}/latest_checkpointed_iteration.txt" ]; then
   echo "[INIT] fresh start requested: existing checkpoint tracker under ${SAVE_CKPT} will be ignored."
   echo "[INIT] To resume it, set AUTO_RESUME_SAVE_CKPT=1 or RESUME_CKPT_STEP=<step>."
else
   echo "[INIT] fresh start requested: loading INIT_LOAD=${INIT_LOAD}"
fi
if [ "${RESUME_MODEL_ONLY:-0}" = "1" ]; then
   CKPT_ARGS+=(--no-load-optim --no-load-rng)
   echo "[INIT] RESUME_MODEL_ONLY=1: loading checkpoint model weights only; optimizer/rng state will be reset"
fi

ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-2048}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-14336}"
ROLLOUT_MAX_PROMPT_LEN="${ROLLOUT_MAX_PROMPT_LEN:-12288}"
EVAL_MAX_CONTEXT_LEN="${EVAL_MAX_CONTEXT_LEN:-32768}"
if [ -z "${SGLANG_CONTEXT_LENGTH:-}" ]; then
   SGLANG_CONTEXT_LENGTH="${ROLLOUT_MAX_CONTEXT_LEN}"
fi
echo "[INIT] Training rollout SGLang context length: ${SGLANG_CONTEXT_LENGTH}"
echo "[INIT] Final eval context length (separate infer-only service): ${EVAL_MAX_CONTEXT_LEN}"
export SKILLS_AGENT_MAIN_MAX_TOKENS="${SKILLS_AGENT_MAIN_MAX_TOKENS:-${ROLLOUT_MAX_RESPONSE_LEN}}"
DEFAULT_OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS=$((SKILLS_AGENT_MAIN_MAX_TOKENS + 64))
export OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS="${OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS:-${DEFAULT_OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS}}"
export GRPO_MAX_TRAIN_SAMPLE_TOKENS="${GRPO_MAX_TRAIN_SAMPLE_TOKENS:-${ROLLOUT_MAX_CONTEXT_LEN}}"
NUM_ROLLOUT="${NUM_ROLLOUT:-100000000}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-16}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT:-4}"
EXTRA_ROLLOUTS_AFTER_RESUME="${EXTRA_ROLLOUTS_AFTER_RESUME:-}"
if [ -n "${EXTRA_ROLLOUTS_AFTER_RESUME}" ]; then
   if [[ ! "${EXTRA_ROLLOUTS_AFTER_RESUME}" =~ ^[0-9]+$ ]]; then
      echo "Error: EXTRA_ROLLOUTS_AFTER_RESUME must be a non-negative integer."
      echo "Current: EXTRA_ROLLOUTS_AFTER_RESUME=${EXTRA_ROLLOUTS_AFTER_RESUME}"
      exit 1
   fi
   RESUME_BASE_STEP="${RESUME_CKPT_STEP:-}"
   if [ -z "${RESUME_BASE_STEP}" ] && [ -f "${SAVE_CKPT}/latest_checkpointed_iteration.txt" ]; then
      RESUME_BASE_STEP="$(tr -d '[:space:]' < "${SAVE_CKPT}/latest_checkpointed_iteration.txt")"
   fi
   if [[ "${RESUME_BASE_STEP}" =~ ^[0-9]+$ ]]; then
      NUM_ROLLOUT=$((RESUME_BASE_STEP + 1 + EXTRA_ROLLOUTS_AFTER_RESUME))
      echo "[INIT] EXTRA_ROLLOUTS_AFTER_RESUME=${EXTRA_ROLLOUTS_AFTER_RESUME}; setting NUM_ROLLOUT=${NUM_ROLLOUT} from resume_step=${RESUME_BASE_STEP}"
   else
      echo "[WARN] EXTRA_ROLLOUTS_AFTER_RESUME was set but no numeric resume step was found; keeping NUM_ROLLOUT=${NUM_ROLLOUT}"
   fi
fi
echo "[INIT] rollout limits: NUM_ROLLOUT=${NUM_ROLLOUT} ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE} N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT} NUM_STEPS_PER_ROLLOUT=${NUM_STEPS_PER_ROLLOUT}"

ROLLOUT_ARGS=(
   --disable-rollout-global-dataset
   --rollout-function-path grpo_rollout.generate_rollout_grpo

   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
   --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}"
   --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN}"
   --rollout-temperature "${SKILLS_AGENT_TRAIN_TEMPERATURE}"
   --rollout-top-p "${SKILLS_AGENT_TRAIN_TOP_P}"
   --rollout-top-k "${SKILLS_AGENT_TRAIN_TOP_K}"
   --reward-key score

   --num-steps-per-rollout "${NUM_STEPS_PER_ROLLOUT}"
)

TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-2}"
PIPELINE_MODEL_PARALLEL_SIZE="${PIPELINE_MODEL_PARALLEL_SIZE:-1}"
CONTEXT_PARALLEL_SIZE="${CONTEXT_PARALLEL_SIZE:-1}"
EXPERT_MODEL_PARALLEL_SIZE="${EXPERT_MODEL_PARALLEL_SIZE:-1}"
EXPERT_TENSOR_PARALLEL_SIZE="${EXPERT_TENSOR_PARALLEL_SIZE:-${TENSOR_MODEL_PARALLEL_SIZE}}"
if [ "${EXPERT_MODEL_PARALLEL_SIZE}" = "1" ] && [ "${EXPERT_TENSOR_PARALLEL_SIZE}" != "${TENSOR_MODEL_PARALLEL_SIZE}" ]; then
   echo "[WARN] EP=1 dense run requires ETP to match TP for complete Megatron torch checkpoints; overriding ETP=${EXPERT_TENSOR_PARALLEL_SIZE} -> ${TENSOR_MODEL_PARALLEL_SIZE}"
   EXPERT_TENSOR_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE}"
fi
echo "[INIT] parallel sizes: TP=${TENSOR_MODEL_PARALLEL_SIZE} PP=${PIPELINE_MODEL_PARALLEL_SIZE} CP=${CONTEXT_PARALLEL_SIZE} EP=${EXPERT_MODEL_PARALLEL_SIZE} ETP=${EXPERT_TENSOR_PARALLEL_SIZE}"

PERF_ARGS=(
   --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE}"
   --sequence-parallel
   --pipeline-model-parallel-size "${PIPELINE_MODEL_PARALLEL_SIZE}"
   --context-parallel-size "${CONTEXT_PARALLEL_SIZE}"
   --expert-model-parallel-size "${EXPERT_MODEL_PARALLEL_SIZE}"
   --expert-tensor-parallel-size "${EXPERT_TENSOR_PARALLEL_SIZE}"

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 4096
   --log-probs-chunk-size 1024
)

GRPO_ARGS=(
   --disable-rewards-normalization
   --use-dynamic-global-batch-size
   --advantage-estimator grpo
   --loss-type custom_loss
   --custom-loss-function-path grpo_loss.grpo_loss_function
   --use-kl-loss
   --kl-loss-coef "${KL_LOSS_COEF}"
   --kl-loss-type k2
   --entropy-coef "${ENTROPY_COEF}"
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${TRAIN_LR}"
   --lr-decay-style "${LR_DECAY_STYLE}"
   --min-lr "${MIN_LR}"
   --lr-warmup-iters "${LR_WARMUP_ITERS}"
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)
if [ -n "${LR_DECAY_ITERS}" ]; then
   OPTIMIZER_ARGS+=(--lr-decay-iters "${LR_DECAY_ITERS}")
fi

EVAL_ARGS=()
if [ -n "${EVAL_INTERVAL}" ]; then
   EVAL_ARGS+=(--eval-interval "${EVAL_INTERVAL}")
fi
EVAL_ARGS+=(--eval-max-context-len "${EVAL_MAX_CONTEXT_LEN}")

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-dtype bfloat16
   --sglang-tool-call-parser "${TOOL_CALL_PARSER}"
   --sglang-mem-fraction-static "${MEM_FRACTION_STATIC}"
   --sglang-context-length "${SGLANG_CONTEXT_LENGTH}"
)
if [ -n "${REASONING_PARSER}" ]; then
   SGLANG_ARGS+=(--sglang-reasoning-parser "${REASONING_PARSER}")
fi

PRM_ARGS=()
if [ "${GRPO_PRM_ENABLE}" = "1" ]; then
   PRM_ARGS=(
      --prm-enable
      --prm-num-gpus "${PRM_GPUS}"
      --prm-num-gpus-per-engine 1
      --prm-model-path "${PRM_MODEL_PATH}"
      --prm-m "${PRM_M}"
      --prm-temperature "${PRM_TEMPERATURE:-0.0}"
      --prm-max-new-tokens "${PRM_MAX_NEW_TOKENS}"
   )
fi

CUSTOM_ARGS=(
   --custom-generate-function-path grpo_api_server.generate
   --custom-rm-path grpo_api_server.reward_func
)

MISC_ARGS=(
   --bf16
   --recompute-loss-function
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --async-train-pipeline
)

USE_WANDB=${USE_WANDB:-1}
WANDB_PROJECT=${WANDB_PROJECT:-openclaw_rl}
WANDB_MODE=${WANDB_MODE:-offline}
WANDB_DIR=${WANDB_DIR:-${SCRIPT_DIR}/wandb/qwen3_8b_grpo_rl_only}
mkdir -p "${WANDB_DIR}"
TB_PROJECT_NAME=${TB_PROJECT_NAME:-openclaw_rl}
TB_EXPERIMENT_NAME=${TB_EXPERIMENT_NAME:-qwen3_8b_grpo_rl_only}
WANDB_GROUP=${WANDB_GROUP:-qwen3-8b-grpo-rl-only}
TB_ARGS=(
  --use-tensorboard
  --tb-project-name ${TB_PROJECT_NAME}
  --tb-experiment-name ${TB_EXPERIMENT_NAME}
)
if [ "${USE_WANDB}" = "1" ]; then
  WANDB_ARGS=(
    --use-wandb
    --wandb-mode ${WANDB_MODE}
    --wandb-dir ${WANDB_DIR}
    --wandb-project ${WANDB_PROJECT}
    --wandb-group ${WANDB_GROUP}
  )
  WANDB_KEY_VALUE=${WANDB_KEY:-${WANDB_API_KEY:-}}
  if [ "${WANDB_MODE}" != "offline" ] && [ -n "${WANDB_KEY_VALUE}" ]; then
    WANDB_ARGS+=(--wandb-key ${WANDB_KEY_VALUE})
  fi
else
  WANDB_ARGS=()
fi

export OPENCLAW_EVAL_MODE="${OPENCLAW_EVAL_MODE:-1}"

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
echo "[INIT] Ray temp dir: ${RAY_TMPDIR}"
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265 --temp-dir="${RAY_TMPDIR}"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_ROOT}:${SCRIPT_DIR}:${SLIME_ROOT}:${REPO_ROOT}\",
    \"PATH\": \"${PATH}\",
    \"LD_LIBRARY_PATH\": \"${LD_LIBRARY_PATH}\",
    \"CUDA_HOME\": \"${CUDA_HOME}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"${PYTORCH_CUDA_ALLOC_CONF}\",
    \"PYTORCH_ALLOC_CONF\": \"${PYTORCH_ALLOC_CONF}\",
    \"RAY_TMPDIR\": \"${RAY_TMPDIR}\",
    \"TMPDIR\": \"${TMPDIR}\",
    \"TEMP\": \"${TEMP}\",
    \"TMP\": \"${TMP}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"OPENCLAW_EVAL_MODE\": \"${OPENCLAW_EVAL_MODE}\",
    \"SKILLS_AGENT_TRAIN_TOP_P\": \"${SKILLS_AGENT_TRAIN_TOP_P}\",
    \"SKILLS_AGENT_TRAIN_TOP_K\": \"${SKILLS_AGENT_TRAIN_TOP_K}\",
    \"GRPO_W_RL\": \"${GRPO_W_RL}\",
    \"GRPO_W_DISTILL\": \"${GRPO_W_DISTILL}\",
    \"GRPO_TEACHER_ADV_TANH_CLIP\": \"${GRPO_TEACHER_ADV_TANH_CLIP}\",
    \"GRPO_RL_ADV_TANH_CLIP\": \"${GRPO_RL_ADV_TANH_CLIP}\",
    \"GRPO_NUMERIC_SANITIZE_ABS_CLIP\": \"${GRPO_NUMERIC_SANITIZE_ABS_CLIP}\",
    \"GRPO_LOGITS_SANITIZE_ABS_CLIP\": \"${GRPO_LOGITS_SANITIZE_ABS_CLIP}\",
    \"GRPO_LOGPROB_SANITIZE_ABS_CLIP\": \"${GRPO_LOGPROB_SANITIZE_ABS_CLIP}\",
    \"GRPO_POLICY_LOG_RATIO_CLIP\": \"${GRPO_POLICY_LOG_RATIO_CLIP}\",
    \"GRPO_KL_LOG_RATIO_CLIP\": \"${GRPO_KL_LOG_RATIO_CLIP}\",
    \"GRPO_DROP_POSITIVE_CONFIRMED_ERROR_TURN_ADVANTAGE_SAMPLES\": \"${GRPO_DROP_POSITIVE_CONFIRMED_ERROR_TURN_ADVANTAGE_SAMPLES}\",
    \"GRPO_RECOVERY_ADVANTAGE_FLOOR_ENABLED\": \"${GRPO_RECOVERY_ADVANTAGE_FLOOR_ENABLED}\",
    \"GRPO_RECOVERY_ADVANTAGE_FLOOR\": \"${GRPO_RECOVERY_ADVANTAGE_FLOOR}\",
    \"GRPO_RECOVERY_ADVANTAGE_FINAL_CORRECT_ONLY\": \"${GRPO_RECOVERY_ADVANTAGE_FINAL_CORRECT_ONLY}\",
    \"OPENCLAW_RECORD_ENABLED\": \"${OPENCLAW_RECORD_ENABLED}\",
    \"OPENCLAW_RECORD_FILE\": \"${OPENCLAW_RECORD_FILE}\",
    \"OPENCLAW_PRM_RECORD_FILE\": \"${OPENCLAW_PRM_RECORD_FILE}\",
    \"OPENCLAW_PURGE_RECORD_FILES_ON_PAUSE\": \"${OPENCLAW_PURGE_RECORD_FILES_ON_PAUSE}\",
    \"OPENCLAW_WAIT_FOR_SUBMISSION_RESUME\": \"${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME}\",
    \"OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_TIMEOUT_SECONDS\": \"${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_TIMEOUT_SECONDS}\",
    \"OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_POLL_SECONDS\": \"${OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_POLL_SECONDS}\",
    \"OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS\": \"${OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS}\",
    \"SKILLS_AGENT_SANITIZE_TOOL_RETURN\": \"${SKILLS_AGENT_SANITIZE_TOOL_RETURN}\",
    \"SKILLS_AGENT_REDACT_PRINT_PATHS\": \"${SKILLS_AGENT_REDACT_PRINT_PATHS}\",
    \"SKILLS_AGENT_REQUIRE_PRINT_IN_CODE\": \"${SKILLS_AGENT_REQUIRE_PRINT_IN_CODE}\",
    \"SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS\": \"${SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS}\",
    \"SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS\": \"${SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS}\",
    \"SKILLS_AGENT_TRUNCATE_OUTPUT\": \"${SKILLS_AGENT_TRUNCATE_OUTPUT}\",
    \"SKILLS_AGENT_HARD_ABORT_ON_OBSERVATION_POLICY\": \"${SKILLS_AGENT_HARD_ABORT_ON_OBSERVATION_POLICY}\",
    \"SKILLS_AGENT_OBSERVATION_MAX_CHARS\": \"${SKILLS_AGENT_OBSERVATION_MAX_CHARS}\",
    \"SKILLS_AGENT_FULL_FILELIST_MIN_ITEMS\": \"${SKILLS_AGENT_FULL_FILELIST_MIN_ITEMS}\",
    \"SKILLS_AGENT_POLICY_ABORT_REWARD_DELTA\": \"${SKILLS_AGENT_POLICY_ABORT_REWARD_DELTA}\",
    \"SKILLS_AGENT_INVALID_ACTION_WARNING_REWARD_DELTA\": \"${SKILLS_AGENT_INVALID_ACTION_WARNING_REWARD_DELTA}\",
    \"SKILLS_AGENT_MAX_INVALID_ACTION_WARNING_REWARD_PENALTY\": \"${SKILLS_AGENT_MAX_INVALID_ACTION_WARNING_REWARD_PENALTY}\",
    \"SLIME_DYNAMIC_STEPS_BY_SAMPLE_COUNT\": \"${SLIME_DYNAMIC_STEPS_BY_SAMPLE_COUNT}\",
    \"SLIME_DYNAMIC_STEPS_THRESHOLDS\": \"${SLIME_DYNAMIC_STEPS_THRESHOLDS}\",
    \"SLIME_DYNAMIC_STEPS_VALUES\": \"${SLIME_DYNAMIC_STEPS_VALUES}\",
    \"TENSORBOARD_DIR\": \"${TENSORBOARD_DIR}\",
    \"OPENCLAW_PRM_CONTEXT_LENGTH\": \"${OPENCLAW_PRM_CONTEXT_LENGTH}\",
    \"OPENCLAW_PRM_PROMPT_RESERVE_TOKENS\": \"${OPENCLAW_PRM_PROMPT_RESERVE_TOKENS}\",
    \"OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS\": \"${OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS}\",
    \"OPENCLAW_TEACHER_LP_MAX_CONCURRENCY\": \"${OPENCLAW_TEACHER_LP_MAX_CONCURRENCY}\",
    \"GRPO_DISABLE_DISTILL\": \"${GRPO_DISABLE_DISTILL}\",
    \"GRPO_REWARD_MODE\": \"${GRPO_REWARD_MODE}\",
    \"GRPO_PURE_GRPO_EPISODE_REWARD_ONLY\": \"${GRPO_PURE_GRPO_EPISODE_REWARD_ONLY}\",
    \"GRPO_DIRECTION_LOCKED_MAG_FLOOR\": \"${GRPO_DIRECTION_LOCKED_MAG_FLOOR}\",
    \"GRPO_DIRECTION_LOCKED_STEP_TANH_TEMP\": \"${GRPO_DIRECTION_LOCKED_STEP_TANH_TEMP}\",
    \"GRPO_FINAL_REWARD_RAW_SCALE\": \"${GRPO_FINAL_REWARD_RAW_SCALE}\",
    \"GRPO_FINAL_REWARD_GROUP_BONUS_SCALE\": \"${GRPO_FINAL_REWARD_GROUP_BONUS_SCALE}\",
    \"GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_ENABLED\": \"${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_ENABLED}\",
    \"GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_MODE\": \"${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_MODE}\",
    \"GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_POWER\": \"${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_POWER}\",
    \"GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_FLOOR\": \"${GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_FLOOR}\",
    \"GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_ENABLED\": \"${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_ENABLED}\",
    \"GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_MODE\": \"${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_MODE}\",
    \"GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_POWER\": \"${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_POWER}\",
    \"GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_FLOOR\": \"${GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_FLOOR}\",
    \"GRPO_FAILED_EPISODE_PROGRESS_REWARD_SCALE\": \"${GRPO_FAILED_EPISODE_PROGRESS_REWARD_SCALE}\",
    \"GRPO_FAILED_EPISODE_DOC_REFERENCE_REWARD_SCALE\": \"${GRPO_FAILED_EPISODE_DOC_REFERENCE_REWARD_SCALE}\",
    \"GRPO_FAILED_EPISODE_KIT_REFERENCE_AUX_WEIGHT\": \"${GRPO_FAILED_EPISODE_KIT_REFERENCE_AUX_WEIGHT}\",
    \"GRPO_FAILED_EPISODE_TOOL_REFERENCE_REWARD_SCALE\": \"${GRPO_FAILED_EPISODE_TOOL_REFERENCE_REWARD_SCALE}\",
    \"GRPO_EQUALIZE_FAILED_EPISODE_BASE_REWARD\": \"${GRPO_EQUALIZE_FAILED_EPISODE_BASE_REWARD}\",
    \"GRPO_FAILED_EPISODE_BASE_REWARD\": \"${GRPO_FAILED_EPISODE_BASE_REWARD}\",
    \"GRPO_EQUALIZE_FAILED_EPISODE_SKIP_NEGATIVE_SHAPING\": \"${GRPO_EQUALIZE_FAILED_EPISODE_SKIP_NEGATIVE_SHAPING}\",
    \"GRPO_TRUNCATION_MAX_STEP_PENALTY_STEPS\": \"${GRPO_TRUNCATION_MAX_STEP_PENALTY_STEPS}\",
    \"GRPO_TRUNCATION_MAX_STEP_PENALTY_PER_STEP\": \"${GRPO_TRUNCATION_MAX_STEP_PENALTY_PER_STEP}\",
    \"GRPO_NON_TERMINAL_TURN_COST\": \"${GRPO_NON_TERMINAL_TURN_COST}\",
    \"GRPO_SUCCESS_LENGTH_PENALTY_PER_TURN\": \"${GRPO_SUCCESS_LENGTH_PENALTY_PER_TURN}\",
    \"GRPO_SUCCESS_LENGTH_PENALTY_MIN_REWARD\": \"${GRPO_SUCCESS_LENGTH_PENALTY_MIN_REWARD}\",
    \"GRPO_SUCCESS_LENGTH_PENALTY_GROUP_ACCURACY_THRESHOLD\": \"${GRPO_SUCCESS_LENGTH_PENALTY_GROUP_ACCURACY_THRESHOLD}\",
    \"GRPO_PLAN_DOC_SUCCESS_BONUS\": \"${GRPO_PLAN_DOC_SUCCESS_BONUS}\",
    \"GRPO_PLAN_CALL_SUCCESS_BONUS\": \"${GRPO_PLAN_CALL_SUCCESS_BONUS}\",
    \"GRPO_PLAN_PROGRESS_BUDGET\": \"${GRPO_PLAN_PROGRESS_BUDGET}\",
    \"GRPO_DATAFLOW_EXEC_ERROR_PROGRESS_BONUS_MULTIPLIER\": \"${GRPO_DATAFLOW_EXEC_ERROR_PROGRESS_BONUS_MULTIPLIER}\",
    \"GRPO_EXECUTION_ERROR_TURN_PENALTY\": \"${GRPO_EXECUTION_ERROR_TURN_PENALTY}\",
    \"GRPO_GROUP_NORMALIZATION_SOURCE_MODE\": \"${GRPO_GROUP_NORMALIZATION_SOURCE_MODE}\",
    \"GRPO_GROUP_NORMALIZATION_EXEC_ERROR_PENALTY\": \"${GRPO_GROUP_NORMALIZATION_EXEC_ERROR_PENALTY}\",
    \"GRPO_GROUP_NORMALIZATION_RETRY_FORMAT_ERROR_PENALTY\": \"${GRPO_GROUP_NORMALIZATION_RETRY_FORMAT_ERROR_PENALTY}\",
    \"GRPO_GROUP_NORMALIZATION_FINAL_FORMAT_ERROR_PENALTY\": \"${GRPO_GROUP_NORMALIZATION_FINAL_FORMAT_ERROR_PENALTY}\",
    \"GRPO_GROUP_NORMALIZATION_PREMATURE_FINAL_PENALTY\": \"${GRPO_GROUP_NORMALIZATION_PREMATURE_FINAL_PENALTY}\",
    \"GRPO_GROUP_NORMALIZATION_QUALITY_PENALTY_GROUP_ACCURACY_THRESHOLD\": \"${GRPO_GROUP_NORMALIZATION_QUALITY_PENALTY_GROUP_ACCURACY_THRESHOLD}\",
    \"GRPO_SUCCESS_REPLAY_ENABLED\": \"${GRPO_SUCCESS_REPLAY_ENABLED}\",
    \"GRPO_SUCCESS_REPLAY_MODE\": \"${GRPO_SUCCESS_REPLAY_MODE}\",
    \"GRPO_SUCCESS_REPLAY_ONLY_ALL_WRONG\": \"${GRPO_SUCCESS_REPLAY_ONLY_ALL_WRONG}\",
    \"GRPO_SUCCESS_REPLAY_MIN_CORRECTED_REWARD\": \"${GRPO_SUCCESS_REPLAY_MIN_CORRECTED_REWARD}\",
    \"SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_ACCURACY_THRESHOLD\": \"${SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_ACCURACY_THRESHOLD}\",
    \"SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_STREAK\": \"${SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_STREAK}\",
    \"SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_COUNT\": \"${SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_COUNT}\",
    \"SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_ACCURACY_THRESHOLD\": \"${SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_ACCURACY_THRESHOLD}\",
    \"SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_STREAK\": \"${SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_STREAK}\",
    \"SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_COUNT\": \"${SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_COUNT}\",
    \"SKILLS_AGENT_CURRICULUM_RELATIVE_STAGE_TRANSITION_MIN_EPOCH\": \"${SKILLS_AGENT_CURRICULUM_RELATIVE_STAGE_TRANSITION_MIN_EPOCH}\",
    \"SKILLS_AGENT_CURRICULUM_ENABLE_ROLLBACK\": \"${SKILLS_AGENT_CURRICULUM_ENABLE_ROLLBACK}\",
    \"SKILLS_AGENT_CURRICULUM_RELATIVE_REWARDS_NORMALIZATION\": \"${SKILLS_AGENT_CURRICULUM_RELATIVE_REWARDS_NORMALIZATION}\",
    \"SKILLS_AGENT_CURRICULUM_SINGLE_GROUP_RELATIVE_REWARD_OVERRIDE_ENABLED\": \"${SKILLS_AGENT_CURRICULUM_SINGLE_GROUP_RELATIVE_REWARD_OVERRIDE_ENABLED}\",
    \"GRPO_ZERO_ACCURACY_RESAMPLE_ENABLED\": \"${GRPO_ZERO_ACCURACY_RESAMPLE_ENABLED}\",
    \"GRPO_ZERO_ACCURACY_MAX_ATTEMPTS\": \"${GRPO_ZERO_ACCURACY_MAX_ATTEMPTS}\",
    \"GRPO_ZERO_ACCURACY_MIN_CORRECT\": \"${GRPO_ZERO_ACCURACY_MIN_CORRECT}\",
    \"GRPO_LOCAL_STEP_SCORE_ABS_CLIP\": \"${GRPO_LOCAL_STEP_SCORE_ABS_CLIP}\",
    \"GRPO_MAX_TRAIN_SAMPLE_TOKENS\": \"${GRPO_MAX_TRAIN_SAMPLE_TOKENS}\",
    \"GRPO_EPOCH_SYNC_DIR\": \"${GRPO_EPOCH_SYNC_DIR}\",
    \"GRPO_AUDIT_ENABLED\": \"${GRPO_AUDIT_ENABLED}\",
    \"GRPO_AUDIT_FILE\": \"${GRPO_AUDIT_FILE}\",
    \"GRPO_SESSION_AUDIT_FILE\": \"${GRPO_SESSION_AUDIT_FILE}\",
    \"GRPO_NEGATIVE_JUDGE_AUDIT_FILE\": \"${GRPO_NEGATIVE_JUDGE_AUDIT_FILE}\",
    \"GRPO_FINAL_REWARD_GROUP_SIZE\": \"${GRPO_FINAL_REWARD_GROUP_SIZE}\",
    \"GRPO_GROUP_SYNC_ENABLED\": \"${GRPO_GROUP_SYNC_ENABLED}\",
    \"GRPO_TURN_ALIGNED_BATCH_ORDER\": \"${GRPO_TURN_ALIGNED_BATCH_ORDER}\",
    \"GRPO_RANDOM_ALL_TURN_BATCH_ORDER\": \"${GRPO_RANDOM_ALL_TURN_BATCH_ORDER}\",
    \"GRPO_RANDOM_TURN_BATCH_ORDER_SEED\": \"${GRPO_RANDOM_TURN_BATCH_ORDER_SEED}\",
    \"GRPO_BATCH_ORDER_LOG\": \"${GRPO_BATCH_ORDER_LOG}\",
    \"GRPO_PRM_ENABLE\": \"${GRPO_PRM_ENABLE}\",
    \"GRPO_ENABLE_EPISODE_GROUNDEDNESS_JUDGE\": \"${GRPO_ENABLE_EPISODE_GROUNDEDNESS_JUDGE}\",
    \"GRPO_EPISODE_GROUNDEDNESS_DISABLE_THINKING\": \"${GRPO_EPISODE_GROUNDEDNESS_DISABLE_THINKING}\",
    \"GRPO_EPISODE_GUESS_PENALTY_REWARD\": \"${GRPO_EPISODE_GUESS_PENALTY_REWARD}\",
    \"GRPO_PRM_RESIDUAL_SCALE\": \"${GRPO_PRM_RESIDUAL_SCALE}\",
    \"GRPO_VERIFIED_FILELIST_BONUS\": \"${GRPO_VERIFIED_FILELIST_BONUS}\",
    \"GRPO_VERIFIED_PLAN_SKILL_BONUS\": \"${GRPO_VERIFIED_PLAN_SKILL_BONUS}\",
    \"GRPO_VERIFIED_PLAN_TOOLS_BONUS\": \"${GRPO_VERIFIED_PLAN_TOOLS_BONUS}\",
    \"GRPO_VERIFIED_PLAN_DOC_BONUS\": \"${GRPO_VERIFIED_PLAN_DOC_BONUS}\",
    \"GRPO_VERIFIED_REPEAT_OBSERVE_PENALTY\": \"${GRPO_VERIFIED_REPEAT_OBSERVE_PENALTY}\",
    \"GRPO_VERIFIED_WRONG_OBSERVE_PENALTY\": \"${GRPO_VERIFIED_WRONG_OBSERVE_PENALTY}\",
    \"GRPO_VERIFIED_PROGRESS_NEGATIVE_PENALTY\": \"${GRPO_VERIFIED_PROGRESS_NEGATIVE_PENALTY}\",
    \"GRPO_VERIFIED_GROUP_RARITY_DECAY_ENABLED\": \"${GRPO_VERIFIED_GROUP_RARITY_DECAY_ENABLED}\",
    \"GRPO_VERIFIED_GROUP_RARITY_DECAY_MODE\": \"${GRPO_VERIFIED_GROUP_RARITY_DECAY_MODE}\",
    \"GRPO_VERIFIED_GROUP_RARITY_DECAY_POWER\": \"${GRPO_VERIFIED_GROUP_RARITY_DECAY_POWER}\",
    \"GRPO_VERIFIED_GROUP_RARITY_DECAY_FLOOR\": \"${GRPO_VERIFIED_GROUP_RARITY_DECAY_FLOOR}\",
    \"GRPO_VERIFIED_PROCESS_REWARD_FLOOR\": \"${GRPO_VERIFIED_PROCESS_REWARD_FLOOR}\",
    \"GRPO_FINAL_ANSWER_TURN_REWARD_SCALE\": \"${GRPO_FINAL_ANSWER_TURN_REWARD_SCALE}\",
    \"GRPO_WRONG_FINAL_ANSWER_TURN_MIN_PENALTY\": \"${GRPO_WRONG_FINAL_ANSWER_TURN_MIN_PENALTY}\",
    \"GRPO_PREMATURE_FINAL_RETRY_REWARD\": \"${GRPO_PREMATURE_FINAL_RETRY_REWARD}\",
    \"GRPO_PREMATURE_FINAL_TERMINAL_MIN_REWARD\": \"${GRPO_PREMATURE_FINAL_TERMINAL_MIN_REWARD}\",
    \"GRPO_CONFIRMED_ERROR_TURN_REWARD_CEILING\": \"${GRPO_CONFIRMED_ERROR_TURN_REWARD_CEILING}\",
    \"GRPO_FORMAT_ERROR_RETRY_REWARD\": \"${GRPO_FORMAT_ERROR_RETRY_REWARD}\",
    \"GRPO_FORMAT_ERROR_FINAL_REWARD\": \"${GRPO_FORMAT_ERROR_FINAL_REWARD}\",
    \"SKILLS_AGENT_TRAIN_TEMPERATURE\": \"${SKILLS_AGENT_TRAIN_TEMPERATURE}\",
    \"SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE\": \"${SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE}\",
    \"SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF\": \"${SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF}\",
    \"SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF\": \"${SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 ${REPO_ROOT:-$PWD}/slime/train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${ACTOR_GPUS}" \
   --rollout-num-gpus "${ROLLOUT_GPUS}" \
   --num-gpus-per-node "${NUM_GPUS}" \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   ${TB_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   ${PRM_ARGS[@]}
