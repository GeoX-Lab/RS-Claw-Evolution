#!/bin/bash
# Formal slime SFT experiment launcher for OpenClaw plan-SFT data.
#
# Defaults are intentionally experiment-safe:
# - no held-out validation split is used unless SFT_ENABLE_VAL=1 is set
# - RL-judge-filtered data is preferred automatically
# - every run gets a timestamped RUN_TAG and separate ckpt/log/tensorboard dirs
# - Megatron torch-dist checkpoints are exported to HF safetensors after training
# - historical SFT rows with missing/null assistant step_loss_mask are normalized
#   to the slime default step_loss_mask=1 before training
# - error-causing assistant turns stay masked by default; set
#   SFT_MASK_ERROR_TURNS=0 for the Raw-Correct-Unmasked ablation
#
# Common usage:
#   SFT_DATA=/path/to/qwen3_32b_plan_correct_sft.rl_judged.parquet \
#   NUM_GPUS=2 \
#   bash training/run_qwen3_small_sft.sh
#
# Or point at the filtered JSONL; this script will create/use the parquet mirror:
#   SFT_RL_JUDGED_JSONL=/path/to/qwen3_32b_plan_correct_sft.rl_judged.jsonl \
#   bash training/run_qwen3_small_sft.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
SLIME_DIR="${SLIME_DIR:-${REPO_ROOT}/slime}"
MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-${REPO_ROOT}/Megatron-LM}"

RUN_TAG="${RUN_TAG:-qwen3-sft-$(date +%Y%m%d_%H%M%S)}"
SFT_EXPERIMENT_ROOT="${SFT_EXPERIMENT_ROOT:-${REPO_ROOT}/training/sft_runs/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-${SFT_EXPERIMENT_ROOT}/logs}"
TRAIN_LOG="${TRAIN_LOG:-${LOG_DIR}/train.log}"
MANIFEST_PATH="${MANIFEST_PATH:-${SFT_EXPERIMENT_ROOT}/manifest.json}"
mkdir -p "${SFT_EXPERIMENT_ROOT}" "${LOG_DIR}"

if [ "${SFT_DISABLE_TEE_LOG:-0}" != "1" ] && [ "${SFT_LOG_REDIRECTED:-0}" != "1" ]; then
    export SFT_LOG_REDIRECTED=1
    exec > >(tee -a "${TRAIN_LOG}") 2>&1
fi

export CONDA_ENV_DIR="${CONDA_ENV_DIR:-/opt/conda/envs/openclaw-rl}"
export CUDA_HOME="${CUDA_HOME:-${CONDA_ENV_DIR}}"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${MEGATRON_LM_PATH}:${SCRIPT_DIR}:${SLIME_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONBUFFERED="${PYTHONBUFFERED:-16}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ENV_DIR}/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="${PYTHON_BIN_FALLBACK:-python3}"
fi

NUM_GPUS="${NUM_GPUS:-2}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
if [ -z "${CUDA_VISIBLE_DEVICES}" ]; then
    CUDA_VISIBLE_DEVICES="$("${PYTHON_BIN}" - "${NUM_GPUS}" <<'PY'
import sys
n = max(1, int(sys.argv[1]))
print(",".join(str(i) for i in range(n)))
PY
)"
fi
export CUDA_VISIBLE_DEVICES

MODEL_CONFIG_PATH="${MODEL_CONFIG_PATH:-${SLIME_DIR}/scripts/models/qwen3-4B-Instruct-2507.sh}"
if [ ! -f "${MODEL_CONFIG_PATH}" ]; then
    MODEL_CONFIG_PATH="${SLIME_DIR}/scripts/models/qwen3-4B.sh"
fi
source "${MODEL_CONFIG_PATH}"

MODEL_LABEL="${MODEL_LABEL:-$(basename "${MODEL_CONFIG_PATH}" .sh)}"
SFT_DATA_RUN_DIR="${SFT_DATA_RUN_DIR:-${REPO_ROOT}/skills_agent/sft_data_runs/latest}"
SFT_DATA_DIR="${SFT_DATA_DIR:-${SFT_DATA_RUN_DIR}/sft}"
SFT_RL_JUDGED_JSONL="${SFT_RL_JUDGED_JSONL:-}"
SFT_RL_JUDGED_PARQUET="${SFT_RL_JUDGED_PARQUET:-}"

if [ -z "${SFT_RL_JUDGED_PARQUET}" ] && [ -n "${SFT_RL_JUDGED_JSONL}" ]; then
    SFT_RL_JUDGED_PARQUET="${SFT_RL_JUDGED_JSONL%.jsonl}.parquet"
fi

if [ -z "${SFT_DATA:-}" ]; then
    if [ -n "${SFT_RL_JUDGED_PARQUET}" ]; then
        SFT_DATA="${SFT_RL_JUDGED_PARQUET}"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.rl_judged.parquet" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.rl_judged.parquet"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.rl_judged.jsonl" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.rl_judged.jsonl"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.parquet" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.parquet"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.train.parquet" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_mid_plan_correct_sft.train.parquet"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.rl_judged.parquet" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.rl_judged.parquet"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.rl_judged.jsonl" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.rl_judged.jsonl"
    elif [ -f "${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.parquet" ]; then
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.parquet"
    else
        SFT_DATA="${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.train.parquet"
    fi
fi

jsonl_to_parquet_if_needed() {
    local jsonl_path="$1"
    local parquet_path="$2"
    if [ "${SFT_AUTO_CONVERT_JSONL_TO_PARQUET:-1}" != "1" ]; then
        return 0
    fi
    if [ ! -f "${jsonl_path}" ]; then
        return 0
    fi
    if [ -f "${parquet_path}" ] && [ "${parquet_path}" -nt "${jsonl_path}" ]; then
        return 0
    fi
    echo "[SFT] converting JSONL to parquet: ${jsonl_path} -> ${parquet_path}"
    "${PYTHON_BIN}" - "${jsonl_path}" "${parquet_path}" <<'PY'
import json
import sys
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit("pyarrow is required to convert JSONL to parquet") from exc

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
rows = []
with src.open("r", encoding="utf-8-sig") as f:
    for line_number, line in enumerate(f, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{src}:{line_number}: JSON decode failed: {exc}") from exc
        if not isinstance(row, dict):
            raise SystemExit(f"{src}:{line_number}: expected object row, got {type(row).__name__}")
        rows.append(row)
dst.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.Table.from_pylist(rows), dst)
print(f"[SFT] parquet rows={len(rows)} path={dst}")
PY
}

if [[ "${SFT_DATA}" == *.jsonl ]]; then
    SFT_JSONL_SOURCE="${SFT_DATA}"
    SFT_DATA="${SFT_CONVERTED_PARQUET:-${SFT_DATA%.jsonl}.parquet}"
    jsonl_to_parquet_if_needed "${SFT_JSONL_SOURCE}" "${SFT_DATA}"
elif [ -n "${SFT_RL_JUDGED_JSONL}" ] && [ "${SFT_DATA}" = "${SFT_RL_JUDGED_PARQUET}" ]; then
    jsonl_to_parquet_if_needed "${SFT_RL_JUDGED_JSONL}" "${SFT_RL_JUDGED_PARQUET}"
fi

HF_CKPT="${HF_CKPT:-${REPO_ROOT}/models/Qwen/Qwen3-4B-Instruct-2507}"
REF_LOAD="${REF_LOAD:-${HF_CKPT}_torch_dist}"
SAVE_CKPT="${SAVE_CKPT:-${REPO_ROOT}/ckpt/${MODEL_LABEL}-plan-sft_${RUN_TAG}}"
RESUME_LOAD="${RESUME_LOAD:-${REF_LOAD}}"
SAVE_HF_ROOT="${SAVE_HF_ROOT:-${SAVE_CKPT}_hf}"
CONVERT_TO_HF_SCRIPT="${CONVERT_TO_HF_SCRIPT:-${SLIME_DIR}/tools/convert_torch_dist_to_hf.py}"
CONVERT_HF_TO_TORCH_DIST_SCRIPT="${CONVERT_HF_TO_TORCH_DIST_SCRIPT:-${SLIME_DIR}/tools/convert_hf_to_torch_dist.py}"
ORIGIN_HF_DIR="${ORIGIN_HF_DIR:-${HF_CKPT}}"
SFT_EXPORT_HF="${SFT_EXPORT_HF:-1}"
SFT_EXPORT_ALL_HF="${SFT_EXPORT_ALL_HF:-1}"
SFT_FORCE_HF_EXPORT="${SFT_FORCE_HF_EXPORT:-1}"
SFT_AUTO_CONVERT_REF_LOAD="${SFT_AUTO_CONVERT_REF_LOAD:-1}"
SFT_REF_CONVERT_GPUS="${SFT_REF_CONVERT_GPUS:-1}"
SFT_REF_CONVERT_MASTER_PORT="${SFT_REF_CONVERT_MASTER_PORT:-12355}"
SFT_PRECHECK_ONLY="${SFT_PRECHECK_ONLY:-0}"
SFT_CONVERT_REF_ONLY="${SFT_CONVERT_REF_ONLY:-0}"
SFT_SANITIZE_TRAINABLE_ROWS="${SFT_SANITIZE_TRAINABLE_ROWS:-1}"
SFT_REUSE_SANITIZED_DATA="${SFT_REUSE_SANITIZED_DATA:-1}"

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
            echo "[SFT][ERROR] ${name} must be one of 1/0, true/false, yes/no, on/off; got '${value}'" >&2
            exit 1
            ;;
    esac
}

SFT_MASK_ERROR_TURNS="$(normalize_bool_flag SFT_MASK_ERROR_TURNS "${SFT_MASK_ERROR_TURNS:-1}")"
if [ "${SFT_MASK_ERROR_TURNS}" = "1" ]; then
    SFT_MASK_MODE="error_masked"
else
    SFT_MASK_MODE="error_unmasked"
fi
if [ "${SFT_MASK_ERROR_TURNS}" = "0" ] && [ "${SFT_SANITIZE_TRAINABLE_ROWS}" != "1" ]; then
    echo "[SFT][ERROR] SFT_MASK_ERROR_TURNS=0 requires SFT_SANITIZE_TRAINABLE_ROWS=1 so stored error masks can be removed safely." >&2
    exit 1
fi

SFT_NUM_EPOCH="${SFT_NUM_EPOCH:-2}"
SFT_ROLLOUT_BATCH_SIZE="${SFT_ROLLOUT_BATCH_SIZE:-4}"
SFT_GLOBAL_BATCH_SIZE="${SFT_GLOBAL_BATCH_SIZE:-4}"
SFT_MAX_TOKENS_PER_GPU="${SFT_MAX_TOKENS_PER_GPU:-20480}"
SFT_MAX_SAMPLE_TOKENS="${SFT_MAX_SAMPLE_TOKENS:-20480}"
SFT_LOG_PROBS_CHUNK_SIZE="${SFT_LOG_PROBS_CHUNK_SIZE:-256}"
SFT_RECOMPUTE_LOSS_FUNCTION="${SFT_RECOMPUTE_LOSS_FUNCTION:-1}"
SFT_RECOMPUTE_NUM_LAYERS="${SFT_RECOMPUTE_NUM_LAYERS:-1}"
SFT_EMPTY_UNUSED_MEMORY_LEVEL="${SFT_EMPTY_UNUSED_MEMORY_LEVEL:-1}"
SFT_LOSS_MASK_TYPE="${SFT_LOSS_MASK_TYPE:-qwen3}"
SFT_TENSOR_MODEL_PARALLEL_SIZE="${SFT_TENSOR_MODEL_PARALLEL_SIZE:-1}"
SFT_PIPELINE_MODEL_PARALLEL_SIZE="${SFT_PIPELINE_MODEL_PARALLEL_SIZE:-1}"
SFT_LR="${SFT_LR:-5e-6}"
SFT_MIN_LR="${SFT_MIN_LR:-5e-7}"
SFT_SAVE_INTERVAL="${SFT_SAVE_INTERVAL:-50}"
SFT_EXTRA_MEGATRON_ARGS="${SFT_EXTRA_MEGATRON_ARGS:---grad-reduce-in-bf16 --use-precision-aware-optimizer --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16}"
SFT_ENABLE_VAL="${SFT_ENABLE_VAL:-0}"
SFT_VAL_DATA="${SFT_VAL_DATA:-${SFT_DATA_DIR}/qwen3_32b_plan_correct_sft.val.parquet}"
SFT_EVAL_INTERVAL="${SFT_EVAL_INTERVAL:-${SFT_SAVE_INTERVAL}}"
SFT_VAL_MAX_SAMPLES="${SFT_VAL_MAX_SAMPLES:-0}"
SFT_WANDB_PROJECT="${SFT_WANDB_PROJECT:-openclaw_sft}"
SFT_WANDB_GROUP="${SFT_WANDB_GROUP:-${MODEL_LABEL}-plan-rs-sft}"
SFT_TENSORBOARD_DIR="${SFT_TENSORBOARD_DIR:-${SFT_EXPERIMENT_ROOT}/tensorboard}"
USE_WANDB="${USE_WANDB:-0}"
USE_TENSORBOARD="${USE_TENSORBOARD:-1}"
CLEAN_RAY_ON_START="${CLEAN_RAY_ON_START:-1}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${SFT_TENSORBOARD_DIR}}"

if [ ! -f "${SFT_DATA}" ]; then
    echo "[SFT][ERROR] SFT_DATA not found: ${SFT_DATA}" >&2
    echo "[SFT][HINT] Run filter_sft_with_rl_judge.sh first, or set SFT_DATA/SFT_RL_JUDGED_JSONL to the filtered file." >&2
    exit 1
fi
if [ "${SFT_ENABLE_VAL}" = "1" ] && [ ! -f "${SFT_VAL_DATA}" ]; then
    echo "[SFT][ERROR] SFT_ENABLE_VAL=1 but SFT_VAL_DATA not found: ${SFT_VAL_DATA}" >&2
    exit 1
fi
if [ "${SFT_EXPORT_HF}" = "1" ] && [ ! -f "${CONVERT_TO_HF_SCRIPT}" ]; then
    echo "[SFT][ERROR] HF conversion script not found: ${CONVERT_TO_HF_SCRIPT}" >&2
    exit 1
fi
if [ ! -d "${HF_CKPT}" ]; then
    echo "[SFT][ERROR] HF_CKPT directory not found: ${HF_CKPT}" >&2
    exit 1
fi

model_args_rotary_base() {
    local idx
    for ((idx = 0; idx < ${#MODEL_ARGS[@]}; idx++)); do
        if [ "${MODEL_ARGS[$idx]}" = "--rotary-base" ] && [ $((idx + 1)) -lt ${#MODEL_ARGS[@]} ]; then
            echo "${MODEL_ARGS[$((idx + 1))]}"
            return 0
        fi
    done
    echo "1000000"
}

infer_rotary_base() {
    local fallback="$1"
    "${PYTHON_BIN}" - "${HF_CKPT}" "${fallback}" <<'PY'
import json
import sys
from pathlib import Path

hf_ckpt = Path(sys.argv[1])
fallback = sys.argv[2]
config_path = hf_ckpt / "config.json"


def normalize(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    if as_float.is_integer():
        return str(int(as_float))
    return str(as_float)


value = None
if config_path.is_file():
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    for key in ("rope_theta", "rotary_base", "rotary_emb_base"):
        value = normalize(config.get(key))
        if value is not None:
            break

print(value or normalize(fallback) or "1000000")
PY
}

SFT_MODEL_ARGS_ROTARY_BASE="$(model_args_rotary_base)"
SFT_ROTARY_BASE="${SFT_ROTARY_BASE:-$(infer_rotary_base "${SFT_MODEL_ARGS_ROTARY_BASE}")}"

sanitize_sft_data_if_needed() {
    if [ "${SFT_SANITIZE_TRAINABLE_ROWS}" != "1" ]; then
        return 0
    fi

    local original_data="$1"
    local data_basename
    data_basename="$(basename -- "${original_data}")"
    local sanitized_dir="${SFT_EXPERIMENT_ROOT}/data"
    local sanitized_path="${sanitized_dir}/${data_basename%.*}.${SFT_MASK_MODE}.trainable.parquet"
    local summary_path="${sanitized_path%.parquet}.summary.json"

    if [ "${SFT_REUSE_SANITIZED_DATA}" = "1" ] && [ -f "${sanitized_path}" ] && [ "${sanitized_path}" -nt "${original_data}" ]; then
        echo "[SFT] reusing sanitized SFT parquet: ${sanitized_path}"
        SFT_DATA="${sanitized_path}"
        export SFT_DATA
        return 0
    fi

    mkdir -p "${sanitized_dir}"
    echo "[SFT] normalizing SFT data and checking trainable assistant rows: ${original_data}"
    echo "[SFT] SFT_MASK_ERROR_TURNS=${SFT_MASK_ERROR_TURNS} mode=${SFT_MASK_MODE}"
    "${PYTHON_BIN}" - "${original_data}" "${sanitized_path}" "${summary_path}" "${HF_CKPT}" "${SFT_LOSS_MASK_TYPE}" "${SFT_MAX_SAMPLE_TOKENS}" "${SFT_MASK_ERROR_TURNS}" <<'PY'
import copy
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from slime.utils.mask_utils import MultiTurnLossMaskGenerator
from slime.utils.processing_utils import load_tokenizer

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
hf_ckpt = sys.argv[4]
loss_mask_type = sys.argv[5]
max_sample_tokens = max(0, int(sys.argv[6]))
mask_error_turns = sys.argv[7].strip() == "1"
mask_mode = "error_masked" if mask_error_turns else "error_unmasked"

tokenizer = load_tokenizer(hf_ckpt, trust_remote_code=True)
mask_generator = MultiTurnLossMaskGenerator(tokenizer, tokenizer_type=loss_mask_type)


def step_loss_mask_enabled(value):
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "none", "null"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        return True
    return bool(value)


def normalize_assistant_step_loss_masks(row):
    """Materialize slime's default assistant mask semantics for old parquet rows."""
    row = copy.deepcopy(row)
    messages = row.get("messages")
    stats = {
        "assistant_messages": 0,
        "assistant_masks_repaired_to_one": 0,
        "assistant_masks_normalized_to_zero": 0,
        "assistant_masks_explicit_zero": 0,
        "assistant_masks_explicit_one": 0,
        "assistant_masks_forced_unmasked": 0,
    }
    if not isinstance(messages, list):
        return row, stats

    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        stats["assistant_messages"] += 1
        original = message.get("step_loss_mask") if "step_loss_mask" in message else None
        if step_loss_mask_enabled(original):
            if original != 1:
                stats["assistant_masks_repaired_to_one"] += 1
            else:
                stats["assistant_masks_explicit_one"] += 1
            message["step_loss_mask"] = 1
        else:
            if original == 0:
                stats["assistant_masks_explicit_zero"] += 1
            else:
                stats["assistant_masks_normalized_to_zero"] += 1
            if mask_error_turns:
                message["step_loss_mask"] = 0
            else:
                stats["assistant_masks_forced_unmasked"] += 1
                message["step_loss_mask"] = 1

    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    metadata = dict(metadata)
    metadata["sft_mask_error_turns"] = mask_error_turns
    metadata["sft_mask_mode"] = mask_mode
    metadata["sft_step_loss_mask_normalization"] = stats
    row["metadata"] = metadata
    return row, stats


def iter_rows(path: Path):
    if path.suffix.lower() == ".parquet":
        yield from pq.read_table(path).to_pylist()
        return
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


kept_rows = []
stats = {
    "sft_mask_error_turns": mask_error_turns,
    "sft_mask_mode": mask_mode,
    "input_rows": 0,
    "kept_rows": 0,
    "dropped_missing_messages": 0,
    "dropped_zero_response_length": 0,
    "dropped_over_max_sample_tokens": 0,
    "max_sample_tokens": max_sample_tokens,
    "max_observed_total_tokens": 0,
    "max_kept_total_tokens": 0,
    "assistant_messages": 0,
    "assistant_masks_repaired_to_one": 0,
    "assistant_masks_normalized_to_zero": 0,
    "assistant_masks_explicit_zero": 0,
    "assistant_masks_explicit_one": 0,
    "assistant_masks_forced_unmasked": 0,
}

for row in iter_rows(input_path):
    stats["input_rows"] += 1
    row, norm_stats = normalize_assistant_step_loss_masks(row)
    for key, value in norm_stats.items():
        stats[key] += int(value)

    messages = row.get("messages")
    if not isinstance(messages, list):
        stats["dropped_missing_messages"] += 1
        continue
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    tools = metadata.get("tools")
    try:
        token_ids, full_loss_mask = mask_generator.get_loss_mask(messages, tools=tools)
        response_length = mask_generator.get_response_lengths([full_loss_mask])[0]
    except Exception:
        stats["dropped_zero_response_length"] += 1
        continue
    total_tokens = len(token_ids)
    stats["max_observed_total_tokens"] = max(stats["max_observed_total_tokens"], total_tokens)
    if max_sample_tokens > 0 and total_tokens > max_sample_tokens:
        stats["dropped_over_max_sample_tokens"] += 1
        continue
    if response_length <= 0:
        stats["dropped_zero_response_length"] += 1
        continue
    kept_rows.append(row)
    stats["kept_rows"] += 1
    stats["max_kept_total_tokens"] = max(stats["max_kept_total_tokens"], total_tokens)

summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
if not kept_rows:
    if stats["dropped_over_max_sample_tokens"] == stats["input_rows"]:
        reason = (
            f"all rows exceed SFT_MAX_SAMPLE_TOKENS={max_sample_tokens}; "
            f"max_observed_total_tokens={stats['max_observed_total_tokens']}"
        )
    elif stats["dropped_zero_response_length"] == stats["input_rows"]:
        reason = "all rows had zero trainable response length"
    else:
        reason = "all rows were filtered during SFT data normalization"
    print(json.dumps({"normalized_trainable_parquet": str(output_path), **stats}, ensure_ascii=False, indent=2))
    raise SystemExit(f"[SFT][ERROR] sanitized dataset is empty: {reason}. Summary: {summary_path}")

output_path.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.Table.from_pylist(kept_rows), output_path)
print(json.dumps({"normalized_trainable_parquet": str(output_path), **stats}, ensure_ascii=False, indent=2))
PY
    SFT_DATA="${sanitized_path}"
    export SFT_DATA
}

precheck_python_imports() {
    "${PYTHON_BIN}" - <<'PY'
import importlib
import sys

required = [
    "torch",
    "pyarrow",
    "megatron.training.arguments",
    "mbridge",
    "slime",
    "slime_plugins.mbridge",
]
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name}: {type(exc).__name__}: {exc}")

if missing:
    print("[SFT][PRECHECK][ERROR] Python import precheck failed:", file=sys.stderr)
    for item in missing:
        print(f"[SFT][PRECHECK][ERROR]   {item}", file=sys.stderr)
    sys.exit(1)

print("[SFT][PRECHECK] Python imports OK")
PY
}

precheck_python_imports

if [ "${CLEAN_RAY_ON_START}" = "1" ]; then
    ray stop --force 2>/dev/null || true
    pkill -9 ray 2>/dev/null || true
    sleep 2
fi

if [ "${SFT_PRECHECK_ONLY}" = "1" ]; then
    echo "[SFT][PRECHECK] SFT_PRECHECK_ONLY=1, stopping before REF_LOAD conversion/training."
    echo "[SFT][PRECHECK] HF_CKPT=${HF_CKPT}"
    echo "[SFT][PRECHECK] REF_LOAD=${REF_LOAD}"
    echo "[SFT][PRECHECK] SFT_DATA=${SFT_DATA}"
    echo "[SFT][PRECHECK] MODEL_CONFIG_PATH=${MODEL_CONFIG_PATH}"
    echo "[SFT][PRECHECK] OK"
    exit 0
fi

sanitize_sft_data_if_needed "${SFT_DATA}"

convert_ref_load_if_needed() {
    if [ -d "${REF_LOAD}" ] && find "${REF_LOAD}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null | grep -q .; then
        return 0
    fi
    if [ "${SFT_AUTO_CONVERT_REF_LOAD}" != "1" ]; then
        return 0
    fi
    if [ ! -f "${CONVERT_HF_TO_TORCH_DIST_SCRIPT}" ]; then
        echo "[SFT][ERROR] HF->torch-dist conversion script not found: ${CONVERT_HF_TO_TORCH_DIST_SCRIPT}" >&2
        exit 1
    fi

    mkdir -p "$(dirname -- "${REF_LOAD}")"
    echo "[SFT] REF_LOAD missing or empty; converting HF checkpoint to torch-dist"
    echo "[SFT]   HF_CKPT=${HF_CKPT}"
    echo "[SFT]   REF_LOAD=${REF_LOAD}"
    echo "[SFT]   convert_gpus=${SFT_REF_CONVERT_GPUS}"
    MASTER_PORT="${SFT_REF_CONVERT_MASTER_PORT}" \
    "${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node="${SFT_REF_CONVERT_GPUS}" "${CONVERT_HF_TO_TORCH_DIST_SCRIPT}" \
        "${MODEL_ARGS[@]}" \
        --hf-checkpoint "${HF_CKPT}" \
        --save "${REF_LOAD}" \
        --rotary-base "${SFT_ROTARY_BASE}"
}

convert_ref_load_if_needed
if [ ! -d "${REF_LOAD}" ] || ! find "${REF_LOAD}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null | grep -q .; then
    echo "[SFT][ERROR] REF_LOAD does not exist or is empty: ${REF_LOAD}" >&2
    echo "[SFT][HINT] REF_LOAD must point to a Megatron/torch-dist checkpoint directory, usually HF_CKPT_torch_dist." >&2
    echo "[SFT][HINT] If you only have the HF model, convert it first with slime/tools/convert_hf_to_torch_dist.py or pass the correct REF_LOAD." >&2
    exit 1
fi
if [ "${SFT_CONVERT_REF_ONLY}" = "1" ]; then
    echo "[SFT][PRECHECK] SFT_CONVERT_REF_ONLY=1, REF_LOAD is ready; stopping before training."
    echo "[SFT][PRECHECK] HF_CKPT=${HF_CKPT}"
    echo "[SFT][PRECHECK] REF_LOAD=${REF_LOAD}"
    echo "[SFT][PRECHECK] OK"
    exit 0
fi
mkdir -p "${TENSORBOARD_DIR}" "${SAVE_CKPT}" "$(dirname -- "${MANIFEST_PATH}")"

count_sft_rows() {
    "${PYTHON_BIN}" - "${SFT_DATA}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
if path.suffix.lower() == ".parquet":
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("unknown")
    else:
        print(pq.ParquetFile(path).metadata.num_rows)
else:
    count = 0
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                count += 1
    print(count)
PY
}

SFT_DATA_ROWS="$(count_sft_rows)"

write_manifest() {
    local stage="$1"
    local extra_json="${2:-{}}"
    "${PYTHON_BIN}" - "${MANIFEST_PATH}" "${stage}" "${extra_json}" <<'PY'
import json
import os
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
stage = sys.argv[2]
try:
    extra = json.loads(sys.argv[3])
except Exception:
    extra = {"raw_extra": sys.argv[3]}

payload = {
    "stage": stage,
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "run_tag": os.environ.get("RUN_TAG", ""),
    "experiment_root": os.environ.get("SFT_EXPERIMENT_ROOT", ""),
    "train_log": os.environ.get("TRAIN_LOG", ""),
    "model_label": os.environ.get("MODEL_LABEL", ""),
    "model_config_path": os.environ.get("MODEL_CONFIG_PATH", ""),
    "hf_checkpoint": os.environ.get("HF_CKPT", ""),
    "ref_load": os.environ.get("REF_LOAD", ""),
    "resume_load": os.environ.get("RESUME_LOAD", ""),
    "save_ckpt": os.environ.get("SAVE_CKPT", ""),
    "save_hf_root": os.environ.get("SAVE_HF_ROOT", ""),
    "origin_hf_dir": os.environ.get("ORIGIN_HF_DIR", ""),
    "sft_data": os.environ.get("SFT_DATA", ""),
    "sft_data_rows": os.environ.get("SFT_DATA_ROWS", ""),
    "sft_enable_val": os.environ.get("SFT_ENABLE_VAL", ""),
    "sft_val_data": os.environ.get("SFT_VAL_DATA", ""),
    "num_gpus": os.environ.get("NUM_GPUS", ""),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "tensorboard_dir": os.environ.get("TENSORBOARD_DIR", ""),
    "hyperparameters": {
        "num_epoch": os.environ.get("SFT_NUM_EPOCH", ""),
        "rollout_batch_size": os.environ.get("SFT_ROLLOUT_BATCH_SIZE", ""),
        "global_batch_size": os.environ.get("SFT_GLOBAL_BATCH_SIZE", ""),
        "max_tokens_per_gpu": os.environ.get("SFT_MAX_TOKENS_PER_GPU", ""),
        "max_sample_tokens": os.environ.get("SFT_MAX_SAMPLE_TOKENS", ""),
        "log_probs_chunk_size": os.environ.get("SFT_LOG_PROBS_CHUNK_SIZE", ""),
        "recompute_loss_function": os.environ.get("SFT_RECOMPUTE_LOSS_FUNCTION", ""),
        "recompute_num_layers": os.environ.get("SFT_RECOMPUTE_NUM_LAYERS", ""),
        "empty_unused_memory_level": os.environ.get("SFT_EMPTY_UNUSED_MEMORY_LEVEL", ""),
        "loss_mask_type": os.environ.get("SFT_LOSS_MASK_TYPE", ""),
        "mask_error_turns": os.environ.get("SFT_MASK_ERROR_TURNS", ""),
        "mask_mode": os.environ.get("SFT_MASK_MODE", ""),
        "rotary_base": os.environ.get("SFT_ROTARY_BASE", ""),
        "tensor_model_parallel_size": os.environ.get("SFT_TENSOR_MODEL_PARALLEL_SIZE", ""),
        "pipeline_model_parallel_size": os.environ.get("SFT_PIPELINE_MODEL_PARALLEL_SIZE", ""),
        "lr": os.environ.get("SFT_LR", ""),
        "min_lr": os.environ.get("SFT_MIN_LR", ""),
        "save_interval": os.environ.get("SFT_SAVE_INTERVAL", ""),
    },
    "extra": extra,
}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY
}

export RUN_TAG SFT_EXPERIMENT_ROOT TRAIN_LOG MANIFEST_PATH MODEL_LABEL MODEL_CONFIG_PATH
export HF_CKPT REF_LOAD RESUME_LOAD SAVE_CKPT SAVE_HF_ROOT ORIGIN_HF_DIR
export SFT_DATA SFT_DATA_ROWS SFT_ENABLE_VAL SFT_VAL_DATA NUM_GPUS
export SFT_NUM_EPOCH SFT_ROLLOUT_BATCH_SIZE SFT_GLOBAL_BATCH_SIZE SFT_MAX_TOKENS_PER_GPU SFT_MAX_SAMPLE_TOKENS
export SFT_LOG_PROBS_CHUNK_SIZE SFT_RECOMPUTE_LOSS_FUNCTION SFT_RECOMPUTE_NUM_LAYERS
export SFT_EMPTY_UNUSED_MEMORY_LEVEL SFT_ROTARY_BASE
export SFT_LOSS_MASK_TYPE SFT_MASK_ERROR_TURNS SFT_MASK_MODE SFT_TENSOR_MODEL_PARALLEL_SIZE SFT_PIPELINE_MODEL_PARALLEL_SIZE
export SFT_LR SFT_MIN_LR SFT_SAVE_INTERVAL

NVLINK_COUNT="$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || true)"
if [ "${NVLINK_COUNT:-0}" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi

CKPT_ARGS=(
    --hf-checkpoint "${HF_CKPT}"
    --ref-load "${REF_LOAD}"
    --load "${RESUME_LOAD}"
    --save "${SAVE_CKPT}"
    --save-interval "${SFT_SAVE_INTERVAL}"
    --rotary-base "${SFT_ROTARY_BASE}"
)

SFT_ARGS=(
    --rollout-function-path slime.rollout.sft_rollout.generate_rollout
    --prompt-data "${SFT_DATA}"
    --input-key messages
    --rollout-shuffle
    --num-epoch "${SFT_NUM_EPOCH}"
    --rollout-batch-size "${SFT_ROLLOUT_BATCH_SIZE}"
    --global-batch-size "${SFT_GLOBAL_BATCH_SIZE}"
    --loss-type sft_loss
    --loss-mask-type "${SFT_LOSS_MASK_TYPE}"
    --calculate-per-token-loss
    --disable-compute-advantages-and-returns
    --disable-rewards-normalization
    --debug-train-only
)

PERF_ARGS=(
    --tensor-model-parallel-size "${SFT_TENSOR_MODEL_PARALLEL_SIZE}"
    --sequence-parallel
    --pipeline-model-parallel-size "${SFT_PIPELINE_MODEL_PARALLEL_SIZE}"
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers "${SFT_RECOMPUTE_NUM_LAYERS}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${SFT_MAX_TOKENS_PER_GPU}"
    --log-probs-chunk-size "${SFT_LOG_PROBS_CHUNK_SIZE}"
    --empty-unused-memory-level "${SFT_EMPTY_UNUSED_MEMORY_LEVEL}"
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${SFT_LR}"
    --lr-decay-style cosine
    --min-lr "${SFT_MIN_LR}"
    --lr-warmup-fraction 0.1
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
)

WANDB_ARGS=()
if [ "${USE_WANDB}" = "1" ]; then
    WANDB_ARGS=(
        --use-wandb
        --wandb-project "${SFT_WANDB_PROJECT}"
        --wandb-group "${SFT_WANDB_GROUP}"
        --wandb-key "${WANDB_KEY:-}"
    )
fi

TRACKING_ARGS=()
if [ "${USE_TENSORBOARD}" = "1" ]; then
    TRACKING_ARGS=(
        --use-tensorboard
        --tb-project-name "${SFT_TENSORBOARD_DIR}"
        --tb-experiment-name "train"
    )
fi

SFT_VALIDATION_ARGS=()
if [ "${SFT_ENABLE_VAL}" = "1" ]; then
    SFT_VALIDATION_ARGS=(
        --sft-val-data "${SFT_VAL_DATA}"
        --sft-val-interval "${SFT_EVAL_INTERVAL}"
        --sft-val-input-key messages
        --sft-val-max-samples "${SFT_VAL_MAX_SAMPLES}"
    )
fi

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)
if [ "${SFT_RECOMPUTE_LOSS_FUNCTION}" = "1" ]; then
    MISC_ARGS+=(--recompute-loss-function)
fi
if [ -n "${SFT_EXTRA_MEGATRON_ARGS:-}" ]; then
    read -r -a SFT_EXTRA_MEGATRON_ARGS_ARRAY <<< "${SFT_EXTRA_MEGATRON_ARGS}"
    MISC_ARGS+=("${SFT_EXTRA_MEGATRON_ARGS_ARRAY[@]}")
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF}}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export no_proxy="127.0.0.1,${MASTER_ADDR}"

write_manifest "configured"

echo "============================================================"
echo "[SFT] formal slime SFT experiment"
echo "[SFT] run tag: ${RUN_TAG}"
echo "[SFT] experiment root: ${SFT_EXPERIMENT_ROOT}"
echo "[SFT] train log: ${TRAIN_LOG}"
echo "[SFT] manifest: ${MANIFEST_PATH}"
echo "[SFT] model label/config: ${MODEL_LABEL} / ${MODEL_CONFIG_PATH}"
echo "[SFT] hf checkpoint: ${HF_CKPT}"
echo "[SFT] ref load: ${REF_LOAD}"
echo "[SFT] resume/load: ${RESUME_LOAD}"
echo "[SFT] save ckpt: ${SAVE_CKPT}"
echo "[SFT] save hf root: ${SAVE_HF_ROOT} export=${SFT_EXPORT_HF} export_all=${SFT_EXPORT_ALL_HF}"
echo "[SFT] sft data: ${SFT_DATA}"
echo "[SFT] sft rows: ${SFT_DATA_ROWS}"
echo "[SFT] validation enabled: ${SFT_ENABLE_VAL} val_data=${SFT_VAL_DATA}"
echo "[SFT] num gpus: ${NUM_GPUS}"
echo "[SFT] visible devices: ${CUDA_VISIBLE_DEVICES}"
echo "[SFT] rollout/global batch: ${SFT_ROLLOUT_BATCH_SIZE}/${SFT_GLOBAL_BATCH_SIZE}"
echo "[SFT] loss mask type: ${SFT_LOSS_MASK_TYPE}"
echo "[SFT] mask error turns: ${SFT_MASK_ERROR_TURNS} mode=${SFT_MASK_MODE}"
echo "[SFT] rotary base: ${SFT_ROTARY_BASE} (model_args=${SFT_MODEL_ARGS_ROTARY_BASE})"
echo "[SFT] epochs: ${SFT_NUM_EPOCH}"
echo "[SFT] save interval: ${SFT_SAVE_INTERVAL}"
echo "[SFT] lr/min lr: ${SFT_LR}/${SFT_MIN_LR}"
echo "[SFT] max tokens/gpu: ${SFT_MAX_TOKENS_PER_GPU}"
echo "[SFT] max sample tokens: ${SFT_MAX_SAMPLE_TOKENS} (0 means no row-level cap)"
echo "[SFT] log probs chunk size: ${SFT_LOG_PROBS_CHUNK_SIZE}"
echo "[SFT] recompute loss function: ${SFT_RECOMPUTE_LOSS_FUNCTION}"
echo "[SFT] recompute num layers: ${SFT_RECOMPUTE_NUM_LAYERS}"
echo "[SFT] empty unused memory level: ${SFT_EMPTY_UNUSED_MEMORY_LEVEL}"
echo "[SFT] extra megatron args: ${SFT_EXTRA_MEGATRON_ARGS:-}"
echo "[SFT] tensorboard dir: ${SFT_TENSORBOARD_DIR}"
echo "============================================================"

ray start \
    --head \
    --node-ip-address "${MASTER_ADDR}" \
    --num-gpus "${NUM_GPUS}" \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_LM_PATH}:${SCRIPT_DIR}:${SLIME_DIR}:${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"TENSORBOARD_DIR\": \"${TENSORBOARD_DIR}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"${PYTORCH_CUDA_ALLOC_CONF}\",
    \"PYTORCH_ALLOC_CONF\": \"${PYTORCH_ALLOC_CONF}\"
  }
}"

write_manifest "training"

cd "${SLIME_DIR}"
ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- "${PYTHON_BIN}" "${SLIME_DIR}/train_async.py" \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node "${NUM_GPUS}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    "${TRACKING_ARGS[@]}" \
    "${SFT_VALIDATION_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} \
    "${MISC_ARGS[@]}"

if [ "${USE_TENSORBOARD}" = "1" ]; then
    # Loss curves are left to TensorBoard; no plotting script ships with this release.
    echo "[SFT] training curves: ${TENSORBOARD_DIR}"
fi

list_megatron_iters() {
    "${PYTHON_BIN}" - "${SAVE_CKPT}" "${SFT_EXPORT_ALL_HF}" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
export_all = sys.argv[2] == "1"
pattern = re.compile(r"iter_(\d+)$")
items = []
if root.is_dir():
    for path in root.iterdir():
        match = pattern.fullmatch(path.name)
        if path.is_dir() and match and (path / "common.pt").is_file():
            items.append((int(match.group(1)), path))
items.sort(key=lambda item: item[0])
if not export_all and items:
    items = [items[-1]]
for _, path in items:
    print(path)
PY
}

EXPORTED_HF_DIRS=()
if [ "${SFT_EXPORT_HF}" = "1" ]; then
    if [ ! -d "${ORIGIN_HF_DIR}" ]; then
        echo "[SFT][ERROR] ORIGIN_HF_DIR not found for HF export: ${ORIGIN_HF_DIR}" >&2
        exit 1
    fi
    mapfile -t ITER_DIRS < <(list_megatron_iters)
    if [ "${#ITER_DIRS[@]}" -eq 0 ]; then
        echo "[SFT][ERROR] no Megatron iter_* checkpoints found under ${SAVE_CKPT}; cannot export HF." >&2
        exit 1
    fi
    mkdir -p "${SAVE_HF_ROOT}"
    for iter_dir in "${ITER_DIRS[@]}"; do
        iter_name="$(basename -- "${iter_dir}")"
        hf_dir="${SAVE_HF_ROOT}/${iter_name}"
        force_args=()
        if [ "${SFT_FORCE_HF_EXPORT}" = "1" ]; then
            force_args=(--force)
        fi
        echo "[SFT] exporting HF checkpoint: ${iter_dir} -> ${hf_dir}"
        "${PYTHON_BIN}" "${CONVERT_TO_HF_SCRIPT}" \
            --input-dir "${iter_dir}" \
            --output-dir "${hf_dir}" \
            --origin-hf-dir "${ORIGIN_HF_DIR}" \
            "${force_args[@]}"
        EXPORTED_HF_DIRS+=("${hf_dir}")
    done
    latest_hf_index=$((${#EXPORTED_HF_DIRS[@]} - 1))
    latest_hf="${EXPORTED_HF_DIRS[${latest_hf_index}]}"
    ln -sfn "${latest_hf}" "${SAVE_HF_ROOT}/latest"
    echo "[SFT] latest HF checkpoint: ${latest_hf}"
fi

export EXPORTED_HF_DIRS_JSON="$("${PYTHON_BIN}" - "${EXPORTED_HF_DIRS[@]}" <<'PY'
import json
import sys
print(json.dumps(sys.argv[1:], ensure_ascii=False))
PY
)"
write_manifest "completed" "{\"exported_hf_dirs\": ${EXPORTED_HF_DIRS_JSON}}"

echo "============================================================"
echo "[SFT] completed"
echo "[SFT] Megatron ckpt root: ${SAVE_CKPT}"
echo "[SFT] HF ckpt root: ${SAVE_HF_ROOT}"
echo "[SFT] manifest: ${MANIFEST_PATH}"
echo "[SFT] train log: ${TRAIN_LOG}"
echo "============================================================"
