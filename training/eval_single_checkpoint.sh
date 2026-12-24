#!/bin/bash
# 单次评测脚本：双线程并行评测，一个从前往后跑，一个从后往前跑
# 实时记录当前正确率到 eval_progress.log
# 用法: bash training/eval_single_checkpoint.sh
# 或指定 checkpoint: CHECKPOINT_DIR=/path/to/iter_xxx bash training/eval_single_checkpoint.sh
# nohup bash ${REPO_ROOT:-$PWD}/training/eval_single_checkpoint.sh > ${REPO_ROOT:-$PWD}/manager.log 2>&1 &

set -euo pipefail

export INFER_CONDA_ENV_DIR="${INFER_CONDA_ENV_DIR:-/opt/conda/envs/openclaw-rl}"
export AGENT_CONDA_ENV_DIR="${AGENT_CONDA_ENV_DIR:-/opt/conda/envs/earth}"
export CONDA_ENV_DIR="${INFER_CONDA_ENV_DIR}"
export CUDA_HOME="${CUDA_HOME:-${INFER_CONDA_ENV_DIR}}"
export PATH="${INFER_CONDA_ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${INFER_CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/../slime" &>/dev/null && pwd)"
MEGATRON_ROOT="$(cd -- "${SCRIPT_DIR}/../Megatron-LM" &>/dev/null && pwd)"
SKILLS_AGENT_DIR="${REPO_ROOT}/skills_agent"
export PYTHONPATH="${MEGATRON_ROOT}:${SCRIPT_DIR}:${SLIME_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}"

INFER_PYTHON="${INFER_PYTHON:-${INFER_CONDA_ENV_DIR}/bin/python}"
AGENT_PYTHON="${AGENT_PYTHON:-${AGENT_CONDA_ENV_DIR}/bin/python}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT:-$PWD}/ckpt/qwen3-8b-grpo-rl-only-4gpu-pure-grpo-judge_hf/iter_0000161}"
DATASET="${DATASET:-${REPO_ROOT}/benchmark/question.json}"
TRAIN_DATASET="${TRAIN_DATASET:-${REPO_ROOT}/benchmark/train.json}"
NUM_QUESTIONS="${NUM_QUESTIONS:-188}"
QUESTION_IDS="${QUESTION_IDS:-}"
REQUESTED_QUESTION_IDS_FILE="${QUESTION_IDS_FILE:-}"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-4150}"
PROXY_HOST="${PROXY_HOST:-0.0.0.0}"
PROXY_PORT="${PROXY_PORT:-30100}"

EVAL_GPU="${EVAL_GPU:-0}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
EVAL_MAX_OUTPUT_TOKENS="${EVAL_MAX_OUTPUT_TOKENS:-4096}"
EVAL_MAX_TURNS="${EVAL_MAX_TURNS:-25}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-0.1}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.8}"
SGLANG_DTYPE="${SGLANG_DTYPE:-bfloat16}"
TP="${TP:-1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-8b}"
if [ -z "${REASONING_PARSER+x}" ]; then
    REASONING_PARSER="qwen3"
fi
if [ -z "${TOOL_CALL_PARSER+x}" ]; then
    TOOL_CALL_PARSER="qwen"
fi

RUN_NAME="eval_single_$(basename "${CHECKPOINT_DIR}")_$(date +%Y%m%d_%H%M%S)"
EVAL_ROOT="${EVAL_ROOT:-${SCRIPT_DIR}/single_eval_runs/${RUN_NAME}}"
WORKER_FRONT_DIR="${EVAL_ROOT}/worker_front"
WORKER_BACK_DIR="${EVAL_ROOT}/worker_back"
QUESTION_IDS_FILE="${EVAL_ROOT}/question_ids.txt"
QUESTION_IDS_FRONT="${EVAL_ROOT}/question_ids_front.txt"
QUESTION_IDS_BACK="${EVAL_ROOT}/question_ids_back.txt"
CONFIG_PATH="${EVAL_ROOT}/config.json"
SGLANG_LOG="${EVAL_ROOT}/sglang.log"
PROXY_LOG="${EVAL_ROOT}/proxy.log"
PROGRESS_LOG="${EVAL_ROOT}/eval_progress.log"

AGENT_SCRIPT="${AGENT_SCRIPT:-${SKILLS_AGENT_DIR}/run_agent.py}"

mkdir -p "${EVAL_ROOT}" "${WORKER_FRONT_DIR}" "${WORKER_BACK_DIR}"

# --- 生成前 N 题的 question_ids 并拆分为前后两半 ---
"${INFER_PYTHON}" - "${DATASET}" "${NUM_QUESTIONS}" "${QUESTION_IDS_FILE}" "${QUESTION_IDS}" "${REQUESTED_QUESTION_IDS_FILE}" "${QUESTION_IDS_FRONT}" "${QUESTION_IDS_BACK}" <<'PY'
import json
import sys
from pathlib import Path

dataset_path = Path(sys.argv[1])
num_questions = int(sys.argv[2])
out_path = Path(sys.argv[3])
question_ids_raw = sys.argv[4].strip()
question_ids_file = sys.argv[5].strip()
front_path = Path(sys.argv[6])
back_path = Path(sys.argv[7])

data = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
if isinstance(data, dict):
    ids = sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
elif isinstance(data, list):
    ids = [str(item.get("question_id", i+1)) for i, item in enumerate(data)]
else:
    raise SystemExit(f"Unsupported dataset format: {type(data)}")

def expand(items):
    out = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if "-" in text and not text.startswith("-"):
            start, end = text.split("-", 1)
            out.extend(str(i) for i in range(int(start), int(end) + 1))
        else:
            out.append(text)
    return out

if question_ids_file:
    raw_items = [
        line.strip()
        for line in Path(question_ids_file).read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    target_ids = expand(raw_items)
elif question_ids_raw:
    target_ids = expand(question_ids_raw.replace(",", " ").split())
else:
    target_ids = []

if target_ids:
    available = set(ids)
    missing = [qid for qid in target_ids if qid not in available]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "..." if len(missing) > 10 else ""
        raise SystemExit(f"Requested question ids are not in dataset: {preview}{suffix}")
    ids = target_ids
elif num_questions > 0:
    ids = ids[:num_questions]
out_path.write_text("\n".join(ids) + "\n", encoding="utf-8")

# Split: front half gets the first ceil(n/2), back half gets the rest (reversed for symmetry)
mid = (len(ids) + 1) // 2
front_ids = ids[:mid]
back_ids = ids[mid:][::-1]  # reversed so back worker starts from the end

front_path.write_text("\n".join(front_ids) + "\n", encoding="utf-8")
back_path.write_text("\n".join(back_ids) + "\n", encoding="utf-8")
print(f"[PREP] total={len(ids)}, front={len(front_ids)}, back={len(back_ids)}")
PY

# --- 生成 agent config ---
TOTAL_EXPECTED="$(awk 'END {print NR}' "${QUESTION_IDS_FILE}")"

"${INFER_PYTHON}" - "${CONFIG_PATH}" "${PROXY_PORT}" "${SERVED_MODEL_NAME}" "${EVAL_TEMPERATURE}" <<'PY'
import json
import sys
from pathlib import Path

temperature = float(sys.argv[4])
config = {
    "models": [
        {
            "config_name": "eval_single",
            "model_type": "openai_chat",
            "model_name": sys.argv[3],
            "api_key": "ollama",
            "client_args": {
                "base_url": f"http://127.0.0.1:{sys.argv[2]}/v1"
            },
            "generate_args": {
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": temperature
            }
        }
    ]
}
Path(sys.argv[1]).write_text(json.dumps(config, ensure_ascii=False, indent=4), encoding="utf-8")
PY

echo "============================================================"
echo "[EVAL-SINGLE] Checkpoint: ${CHECKPOINT_DIR}"
echo "[EVAL-SINGLE] Dataset: ${DATASET}"
echo "[EVAL-SINGLE] Questions: ${TOTAL_EXPECTED} (NUM_QUESTIONS=${NUM_QUESTIONS}, QUESTION_IDS=${QUESTION_IDS:-<none>}, QUESTION_IDS_FILE=${REQUESTED_QUESTION_IDS_FILE:-<none>})"
echo "[EVAL-SINGLE] GPU: ${EVAL_GPU}"
echo "[EVAL-SINGLE] Temperature: ${EVAL_TEMPERATURE}"
echo "[EVAL-SINGLE] Context: ${CONTEXT_LENGTH}"
echo "[EVAL-SINGLE] Max output tokens: ${EVAL_MAX_OUTPUT_TOKENS}"
echo "[EVAL-SINGLE] Max turns: ${EVAL_MAX_TURNS}"
echo "[EVAL-SINGLE] Served model name: ${SERVED_MODEL_NAME}"
echo "[EVAL-SINGLE] Reasoning parser: ${REASONING_PARSER:-none}"
echo "[EVAL-SINGLE] Infer env: ${INFER_CONDA_ENV_DIR}"
echo "[EVAL-SINGLE] Agent env: ${AGENT_CONDA_ENV_DIR}"
echo "[EVAL-SINGLE] Output: ${EVAL_ROOT}"
echo "============================================================"

cleanup() {
    local exit_code=$?
    # Kill monitor if running
    if [ -n "${MONITOR_PID:-}" ] && kill -0 "${MONITOR_PID}" 2>/dev/null; then
        kill "${MONITOR_PID}" 2>/dev/null || true
        wait "${MONITOR_PID}" 2>/dev/null || true
    fi
    if [ -n "${PROXY_PID:-}" ] && kill -0 "${PROXY_PID}" 2>/dev/null; then
        kill "${PROXY_PID}" 2>/dev/null || true
        wait "${PROXY_PID}" 2>/dev/null || true
    fi
    if [ -n "${SGLANG_PID:-}" ] && kill -0 "${SGLANG_PID}" 2>/dev/null; then
        kill "${SGLANG_PID}" 2>/dev/null || true
        wait "${SGLANG_PID}" 2>/dev/null || true
    fi
    exit "${exit_code}"
}
trap cleanup EXIT INT TERM

# --- 启动 SGLang (openclaw-rl env) ---
echo "[EVAL-SINGLE] launching SGLang backend..."
SGLANG_ARGS=(
    -m sglang.launch_server
    --model-path "${CHECKPOINT_DIR}"
    --host 0.0.0.0
    --port "${BACKEND_PORT}"
    --tp "${TP}"
    --dtype "${SGLANG_DTYPE}"
    --mem-fraction-static "${MEM_FRACTION_STATIC}"
    --context-length "${CONTEXT_LENGTH}"
)
if [ -n "${REASONING_PARSER}" ]; then
    SGLANG_ARGS+=(--reasoning-parser "${REASONING_PARSER}")
fi
if [ -n "${TOOL_CALL_PARSER}" ]; then
    SGLANG_ARGS+=(--tool-call-parser "${TOOL_CALL_PARSER}")
fi
CUDA_VISIBLE_DEVICES="${EVAL_GPU}" \
"${INFER_PYTHON}" "${SGLANG_ARGS[@]}" \
    > "${SGLANG_LOG}" 2>&1 &
SGLANG_PID=$!

until curl -sf "http://${BACKEND_HOST}:${BACKEND_PORT}/health_generate" > /dev/null; do
    echo "[EVAL-SINGLE] waiting for SGLang..."
    sleep 5
done
echo "[EVAL-SINGLE] SGLang healthy"

# --- 启动 proxy (openclaw-rl env) ---
echo "[EVAL-SINGLE] launching proxy..."
HOST="${PROXY_HOST}" \
PORT="${PROXY_PORT}" \
"${INFER_PYTHON}" "${SCRIPT_DIR}/infer_only_proxy.py" \
    --hf-checkpoint "${CHECKPOINT_DIR}" \
    --backend-host "${BACKEND_HOST}" \
    --backend-port "${BACKEND_PORT}" \
    --chat-context-limit "${CONTEXT_LENGTH}" \
    > "${PROXY_LOG}" 2>&1 &
PROXY_PID=$!

sleep 3
until curl -sf "http://${PROXY_HOST}:${PROXY_PORT}/healthz" > /dev/null; do
    echo "[EVAL-SINGLE] waiting for proxy..."
    sleep 3
done
echo "[EVAL-SINGLE] proxy healthy"

# --- 公共环境变量 ---
AGENT_ENV=(
    CONDA_ENV_DIR="${AGENT_CONDA_ENV_DIR}"
    CUDA_HOME="${AGENT_CONDA_ENV_DIR}"
    PATH="${AGENT_CONDA_ENV_DIR}/bin:${PATH}"
    LD_LIBRARY_PATH="${AGENT_CONDA_ENV_DIR}/lib:${LD_LIBRARY_PATH}"
    CUDA_VISIBLE_DEVICES="${EVAL_GPU}"
    OPENCLAW_RECORD_ENABLED=0
    GRPO_AUDIT_ENABLED=0
    OPENCLAW_WAIT_FOR_SUBMISSION_RESUME=0
    SKILLS_AGENT_EVAL_TEMPERATURE="${EVAL_TEMPERATURE}"
    SKILLS_AGENT_EVAL_MAX_TOKENS="${EVAL_MAX_OUTPUT_TOKENS}"
    SKILLS_AGENT_EVAL_MAX_TURNS="${EVAL_MAX_TURNS}"
    SKILLS_AGENT_EVAL_QUESTION_VARIANT="${SKILLS_AGENT_EVAL_QUESTION_VARIANT:-ap}"
    SKILLS_AGENT_MAX_TURNS="${EVAL_MAX_TURNS}"
    SKILLS_AGENT_ENABLE_PLAN_HINT=0
    SKILLS_AGENT_PLAN_HINT_MAX_EPOCHS=0
    SKILLS_AGENT_REQUIRE_PRINT_IN_CODE=1
    SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS=1
    SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS=1
    SKILLS_AGENT_HARD_ABORT_ON_OBSERVATION_POLICY=0
    SKILLS_AGENT_EVAL_FILELIST_WARNING_ENABLED=0
    SKILLS_AGENT_OBSERVATION_MAX_CHARS=12000
    SKILLS_AGENT_FULL_FILELIST_MIN_ITEMS=50
)

# --- 实时正确率监控 (后台) ---
# 每 30 秒扫描两个 worker 的 questions/ 目录，统计已完成题目的正确率
monitor_progress() {
    local total_expected="$1"
    # Initialize progress log
    echo "timestamp,front_done,front_correct,back_done,back_correct,total_done,total_correct,accuracy" > "${PROGRESS_LOG}"

    while true; do
        sleep 30
        local front_done=0 front_correct=0 back_done=0 back_correct=0

        # Count completed results in worker_front
        for qf in "${WORKER_FRONT_DIR}/questions"/q*.json; do
            [ -f "$qf" ] || continue
            # Check if result record exists (last record with type=result)
            if grep -q '"type": "result"' "$qf" 2>/dev/null; then
                front_done=$((front_done + 1))
                # Check correctness from the result record
                if grep -q '"correct": true' "$qf" 2>/dev/null; then
                    front_correct=$((front_correct + 1))
                fi
            fi
        done

        # Count completed results in worker_back
        for qf in "${WORKER_BACK_DIR}/questions"/q*.json; do
            [ -f "$qf" ] || continue
            if grep -q '"type": "result"' "$qf" 2>/dev/null; then
                back_done=$((back_done + 1))
                if grep -q '"correct": true' "$qf" 2>/dev/null; then
                    back_correct=$((back_correct + 1))
                fi
            fi
        done

        local total_done=$((front_done + back_done))
        local total_correct=$((front_correct + back_correct))
        local accuracy="0.0000"
        if [ "$total_done" -gt 0 ]; then
            accuracy=$(awk "BEGIN{printf \"%.4f\", ${total_correct}/${total_done}}")
        fi

        local ts
        ts="$(date '+%Y-%m-%d %H:%M:%S')"
        echo "${ts},${front_done},${front_correct},${back_done},${back_correct},${total_done},${total_correct},${accuracy}" >> "${PROGRESS_LOG}"

        # Print to stdout for nohup log
        echo "[PROGRESS] ${ts} | front: ${front_done}/${front_correct} | back: ${back_done}/${back_correct} | total: ${total_done}/${total_correct} (${accuracy})"

        # Stop monitoring when all questions are done
        if [ "$total_done" -ge "$total_expected" ]; then
            echo "[PROGRESS] All ${total_expected} questions completed."
            break
        fi
    done
}

# Start monitor in background
monitor_progress "${TOTAL_EXPECTED}" &
MONITOR_PID=$!

# --- 启动两个 worker (earth env) ---
echo "[EVAL-SINGLE] launching worker_front (front half)..."
env "${AGENT_ENV[@]}" \
    "${AGENT_PYTHON}" "${AGENT_SCRIPT}" \
    --dataset "${DATASET}" \
    --is_eval \
    --batch_dir "${WORKER_FRONT_DIR}" \
    --config "${CONFIG_PATH}" \
    --question_ids_file "${QUESTION_IDS_FRONT}" \
    > "${EVAL_ROOT}/eval_front.log" 2>&1 &
FRONT_PID=$!

echo "[EVAL-SINGLE] launching worker_back (back half)..."
env "${AGENT_ENV[@]}" \
    "${AGENT_PYTHON}" "${AGENT_SCRIPT}" \
    --dataset "${DATASET}" \
    --is_eval \
    --batch_dir "${WORKER_BACK_DIR}" \
    --config "${CONFIG_PATH}" \
    --question_ids_file "${QUESTION_IDS_BACK}" \
    > "${EVAL_ROOT}/eval_back.log" 2>&1 &
BACK_PID=$!

echo "[EVAL-SINGLE] workers started: front_pid=${FRONT_PID}, back_pid=${BACK_PID}"

# Wait for both workers
FRONT_OK=0
BACK_OK=0
if wait "${FRONT_PID}"; then
    FRONT_OK=1
    echo "[EVAL-SINGLE] worker_front finished successfully"
else
    echo "[EVAL-SINGLE] worker_front FAILED (exit=$?)" >&2
fi
if wait "${BACK_PID}"; then
    BACK_OK=1
    echo "[EVAL-SINGLE] worker_back finished successfully"
else
    echo "[EVAL-SINGLE] worker_back FAILED (exit=$?)" >&2
fi

# Stop monitor
if [ -n "${MONITOR_PID:-}" ] && kill -0 "${MONITOR_PID}" 2>/dev/null; then
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
fi

echo "[EVAL-SINGLE] agent eval done (front_ok=${FRONT_OK}, back_ok=${BACK_OK})"

# --- 合并结果并汇总 ---
"${INFER_PYTHON}" - "${WORKER_FRONT_DIR}" "${WORKER_BACK_DIR}" "${TOTAL_EXPECTED}" "${TRAIN_DATASET}" "${EVAL_ROOT}" <<'PY'
import json
import sys
from pathlib import Path
from datetime import datetime

front_dir = Path(sys.argv[1])
back_dir = Path(sys.argv[2])
expected = int(sys.argv[3])
train_path = Path(sys.argv[4])
eval_root = Path(sys.argv[5])

# Load training question IDs
train_ids = set()
if train_path.is_file():
    train_data = json.loads(train_path.read_text(encoding="utf-8-sig"))
    if isinstance(train_data, dict):
        train_ids = set(train_data.keys())
    elif isinstance(train_data, list):
        train_ids = {str(q.get("question_id", "")) for q in train_data}

# Collect results from both workers
all_results = []
for worker_dir in [front_dir, back_dir]:
    summary_path = worker_dir / "results_summary.json"
    if summary_path.is_file():
        s = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        all_results.extend(s.get("results", []))

# Deduplicate by question_id (shouldn't happen but safety check)
seen = set()
results = []
for r in all_results:
    qid = str(r.get("question_id", ""))
    if qid not in seen:
        seen.add(qid)
        results.append(r)

total_all = len(results)
correct_all = sum(1 for r in results if r.get("correct"))
raw_all = sum(1 for r in results if r.get("raw_correct", r.get("correct", False)))
eff_all = sum(1 for r in results if r.get("effective_correct", r.get("correct", False)))

# Exclude training questions
filtered = [r for r in results if str(r.get("question_id", "")) not in train_ids]
total_filt = len(filtered)
correct_filt = sum(1 for r in filtered if r.get("correct"))
raw_filt = sum(1 for r in filtered if r.get("raw_correct", r.get("correct", False)))
eff_filt = sum(1 for r in filtered if r.get("effective_correct", r.get("correct", False)))

acc_all = correct_all / total_all if total_all else 0
acc_filt = correct_filt / total_filt if total_filt else 0

print("=" * 70)
print(f"{'':30} {'All':>12} {'Excl-Train':>12}")
print("-" * 70)
print(f"{'Questions':30} {total_all:>12} {total_filt:>12}")
print(f"{'Expected':30} {expected:>12} {'':>12}")
print(f"{'correct':30} {correct_all:>12} {correct_filt:>12}")
print(f"{'raw_correct':30} {raw_all:>12} {raw_filt:>12}")
print(f"{'effective_correct':30} {eff_all:>12} {eff_filt:>12}")
print(f"{'accuracy':30} {acc_all:>12.4f} {acc_filt:>12.4f}")
print(f"{'raw_accuracy':30} {raw_all/total_all if total_all else 0:>12.4f} {raw_filt/total_filt if total_filt else 0:>12.4f}")
print(f"{'effective_accuracy':30} {eff_all/total_all if total_all else 0:>12.4f} {eff_filt/total_filt if total_filt else 0:>12.4f}")
print("-" * 70)

total_prompt = sum(r.get("prompt_tokens", 0) for r in results)
total_completion = sum(r.get("completion_tokens", 0) for r in results)
total_elapsed = sum(r.get("elapsed_seconds", 0) for r in results)
error_count = sum(1 for r in results if r.get("answer", "").startswith("Error:"))

print(f"{'Error count':30} {error_count:>12}")
print(f"{'Total elapsed (s)':30} {total_elapsed:>12.1f}")
print(f"{'Prompt tokens':30} {total_prompt:>12}")
print(f"{'Completion tokens':30} {total_completion:>12}")
print("=" * 70)

# Save merged summary
merged_summary = {
    "run_end": datetime.now().isoformat(),
    "total_questions": total_all,
    "expected_questions": expected,
    "correct_count": correct_all,
    "accuracy": round(acc_all, 4),
    "raw_correct_count": raw_all,
    "raw_accuracy": round(raw_all / total_all, 4) if total_all else 0,
    "effective_correct_count": eff_all,
    "effective_accuracy": round(eff_all / total_all, 4) if total_all else 0,
    "excl_train_total": total_filt,
    "excl_train_correct": correct_filt,
    "excl_train_accuracy": round(acc_filt, 4),
    "excl_train_raw_accuracy": round(raw_filt / total_filt, 4) if total_filt else 0,
    "excl_train_effective_accuracy": round(eff_filt / total_filt, 4) if total_filt else 0,
    "train_ids_excluded": sorted(train_ids),
    "error_count": error_count,
    "total_elapsed_seconds": round(total_elapsed, 2),
    "total_prompt_tokens": total_prompt,
    "total_completion_tokens": total_completion,
    "results": results,
}
merged_path = eval_root / "merged_results_summary.json"
merged_path.write_text(json.dumps(merged_summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[SAVED] {merged_path}")

# Also save the accuracy-only summary
accuracy_summary = {
    "expected_questions": expected,
    "all_total": total_all, "all_correct": correct_all, "all_accuracy": round(acc_all, 4),
    "all_raw_accuracy": round(raw_all / total_all, 4) if total_all else 0,
    "all_effective_accuracy": round(eff_all / total_all, 4) if total_all else 0,
    "excl_train_total": total_filt, "excl_train_correct": correct_filt,
    "excl_train_accuracy": round(acc_filt, 4),
    "excl_train_raw_accuracy": round(raw_filt / total_filt, 4) if total_filt else 0,
    "excl_train_effective_accuracy": round(eff_filt / total_filt, 4) if total_filt else 0,
    "train_ids_excluded": sorted(train_ids),
}
(eval_root / "eval_accuracy_summary.json").write_text(
    json.dumps(accuracy_summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"[SAVED] {eval_root / 'eval_accuracy_summary.json'}")
PY

echo "[EVAL-SINGLE] logs: ${EVAL_ROOT}"
echo "[EVAL-SINGLE] progress log: ${PROGRESS_LOG}"
echo "[EVAL-SINGLE] done"
