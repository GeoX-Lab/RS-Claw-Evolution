#!/usr/bin/env python3
"""Convert successful Skills-Agent rollout traces into slime SFT data.

The output parquet contains a `messages` column in OpenAI chat-message format,
which can be consumed by slime SFT with:

  --rollout-function-path slime.rollout.sft_rollout.generate_rollout
  --prompt-data <output.parquet>
  --input-key messages
  --loss-type sft_loss
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _format_choices(choices: Any) -> str:
    if not isinstance(choices, list) or not choices:
        return ""
    lines = []
    for idx, choice in enumerate(choices):
        lines.append(f"{chr(ord('A') + idx)}.{choice}")
    return "\n".join(lines)


def _code_execution_to_user(record: dict[str, Any], *, truncate_chars: int) -> dict[str, str]:
    chunks: list[str] = []
    status = _as_text(record.get("execution_status_feedback")).strip()
    if status:
        chunks.append(status)
    stdout = _as_text(record.get("stdout"))
    stderr = _as_text(record.get("stderr"))
    error = record.get("error")
    output = stdout
    if stderr.strip():
        output += ("\n" if output else "") + f"[stderr]\n{stderr}"
    if error:
        output += ("\n" if output else "") + f"[error]\n{_as_text(error)}"
    if truncate_chars > 0 and len(output) > truncate_chars:
        output = output[:truncate_chars] + f"\n...[truncated to {truncate_chars} chars]"
    chunks.append("Code execution output:\n" + output)
    return {"role": "user", "content": "\n\n".join(chunks)}


def _find_records(records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    meta: dict[str, Any] = {}
    input_record: dict[str, Any] = {}
    result: dict[str, Any] | None = None
    for record in records:
        if not isinstance(record, dict):
            continue
        rtype = record.get("type")
        if rtype == "meta":
            meta = record
        elif rtype == "input":
            input_record = record
        elif rtype == "result":
            result = record
    return meta, input_record, result


def _is_correct_result(result: dict[str, Any] | None, correctness_key: str) -> bool:
    if not isinstance(result, dict):
        return False
    if not bool(result.get("answer_format_ok", False)):
        return False
    return bool(result.get(correctness_key, result.get("correct", False)))


def _build_initial_messages(
    meta: dict[str, Any],
    input_record: dict[str, Any],
    *,
    sft_plan_mode: str,
) -> list[dict[str, str]]:
    system_prompt = _as_text(input_record.get("system_prompt")).strip()
    if not system_prompt:
        raise ValueError("question log does not contain full system_prompt; rerun with SKILLS_AGENT_LEAN_QUESTION_LOGS=0")

    question_text = _as_text(input_record.get("question_auto")).strip()
    question_data = _as_text(input_record.get("question_data")).strip()
    if question_data and question_data not in question_text:
        question_text = f"{question_text}{question_data}"
    choices_text = _format_choices(meta.get("choices"))
    if choices_text:
        question_text = f"{question_text}\n\n{choices_text}"

    plan_hint = ""
    if sft_plan_mode == "logged":
        plan_hint = _as_text(input_record.get("plan_hint")).strip()
    if plan_hint:
        question_text = f"{question_text}\n\n{plan_hint}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question_text}"},
    ]


def _truthy_record_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _has_payload(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in {"none", "null"}
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True


def _bad_code_execution_reasons(record: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if _has_payload(record.get("error")):
        reasons.append("code_execution_error")
    if _truthy_record_value(record.get("observation_withheld")):
        reasons.append("observation_withheld")
    if _has_payload(record.get("policy_violation")):
        reasons.append("policy_violation")
    status = _as_text(record.get("execution_status_feedback")).lower()
    if "success: no" in status:
        reasons.append("code_execution_status_failure")
    return sorted(set(reasons))


def _mark_assistant_untrainable(
    messages: list[dict[str, Any]],
    assistant_msg_idx: int | None,
    mask_events: list[dict[str, Any]],
    *,
    reason: str,
    source_record: dict[str, Any],
) -> None:
    if assistant_msg_idx is None or assistant_msg_idx < 0 or assistant_msg_idx >= len(messages):
        return
    message = messages[assistant_msg_idx]
    if message.get("role") != "assistant":
        return
    message["step_loss_mask"] = 0
    mask_events.append({
        "assistant_message_index": assistant_msg_idx,
        "source_turn": source_record.get("turn"),
        "source_role": source_record.get("role"),
        "reason": reason,
    }) 


def _is_trainable_step_loss_mask(value: Any) -> bool:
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


def _build_sft_messages(
    records: list[dict[str, Any]],
    *,
    truncate_observation_chars: int,
    sft_plan_mode: str,
    mask_bad_assistant_turns: bool,
    train_only_final_assistant: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta, input_record, _ = _find_records(records)
    messages: list[dict[str, Any]] = _build_initial_messages(
        meta,
        input_record,
        sft_plan_mode=sft_plan_mode,
    )

    assistant_indices: list[int] = []
    last_assistant_idx: int | None = None
    mask_events: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict) or record.get("type") != "turn":
            continue
        role = str(record.get("role") or "")
        if role == "assistant":
            content = _as_text(record.get("content")).strip()
            if content:
                last_assistant_idx = len(messages)
                assistant_indices.append(last_assistant_idx)
                messages.append({"role": "assistant", "content": content, "step_loss_mask": 1})
        elif role == "code_execution":
            if mask_bad_assistant_turns:
                for reason in _bad_code_execution_reasons(record):
                    _mark_assistant_untrainable(
                        messages,
                        last_assistant_idx,
                        mask_events,
                        reason=reason,
                        source_record=record,
                    )
            messages.append(
                _code_execution_to_user(record, truncate_chars=truncate_observation_chars)
            )
        elif role in {"format_retry", "invalid_action_warning", "system_inject"}:
            if mask_bad_assistant_turns:
                _mark_assistant_untrainable(
                    messages,
                    last_assistant_idx,
                    mask_events,
                    reason=f"{role}_feedback",
                    source_record=record,
                )
            content = _as_text(record.get("content")).strip()
            if content:
                messages.append({"role": "user", "content": content})

    if train_only_final_assistant and assistant_indices:
        for idx in assistant_indices[:-1]:
            messages[idx]["step_loss_mask"] = 0

    assistant_turn_count = len(assistant_indices)
    masked_indices = [
        idx for idx in assistant_indices
        if not _is_trainable_step_loss_mask(messages[idx].get("step_loss_mask", 1))
    ]
    trainable_assistant_turn_count = assistant_turn_count - len(masked_indices)
    stats = {
        "assistant_turn_count": assistant_turn_count,
        "trainable_assistant_turn_count": trainable_assistant_turn_count,
        "masked_assistant_turn_count": len(masked_indices),
        "explicit_bad_turn_mask_count": len({event["assistant_message_index"] for event in mask_events}),
        "mask_events": mask_events,
    }
    return messages, stats


def _iter_question_logs(run_root: Path) -> list[Path]:
    return sorted(
        path for path in run_root.rglob("questions/q*.json")
        if path.is_file()
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "pyarrow is required to write parquet. JSONL was written; install pyarrow or run in the openclaw/slime env."
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rejection-sampled SFT data from rollout question logs.")
    parser.add_argument("--run-root", required=True, help="Rollout BATCH_DIR / run root to scan.")
    parser.add_argument("--output", required=True, help="Output parquet path.")
    parser.add_argument("--jsonl-output", default="", help="Optional JSONL mirror output path.")
    parser.add_argument(
        "--jsonl-only",
        action="store_true",
        help="Write only the JSONL output and skip parquet generation.",
    )
    parser.add_argument(
        "--correctness-key",
        default="raw_correct",
        choices=["raw_correct", "effective_correct", "correct"],
        help="Result field used for rejection sampling.",
    )
    parser.add_argument(
        "--max-invalid-action-warnings",
        type=int,
        default=-1,
        help="If >=0, drop samples with more invalid-action warnings than this.",
    )
    parser.add_argument(
        "--truncate-observation-chars",
        type=int,
        default=12000,
        help="Truncate each code execution observation to this many chars; <=0 disables truncation.",
    )
    parser.add_argument(
        "--sft-plan-mode",
        default="logged",
        choices=["logged", "none"],
        help=(
            "How to build the initial SFT user context. 'logged' preserves the plan_hint "
            "that the teacher saw; 'none' removes the plan hint so the student trains "
            "on the original no-plan question context."
        ),
    )
    parser.add_argument(
        "--mask-bad-assistant-turns",
        action="store_true",
        help=(
            "Set step_loss_mask=0 only on assistant turns with explicit negative feedback "
            "(code execution error, withheld/policy-violating observation, format retry, "
            "or invalid-action/system warning)."
        ),
    )
    parser.add_argument(
        "--train-only-final-assistant",
        action="store_true",
        help="Set step_loss_mask=0 on all assistant turns except the final assistant turn.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root = Path(args.run_root).expanduser().resolve(strict=False)
    rows: list[dict[str, Any]] = []
    skipped = {
        "not_correct": 0,
        "bad_json": 0,
        "missing_full_prompt": 0,
        "invalid_action_warning": 0,
        "empty_messages": 0,
        "no_trainable_assistant": 0,
    }

    for path in _iter_question_logs(run_root):
        try:
            records = _load_json(path)
            if not isinstance(records, list):
                skipped["bad_json"] += 1
                continue
        except Exception:
            skipped["bad_json"] += 1
            continue

        meta, input_record, result = _find_records(records)
        if not _is_correct_result(result, args.correctness_key):
            skipped["not_correct"] += 1
            continue
        invalid_warnings = int((result or {}).get("invalid_action_warning_count") or 0)
        if args.max_invalid_action_warnings >= 0 and invalid_warnings > args.max_invalid_action_warnings:
            skipped["invalid_action_warning"] += 1
            continue

        try:
            messages, message_stats = _build_sft_messages(
                records,
                truncate_observation_chars=args.truncate_observation_chars,
                sft_plan_mode=args.sft_plan_mode,
                mask_bad_assistant_turns=args.mask_bad_assistant_turns,
                train_only_final_assistant=args.train_only_final_assistant,
            )
        except ValueError:
            skipped["missing_full_prompt"] += 1
            continue
        if not any(message.get("role") == "assistant" for message in messages):
            skipped["empty_messages"] += 1
            continue
        if int(message_stats.get("trainable_assistant_turn_count") or 0) <= 0:
            skipped["no_trainable_assistant"] += 1
            continue

        row = {
            "messages": messages,
            "metadata": {
                "source_log": str(path),
                "question_id": str((result or {}).get("question_id") or meta.get("question_id") or ""),
                "question_instance_id": str(meta.get("question_instance_id") or input_record.get("question_instance_id") or ""),
                "session_id": str(meta.get("session_id") or (result or {}).get("session_id") or ""),
                "final_answer": (result or {}).get("final_answer"),
                "gt_answer": (result or {}).get("gt_answer") or meta.get("gt_answer"),
                "gt_code": input_record.get("question_gt_code") or meta.get("gt_code") or (result or {}).get("gt_code"),
                "raw_correct": bool((result or {}).get("raw_correct", False)),
                "effective_correct": bool((result or {}).get("effective_correct", False)),
                "correct": bool((result or {}).get("correct", False)),
                "raw_correct_before_required_tool_rule": bool(
                    (result or {}).get(
                        "raw_correct_before_required_tool_rule",
                        (result or {}).get("raw_correct", False),
                    )
                ),
                "required_tool_rule": (result or {}).get("required_tool_rule"),
                "required_tool_rule_applied": bool((result or {}).get("required_tool_rule_applied", False)),
                "required_tool_rule_satisfied": (result or {}).get("required_tool_rule_satisfied"),
                "required_tool_rule_violation": bool((result or {}).get("required_tool_rule_violation", False)),
                "total_turns": (result or {}).get("total_turns"),
                "code_exec_count": (result or {}).get("code_exec_count"),
                "invalid_action_warning_count": invalid_warnings,
                "sft_plan_mode": args.sft_plan_mode,
                "teacher_plan_hint_enabled": bool(_as_text(input_record.get("plan_hint")).strip()),
                "teacher_plan_hint_selected_plan_key": (
                    input_record.get("plan_hint_policy", {}).get("selected_plan_key")
                    if isinstance(input_record.get("plan_hint_policy"), dict)
                    else input_record.get("question_active_plan_key")
                ),
                "teacher_question_active_plan_key": input_record.get("question_active_plan_key"),
                "mask_bad_assistant_turns": bool(args.mask_bad_assistant_turns),
                "train_only_final_assistant": bool(args.train_only_final_assistant),
                **message_stats,
            },
        }
        rows.append(row)

    output_path = Path(args.output).expanduser().resolve(strict=False)
    jsonl_path = (
        Path(args.jsonl_output).expanduser().resolve(strict=False)
        if args.jsonl_output
        else output_path.with_suffix(".jsonl")
    )
    _write_jsonl(jsonl_path, rows)

    if not args.jsonl_only:
        _write_parquet(output_path, rows)

    summary = {
        "run_root": str(run_root),
        "output": None if args.jsonl_only else str(output_path),
        "jsonl_output": str(jsonl_path),
        "jsonl_only": bool(args.jsonl_only),
        "accepted": len(rows),
        "skipped": skipped,
    }
    summary_base_path = jsonl_path if args.jsonl_only else output_path
    summary_path = summary_base_path.with_suffix(summary_base_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
