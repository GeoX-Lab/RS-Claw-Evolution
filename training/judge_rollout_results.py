#!/usr/bin/env python3
"""Run train-style final groundedness judging over rollout-only question logs.

The rollout-only scheduler writes one question log per sampled episode under:

    <run_root>/epoch_*/rollout/q*/worker_*/questions/q*.json

This script judges each raw-GT-correct episode with the same groundedness prompt
used by training-time final reward correction, then records the subset that
passed both raw GT and dataflow but was flipped negative by the judge.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from judge_prompt_utils import build_episode_groundedness_prompt, parse_boxed_score


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _safe_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    return None


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _truncate_output(text: str, max_chars: int = 8000) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n\n... [truncated, total {len(text)} chars] ...\n\n" + text[-half:]


def _normalize_choice_text(choice: object) -> str:
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        for key in ("text", "content", "label", "value"):
            value = choice.get(key)
            if isinstance(value, str):
                return value
    return str(choice)


def _build_question_query(input_record: dict[str, Any], meta_record: dict[str, Any]) -> str:
    query = str(input_record.get("question_auto") or "") + str(input_record.get("question_data") or "")
    choices = meta_record.get("choices")
    if isinstance(choices, list) and choices:
        query += "\n" + "\n".join(
            f"{chr(ord('A') + idx)}.{_normalize_choice_text(choice)}"
            for idx, choice in enumerate(choices)
        )
    plan_hint = str(input_record.get("plan_hint") or "").strip()
    if plan_hint:
        query += "\n\n" + plan_hint
    return query


def _reconstruct_messages_from_question_log(records: list[dict[str, Any]]) -> tuple[list[dict[str, str]], str, str]:
    meta_record = next((record for record in records if record.get("type") == "meta"), {})
    input_record = next((record for record in records if record.get("type") == "input"), {})
    result_record = next((record for record in records if record.get("type") == "result"), {})

    system_prompt = str(input_record.get("system_prompt") or "")
    query = _build_question_query(input_record, meta_record)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {query}"},
    ]

    final_response_text = ""
    for record in records:
        if record.get("type") != "turn":
            continue
        role = str(record.get("role") or "")
        if role == "assistant":
            content = str(record.get("content") or "")
            messages.append({"role": "assistant", "content": content})
            final_response_text = content
            continue
        if role in {"system_inject", "format_retry"}:
            content = str(record.get("content") or "")
            messages.append({"role": "user", "content": content})
            continue
        if role == "code_execution":
            output_parts = []
            stdout_text = str(record.get("stdout") or "")
            stderr_text = str(record.get("stderr") or "")
            error_text = str(record.get("error") or "")
            if stdout_text:
                output_parts.append(stdout_text)
            if stderr_text:
                output_parts.append(f"[stderr]\n{stderr_text}")
            if error_text:
                output_parts.append(f"[Error]\n{error_text}")
            output_text = "\n".join(output_parts) if output_parts else "(no output)"
            messages.append({"role": "user", "content": f"Code execution output:\n{_truncate_output(output_text)}"})

    terminal_feedback = str(result_record.get("terminal_feedback") or "")
    return messages, final_response_text, terminal_feedback


def _parse_groundedness_judge_content(content: str) -> dict[str, Any]:
    stripped = content.strip()
    score = parse_boxed_score(stripped)
    rationale = stripped
    match_iter = list(re.finditer(r"\\boxed\{\s*[+-]?\d+\s*\}", stripped))
    if match_iter:
        rationale = stripped[: match_iter[-1].start()].strip()
    return {
        "score": score,
        "reason": rationale,
        "raw_judge_response": stripped,
    }


def _iter_question_log_paths(run_root: Path) -> list[Path]:
    if run_root.is_file():
        return [run_root] if run_root.name.startswith("q") and run_root.suffix.lower() == ".json" else []
    if not run_root.is_dir():
        return []

    paths = sorted(run_root.glob("epoch_*/rollout/q*/worker_*/questions/q*.json"))
    if paths:
        return paths
    return sorted(run_root.rglob("questions/q*.json"))


def _parse_question_log(path: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None:
    payload = _load_json(path)
    if not isinstance(payload, list):
        return None
    records = [record for record in payload if isinstance(record, dict)]
    meta = next((record for record in records if record.get("type") == "meta"), {})
    result = next((record for record in records if record.get("type") == "result"), None)
    if not isinstance(result, dict):
        return None
    return meta, result, records


def _path_context(path: Path) -> dict[str, Any]:
    context: dict[str, Any] = {
        "epoch_id": None,
        "epoch_dir": None,
        "rollout_question_dir": None,
        "worker_name": None,
    }
    for part in path.parts:
        if part.startswith("epoch_"):
            context["epoch_dir"] = part
            suffix = part.removeprefix("epoch_")
            if suffix.isdigit():
                context["epoch_id"] = int(suffix)
        elif part.startswith("q") and part[1:].isdigit():
            context["rollout_question_dir"] = part
        elif part.startswith("worker_"):
            context["worker_name"] = part
    return context


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve(strict=False).relative_to(root.resolve(strict=False)))
    except ValueError:
        return str(path)


def _has_dataflow_supervision(result: dict[str, Any]) -> bool:
    has_dataflow = _safe_bool(result.get("gt_dataflow_has_dataflow"))
    total_count = _safe_int(result.get("gt_dataflow_total_count"))
    ordered_steps = _as_list(result.get("gt_dataflow_ordered_steps"))
    if has_dataflow is True:
        return total_count is None or total_count > 0 or bool(ordered_steps)
    if total_count is not None:
        return total_count > 0
    return bool(ordered_steps)


def _dataflow_passed(result: dict[str, Any]) -> bool:
    if not _has_dataflow_supervision(result):
        return False
    complete = _safe_bool(result.get("gt_dataflow_complete"))
    gate_applied = _safe_bool(result.get("gt_dataflow_gate_applied"))
    return complete is True and gate_applied is not True


def _get_gt_answer_letter(gt_answer: Any) -> str:
    if not isinstance(gt_answer, dict):
        return "Unknown"
    whitelist = gt_answer.get("whitelist")
    if isinstance(whitelist, str) and whitelist.strip():
        return whitelist.strip().upper()
    return "Unknown"


def _build_base_record(
    *,
    path: Path,
    root: Path,
    meta: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    path_info = _path_context(path)
    question_id = result.get("question_id", meta.get("question_id"))
    question_instance_id = (
        result.get("question_instance_id")
        or meta.get("question_instance_id")
        or path.stem.removeprefix("q")
    )
    raw_correct = _safe_bool(result.get("raw_correct"))
    if raw_correct is None:
        raw_correct = _safe_bool(result.get("correct"))

    return {
        "question_id": str(question_id) if question_id is not None else "",
        "question_instance_id": str(question_instance_id) if question_instance_id is not None else "",
        "question_instance_ordinal": meta.get("question_instance_ordinal"),
        "epoch_id": path_info.get("epoch_id"),
        "epoch_dir": path_info.get("epoch_dir"),
        "rollout_question_dir": path_info.get("rollout_question_dir"),
        "worker_name": path_info.get("worker_name"),
        "question_log_path": str(path.resolve(strict=False)),
        "relative_question_log_path": _relative_path(path, root),
        "answer": result.get("final_answer", result.get("answer")),
        "raw_answer": result.get("raw_answer"),
        "answer_format_ok": _safe_bool(result.get("answer_format_ok")),
        "answer_source": result.get("answer_source"),
        "gt_answer": result.get("gt_answer", meta.get("gt_answer")),
        "ground_truth_option": _get_gt_answer_letter(result.get("gt_answer", meta.get("gt_answer"))),
        "raw_gt_correct": raw_correct is True,
        "effective_correct": _safe_bool(result.get("effective_correct")),
        "reported_correct": _safe_bool(result.get("correct")),
        "gt_dataflow_has_dataflow": _safe_bool(result.get("gt_dataflow_has_dataflow")),
        "gt_dataflow_complete": _safe_bool(result.get("gt_dataflow_complete")),
        "gt_dataflow_gate_applied": _safe_bool(result.get("gt_dataflow_gate_applied")),
        "gt_dataflow_passed": _dataflow_passed(result),
        "gt_dataflow_progress_ratio": _safe_float(result.get("gt_dataflow_progress_ratio")),
        "gt_dataflow_completed_count": _safe_int(result.get("gt_dataflow_completed_count")),
        "gt_dataflow_total_count": _safe_int(result.get("gt_dataflow_total_count")),
        "gt_dataflow_remaining_steps": _as_list(result.get("gt_dataflow_remaining_steps")),
    }


def _judge_record(
    *,
    client: Any,
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    result: dict[str, Any],
) -> dict[str, Any]:
    messages, final_response_text, terminal_feedback = _reconstruct_messages_from_question_log(records)
    final_answer = str(result.get("final_answer") or result.get("answer") or result.get("raw_answer") or final_response_text or "")
    judge_messages = build_episode_groundedness_prompt(
        messages=messages,
        final_response_text=final_response_text,
        final_answer=final_answer,
        terminal_feedback=terminal_feedback,
    )

    request_kwargs: dict[str, Any] = {
        "model": args.judge_model,
        "messages": judge_messages,
        "temperature": float(args.judge_temperature),
        "max_tokens": int(args.max_tokens),
    }
    if args.disable_thinking:
        request_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    last_error = ""
    for attempt in range(1, int(args.request_retries) + 1):
        try:
            response = client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content or ""
            parsed = _parse_groundedness_judge_content(content)
            judge_score = parsed["score"]
            judge_correct = judge_score is None or judge_score >= 0
            return {
                "judge_verdict": "correct" if judge_correct else "incorrect",
                "judge_score": judge_score,
                "judge_was_run": True,
                "judge_reason": parsed["reason"],
                "judge_raw_response": parsed["raw_judge_response"],
                "judge_prompt_type": "train_episode_groundedness_prompt",
                "judge_flipped_raw_positive_to_negative": bool(judge_score is not None and judge_score < 0),
                "judge_error": "",
                "timestamp": time.time(),
            }
        except Exception as exc:  # pragma: no cover - depends on live judge service
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < int(args.request_retries):
                time.sleep(float(args.retry_sleep_seconds))

    return {
        "judge_verdict": "unknown",
        "judge_score": None,
        "judge_was_run": False,
        "judge_reason": "judge_request_failed",
        "judge_raw_response": "",
        "judge_prompt_type": "train_episode_groundedness_prompt",
        "judge_flipped_raw_positive_to_negative": False,
        "judge_error": last_error,
        "timestamp": time.time(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge rollout-only question logs and record GT+dataflow positives flipped negative by judge.",
    )
    parser.add_argument("--run-root", required=True, help="Rollout-only BATCH_DIR or a single q*.json log.")
    parser.add_argument("--judge-base-url", required=True, help="Judge OpenAI-compatible base URL.")
    parser.add_argument("--judge-model", default="qwen3-8b", help="Judge served model name.")
    parser.add_argument("--judge-api-key", default="ollama", help="Judge API key.")
    parser.add_argument("--judge-temperature", type=float, default=0.0, help="Judge decoding temperature.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max judge response tokens.")
    parser.add_argument("--request-retries", type=int, default=3, help="Attempts per judge request.")
    parser.add_argument("--retry-sleep-seconds", type=float, default=2.0, help="Sleep between judge retries.")
    parser.add_argument("--output", required=True, help="Path to write full judge_results.json.")
    parser.add_argument(
        "--flips-output",
        required=True,
        help="Path to write JSONL records where raw GT and dataflow passed but judge returned negative.",
    )
    parser.add_argument(
        "--judge-all",
        action="store_true",
        help="Judge every parsed episode. By default only raw-GT-correct episodes are judged.",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass SGLang chat_template_kwargs.enable_thinking=false in judge requests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan logs and write outputs without calling the judge service.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root = Path(args.run_root).expanduser().resolve(strict=False)
    output_path = Path(args.output).expanduser().resolve(strict=False)
    flips_output_path = Path(args.flips_output).expanduser().resolve(strict=False)

    question_logs = _iter_question_log_paths(run_root)
    client = None
    if not args.dry_run:
        from openai import OpenAI

        client = OpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url)

    judged_results: list[dict[str, Any]] = []
    judge_flip_records: list[dict[str, Any]] = []
    skipped_reasons: Counter[str] = Counter()

    for idx, log_path in enumerate(question_logs, start=1):
        parsed = _parse_question_log(log_path)
        if parsed is None:
            skipped_reasons["invalid_question_log"] += 1
            continue
        meta, result, records = parsed
        base_record = _build_base_record(path=log_path, root=run_root, meta=meta, result=result)

        raw_gt_correct = bool(base_record.get("raw_gt_correct"))
        if args.dry_run:
            judge_payload = {
                "judge_verdict": "dry_run",
                "judge_score": None,
                "judge_was_run": False,
                "judge_reason": "dry_run",
                "judge_raw_response": "",
                "judge_prompt_type": "train_episode_groundedness_prompt",
                "judge_flipped_raw_positive_to_negative": False,
                "judge_error": "",
                "timestamp": time.time(),
            }
        elif args.judge_all or raw_gt_correct:
            judge_payload = _judge_record(client=client, args=args, records=records, result=result)
        else:
            judge_payload = {
                "judge_verdict": "incorrect",
                "judge_score": None,
                "judge_was_run": False,
                "judge_reason": "raw_gt_incorrect_train_style_groundedness_judge_not_run",
                "judge_raw_response": "",
                "judge_prompt_type": "train_episode_groundedness_prompt",
                "judge_flipped_raw_positive_to_negative": False,
                "judge_error": "",
                "timestamp": time.time(),
            }

        judged = {**base_record, **judge_payload}
        judged["gt_dataflow_pass_judge_flipped_negative"] = bool(
            judged.get("raw_gt_correct")
            and judged.get("gt_dataflow_passed")
            and judged.get("judge_was_run")
            and judged.get("judge_score") is not None
            and float(judged.get("judge_score")) < 0.0
        )
        judged_results.append(judged)
        if judged["gt_dataflow_pass_judge_flipped_negative"]:
            judge_flip_records.append(judged)

        if idx % 20 == 0:
            print(f"[JUDGE] processed={idx}/{len(question_logs)} flips={len(judge_flip_records)}")

    total = len(judged_results)
    raw_gt_correct_count = sum(1 for item in judged_results if item.get("raw_gt_correct"))
    dataflow_pass_count = sum(1 for item in judged_results if item.get("gt_dataflow_passed"))
    raw_gt_and_dataflow_pass_count = sum(
        1
        for item in judged_results
        if item.get("raw_gt_correct") and item.get("gt_dataflow_passed")
    )
    judge_run_count = sum(1 for item in judged_results if item.get("judge_was_run"))
    judge_correct_count = sum(1 for item in judged_results if item.get("judge_verdict") == "correct")
    judge_error_count = sum(1 for item in judged_results if item.get("judge_error"))

    summary = {
        "mode": "rollout_only_final_judge",
        "run_root": str(run_root),
        "question_log_count": len(question_logs),
        "judged_result_count": total,
        "judge_model": args.judge_model,
        "judge_base_url": args.judge_base_url,
        "judge_temperature": float(args.judge_temperature),
        "judge_prompt_type": "train_episode_groundedness_prompt",
        "judge_all": bool(args.judge_all),
        "dry_run": bool(args.dry_run),
        "raw_gt_correct_count": raw_gt_correct_count,
        "dataflow_pass_count": dataflow_pass_count,
        "raw_gt_and_dataflow_pass_count": raw_gt_and_dataflow_pass_count,
        "judge_run_count": judge_run_count,
        "judge_correct_count": judge_correct_count,
        "judge_accuracy_over_all": (judge_correct_count / total) if total else 0.0,
        "judge_error_count": judge_error_count,
        "gt_dataflow_pass_judge_flipped_negative_count": len(judge_flip_records),
        "gt_dataflow_pass_judge_flipped_negative_rate": (
            len(judge_flip_records) / raw_gt_and_dataflow_pass_count
            if raw_gt_and_dataflow_pass_count
            else 0.0
        ),
        "skipped_reasons": dict(skipped_reasons),
        "output": str(output_path),
        "flips_output": str(flips_output_path),
        "results": judged_results,
    }

    _write_json(output_path, summary)
    _write_jsonl(flips_output_path, judge_flip_records)

    print(
        "[JUDGE] done "
        f"logs={len(question_logs)} raw_gt_correct={raw_gt_correct_count} "
        f"raw_gt_and_dataflow_pass={raw_gt_and_dataflow_pass_count} "
        f"judge_run={judge_run_count} judge_errors={judge_error_count} "
        f"gt_dataflow_pass_judge_flips={len(judge_flip_records)}"
    )
    print(f"[JUDGE] output={output_path}")
    print(f"[JUDGE] flips_output={flips_output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
