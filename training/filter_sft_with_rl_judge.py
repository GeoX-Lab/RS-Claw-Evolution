#!/usr/bin/env python3
"""Filter Skills-Agent SFT rows with the RL groundedness judge.

Input rows are expected to look like the output of
``skills_agent/convert_rollout_to_sft.py``:

    {"messages": [...], "metadata": {...}}

The script reuses the same groundedness judge template as RL training/eval code,
but its offline SFT defaults provide the judge with full trajectory context and
ground-truth code when available. Rows are kept only when the judge score passes
``--pass-score-min``. The default is strict: keep explicit ``\\boxed{1}`` only,
and drop unknown/unparseable judge outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from typing import Any, Iterator

from judge_prompt_utils import (
    build_episode_groundedness_prompt,
    flatten_message_content,
    parse_boxed_score,
)


_BOXED_SCORE_TOKEN_RE = re.compile(r"\\boxed\{\s*[+-]?\d+\s*\}")
_ANSWER_TAG_RE = re.compile(r"<Answer>\s*([^<]+?)\s*</Answer>", re.IGNORECASE | re.DOTALL)
_GROUND_TRUTH_CODE_KEYS = (
    "gt_code",
    "gtcode",
    "question_gt_code",
    "ground_truth_code",
    "reference_code",
    "gold_code",
)


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(_json_dumps(record) + "\n")
    handle.flush()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _shorten_text(text: Any, max_chars: int = 240) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= max_chars:
        return value
    return value[: max(0, max_chars - 3)] + "..."


def _counter_summary(counter: Counter[str]) -> str:
    if not counter:
        return "{}"
    parts = [f"{key}:{counter[key]}" for key in sorted(counter.keys())]
    return "{" + ",".join(parts) + "}"


def _proxy_health_url_from_base_url(base_url: str) -> str:
    parsed = urlsplit(str(base_url or "").strip())
    path = parsed.path or ""
    if path.endswith("/v1"):
        path = path[:-3]
    path = path.rstrip("/") + "/healthz"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _default_audit_path(output_path: Path) -> Path:
    if output_path.suffix:
        return output_path.with_name(f"{output_path.stem}.judge_audit.jsonl")
    return output_path.with_name(f"{output_path.name}.judge_audit.jsonl")


def _default_summary_path(output_path: Path) -> Path:
    if output_path.suffix:
        return output_path.with_name(f"{output_path.stem}.summary.json")
    return output_path.with_name(f"{output_path.name}.summary.json")


def _safe_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    return None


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


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _first_text_by_keys(payload: Any, keys: tuple[str, ...]) -> tuple[str, str]:
    if not isinstance(payload, dict):
        return "", ""
    for key in keys:
        value = payload.get(key)
        text = flatten_message_content(value).strip()
        if text:
            return text, key
    return "", ""


@lru_cache(maxsize=4096)
def _load_ground_truth_code_from_source_log(source_log: str) -> tuple[str, str]:
    if not source_log:
        return "", ""

    path = Path(source_log).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        return "", ""

    try:
        records = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return "", ""
    if not isinstance(records, list):
        return "", ""

    for record in records:
        text, key = _first_text_by_keys(record, _GROUND_TRUTH_CODE_KEYS)
        if text:
            return text, f"source_log:{key}"
    return "", ""


@lru_cache(maxsize=1)
def _load_benchmark_ground_truth_code_map() -> dict[str, str]:
    path = Path("benchmark/train.json")
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}

    items = data.items() if isinstance(data, dict) else enumerate(data) if isinstance(data, list) else []
    mapping: dict[str, str] = {}
    for key, value in items:
        if not isinstance(value, dict):
            continue
        qid = str(value.get("question_id") or value.get("id") or key or "").strip()
        gt_code = flatten_message_content(value.get("gt_code")).strip()
        if qid and gt_code:
            mapping[qid] = gt_code
    return mapping


def _get_ground_truth_code(row: dict[str, Any], metadata: dict[str, Any]) -> tuple[str, str]:
    text, key = _first_text_by_keys(metadata, _GROUND_TRUTH_CODE_KEYS)
    if text:
        return text, f"metadata:{key}"

    text, key = _first_text_by_keys(row, _GROUND_TRUTH_CODE_KEYS)
    if text:
        return text, f"row:{key}"

    text, source = _load_ground_truth_code_from_source_log(str(metadata.get("source_log") or ""))
    if text:
        return text, source

    question_id = str(metadata.get("question_id") or "").strip()
    if question_id:
        text = _load_benchmark_ground_truth_code_map().get(question_id, "")
        if text:
            return text, "benchmark/train.json:gt_code"
    return "", ""


def _iter_jsonl_rows(path: Path) -> Iterator[tuple[int, dict[str, Any] | None, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                yield line_number, None, f"json_decode_error: {exc}"
                continue
            if not isinstance(row, dict):
                yield line_number, None, f"row_is_{type(row).__name__}_not_object"
                continue
            yield line_number, row, ""


def _iter_parquet_rows(path: Path) -> Iterator[tuple[int, dict[str, Any] | None, str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required to read parquet input") from exc

    table = pq.read_table(path)
    for row_number, row in enumerate(table.to_pylist(), start=1):
        if not isinstance(row, dict):
            yield row_number, None, f"row_is_{type(row).__name__}_not_object"
            continue
        yield row_number, row, ""


def _iter_input_rows(path: Path) -> Iterator[tuple[int, dict[str, Any] | None, str]]:
    if path.suffix.lower() == ".parquet":
        yield from _iter_parquet_rows(path)
    else:
        yield from _iter_jsonl_rows(path)


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "pyarrow is required to write parquet. Filtered JSONL and audit were already written."
        ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _last_assistant_content(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            content = flatten_message_content(message.get("content")).strip()
            if content:
                return content
    return ""


def _extract_answer_tag(text: str) -> str:
    matches = _ANSWER_TAG_RE.findall(text or "")
    if not matches:
        return ""
    return matches[-1].strip()


def _get_final_answer(metadata: dict[str, Any], final_response_text: str) -> str:
    for key in ("final_answer", "answer", "raw_answer"):
        value = metadata.get(key)
        if value is None:
            continue
        text = flatten_message_content(value).strip()
        if text:
            return text
    answer_tag = _extract_answer_tag(final_response_text)
    if answer_tag:
        return answer_tag
    return final_response_text


def _parse_groundedness_judge_content(content: str) -> dict[str, Any]:
    stripped = (content or "").strip()
    score = parse_boxed_score(stripped)
    reason = stripped
    match_iter = list(_BOXED_SCORE_TOKEN_RE.finditer(stripped))
    if match_iter:
        reason = stripped[: match_iter[-1].start()].strip()
    return {
        "score": score,
        "reason": reason,
        "raw_response": stripped,
    }


def _base_audit_record(
    *,
    input_path: Path,
    input_index: int,
    row: dict[str, Any] | None,
) -> dict[str, Any]:
    metadata = _as_dict((row or {}).get("metadata"))
    return {
        "input": str(input_path),
        "input_index": input_index,
        "source_log": metadata.get("source_log"),
        "question_id": metadata.get("question_id"),
        "question_instance_id": metadata.get("question_instance_id"),
        "session_id": metadata.get("session_id"),
        "raw_correct": metadata.get("raw_correct"),
        "effective_correct": metadata.get("effective_correct"),
        "correct": metadata.get("correct"),
    }


def _is_candidate(metadata: dict[str, Any], correctness_key: str) -> tuple[bool, str]:
    if correctness_key == "none":
        return True, ""
    value = _safe_bool(metadata.get(correctness_key))
    if value is True:
        return True, ""
    return False, f"{correctness_key}_is_not_true"


def _judge_verdict(score: int | None, pass_score_min: int) -> str:
    if score is None:
        return "unknown"
    if score >= pass_score_min:
        return "grounded"
    return "ungrounded"


def _decide_keep(score: int | None, *, unknown_policy: str, pass_score_min: int) -> bool:
    if score is None:
        if unknown_policy == "keep":
            return True
        if unknown_policy == "drop":
            return False
        raise RuntimeError("judge score is unknown and --unknown-policy=error")
    return score >= pass_score_min


def _call_judge(
    *,
    client: Any,
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    final_response_text: str,
    final_answer: str,
    terminal_feedback: str,
    choices: Any,
    ground_truth_code: str,
    ground_truth_code_source: str,
) -> dict[str, Any]:
    include_gtcode = bool(args.judge_include_gtcode and ground_truth_code)
    prompt_type = (
        "sft_filter_full_history_gtcode_groundedness_prompt"
        if bool(args.judge_full_history) and include_gtcode
        else "sft_filter_full_history_groundedness_prompt"
        if bool(args.judge_full_history)
        else "sft_filter_recent_history_gtcode_groundedness_prompt"
        if include_gtcode
        else "train_episode_groundedness_prompt"
    )
    judge_messages = build_episode_groundedness_prompt(
        messages=messages,
        final_response_text=final_response_text,
        final_answer=final_answer,
        terminal_feedback=terminal_feedback,
        choices=choices,
        max_history_turns=int(args.max_history_turns),
        include_full_history=bool(args.judge_full_history),
        ground_truth_code=ground_truth_code if include_gtcode else "",
    )

    request_kwargs: dict[str, Any] = {
        "model": args.judge_model,
        "messages": judge_messages,
        "temperature": float(args.judge_temperature),
        "max_tokens": int(args.max_tokens),
    }
    if args.request_timeout_seconds > 0:
        request_kwargs["timeout"] = float(args.request_timeout_seconds)
    if args.disable_thinking:
        request_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    last_error = ""
    attempt_errors: list[dict[str, Any]] = []
    for attempt in range(1, int(args.request_retries) + 1):
        try:
            response = client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content or ""
            parsed = _parse_groundedness_judge_content(content)
            return {
                "judge_was_run": True,
                "judge_error": "",
                "judge_score": parsed["score"],
                "judge_reason": parsed["reason"],
                "judge_raw_response": parsed["raw_response"],
                "judge_prompt_type": prompt_type,
                "judge_full_history": bool(args.judge_full_history),
                "judge_max_history_turns": int(args.max_history_turns),
                "judge_include_gtcode": bool(args.judge_include_gtcode),
                "judge_gtcode_present": bool(ground_truth_code),
                "judge_gtcode_source": ground_truth_code_source if ground_truth_code else "",
                "judge_gtcode_chars": len(ground_truth_code or ""),
                "judge_attempts": attempt,
                "judge_retry_errors": attempt_errors,
                "timestamp": time.time(),
            }
        except Exception as exc:  # pragma: no cover - depends on live judge service
            last_error = f"{type(exc).__name__}: {exc}"
            attempt_errors.append({"attempt": attempt, "error": last_error})
            if attempt < int(args.request_retries):
                time.sleep(float(args.retry_sleep_seconds))

    return {
        "judge_was_run": False,
        "judge_error": last_error,
        "judge_score": None,
        "judge_reason": "judge_request_failed",
        "judge_raw_response": "",
        "judge_prompt_type": prompt_type,
        "judge_full_history": bool(args.judge_full_history),
        "judge_max_history_turns": int(args.max_history_turns),
        "judge_include_gtcode": bool(args.judge_include_gtcode),
        "judge_gtcode_present": bool(ground_truth_code),
        "judge_gtcode_source": ground_truth_code_source if ground_truth_code else "",
        "judge_gtcode_chars": len(ground_truth_code or ""),
        "judge_attempts": int(args.request_retries),
        "judge_retry_errors": attempt_errors,
        "timestamp": time.time(),
    }


def _dry_run_judge_result(
    args: argparse.Namespace,
    *,
    ground_truth_code: str,
    ground_truth_code_source: str,
) -> dict[str, Any]:
    include_gtcode = bool(args.judge_include_gtcode and ground_truth_code)
    prompt_type = (
        "sft_filter_full_history_gtcode_groundedness_prompt"
        if bool(args.judge_full_history) and include_gtcode
        else "sft_filter_full_history_groundedness_prompt"
        if bool(args.judge_full_history)
        else "sft_filter_recent_history_gtcode_groundedness_prompt"
        if include_gtcode
        else "train_episode_groundedness_prompt"
    )
    return {
        "judge_was_run": False,
        "judge_error": "",
        "judge_score": None,
        "judge_reason": "dry_run",
        "judge_raw_response": "",
        "judge_prompt_type": prompt_type,
        "judge_full_history": bool(args.judge_full_history),
        "judge_max_history_turns": int(args.max_history_turns),
        "judge_include_gtcode": bool(args.judge_include_gtcode),
        "judge_gtcode_present": bool(ground_truth_code),
        "judge_gtcode_source": ground_truth_code_source if ground_truth_code else "",
        "judge_gtcode_chars": len(ground_truth_code or ""),
        "judge_attempts": 0,
        "judge_retry_errors": [],
        "timestamp": time.time(),
    }


def _append_judge_metadata(
    row: dict[str, Any],
    audit_record: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    copied = dict(row)
    metadata = dict(_as_dict(copied.get("metadata")))
    metadata["rl_judge"] = {
        "score": audit_record.get("judge_score"),
        "verdict": audit_record.get("judge_verdict"),
        "kept": audit_record.get("kept"),
        "reason": audit_record.get("judge_reason"),
        "model": args.judge_model,
        "base_url": args.judge_base_url,
        "prompt_type": audit_record.get("judge_prompt_type"),
        "full_history": audit_record.get("judge_full_history"),
        "max_history_turns": audit_record.get("judge_max_history_turns"),
        "include_gtcode": audit_record.get("judge_include_gtcode"),
        "gtcode_present": audit_record.get("judge_gtcode_present"),
        "gtcode_source": audit_record.get("judge_gtcode_source"),
        "gtcode_chars": audit_record.get("judge_gtcode_chars"),
        "timestamp": audit_record.get("timestamp"),
    }
    copied["metadata"] = metadata
    return copied


def _normalize_step_loss_masks_for_sft(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    copied = dict(row)
    messages = _as_list(copied.get("messages"))
    normalized_messages: list[Any] = []
    stats = {
        "assistant_messages": 0,
        "assistant_masks_repaired_to_one": 0,
        "assistant_masks_normalized_to_zero": 0,
        "assistant_masks_explicit_zero": 0,
        "assistant_masks_explicit_one": 0,
    }

    for message in messages:
        if not isinstance(message, dict):
            normalized_messages.append(message)
            continue
        normalized = dict(message)
        if normalized.get("role") == "assistant":
            stats["assistant_messages"] += 1
            raw_mask = normalized.get("step_loss_mask") if "step_loss_mask" in normalized else None
            if _is_trainable_step_loss_mask(raw_mask):
                if raw_mask == 1:
                    stats["assistant_masks_explicit_one"] += 1
                else:
                    stats["assistant_masks_repaired_to_one"] += 1
                normalized["step_loss_mask"] = 1
            else:
                if raw_mask == 0:
                    stats["assistant_masks_explicit_zero"] += 1
                else:
                    stats["assistant_masks_normalized_to_zero"] += 1
                normalized["step_loss_mask"] = 0
        normalized_messages.append(normalized)

    copied["messages"] = normalized_messages
    metadata = dict(_as_dict(copied.get("metadata")))
    metadata["sft_step_loss_mask_normalization"] = stats
    copied["metadata"] = metadata
    return copied, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter Skills-Agent SFT JSONL/Parquet rows with the RL groundedness judge. "
            "Default behavior keeps only explicit judge score \\boxed{1}."
        )
    )
    parser.add_argument("--input", required=True, help="Input SFT JSONL or parquet path.")
    parser.add_argument("--output", required=True, help="Filtered SFT JSONL output path.")
    parser.add_argument("--parquet-output", default="", help="Optional filtered parquet output path.")
    parser.add_argument("--audit-output", default="", help="Optional per-row judge audit JSONL path.")
    parser.add_argument("--summary-output", default="", help="Optional summary JSON path.")
    parser.add_argument(
        "--candidate-correctness-key",
        default="raw_correct",
        choices=["raw_correct", "effective_correct", "correct", "none"],
        help="Only judge rows whose metadata key is true. Use 'none' to judge all rows.",
    )
    parser.add_argument(
        "--pass-score-min",
        type=int,
        default=1,
        choices=[-1, 0, 1],
        help="Minimum parsed boxed score to keep a judged row. Default keeps only boxed{1}.",
    )
    parser.add_argument(
        "--unknown-policy",
        default="drop",
        choices=["drop", "keep", "error"],
        help="What to do when the judge response cannot be parsed or the request fails.",
    )
    parser.add_argument(
        "--judge-base-url",
        default=os.getenv("JUDGE_BASE_URL", "http://127.0.0.1:30000/v1"),
        help="OpenAI-compatible judge base URL.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.getenv("JUDGE_MODEL", "qwen3-32b"),
        help="Served judge model name.",
    )
    parser.add_argument(
        "--judge-api-key",
        default=os.getenv("JUDGE_API_KEY", "ollama"),
        help="Judge API key.",
    )
    parser.add_argument(
        "--preflight",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("SFT_JUDGE_PREFLIGHT", True),
        help="Probe the judge endpoint before filtering. Enabled by default.",
    )
    parser.add_argument(
        "--fail-fast-on-request-error",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("SFT_JUDGE_FAIL_FAST_ON_REQUEST_ERROR", True),
        help="Abort on judge transport/API failures instead of silently applying unknown-policy. Enabled by default.",
    )
    parser.add_argument(
        "--disable-env-proxies",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("SFT_JUDGE_DISABLE_ENV_PROXIES", True),
        help="Ignore HTTP_PROXY/ALL_PROXY for judge calls. Enabled by default so localhost endpoints are not routed through proxies.",
    )
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--request-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-seconds", type=float, default=2.0)
    parser.add_argument("--request-timeout-seconds", type=float, default=900.0)
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=6,
        help="How many recent interaction turns the judge prompt should include.",
    )
    parser.add_argument(
        "--judge-full-history",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("SFT_JUDGE_FULL_HISTORY", True),
        help=(
            "Include the full action/observation history in SFT judge prompts. "
            "Enabled by default for offline SFT filtering; RL online judging keeps its own defaults."
        ),
    )
    parser.add_argument(
        "--judge-include-gtcode",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("SFT_JUDGE_INCLUDE_GTCODE", True),
        help="Include ground-truth/reference code in SFT judge prompts when available. Enabled by default.",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs.enable_thinking=false to SGLang/OpenAI-compatible server.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate rows and build audit without calling the judge service.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="1-based input row/line index to start from.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Maximum number of input rows to consider after --start-index. 0 means all.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=20,
        help="Print progress every N considered rows. 0 disables progress printing.",
    )
    parser.add_argument(
        "--no-append-judge-metadata",
        action="store_true",
        help="Do not add metadata.rl_judge to kept rows.",
    )
    parser.add_argument(
        "--no-normalize-step-loss-mask",
        action="store_true",
        help=(
            "Do not materialize default assistant step_loss_mask=1 on kept SFT rows. "
            "By default, missing/null assistant masks are normalized for slime SFT."
        ),
    )
    return parser.parse_args()


def _build_openai_client(args: argparse.Namespace) -> Any:
    from openai import OpenAI

    if not args.disable_env_proxies:
        return OpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url)

    try:
        import httpx
    except ImportError:
        print(
            "[filter-sft-judge][WARN] httpx is not importable; cannot disable env proxies for judge client.",
            flush=True,
        )
        return OpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url)

    return OpenAI(
        api_key=args.judge_api_key,
        base_url=args.judge_base_url,
        http_client=httpx.Client(proxy=None, trust_env=False),
    )


def _preflight_judge_endpoint(client: Any, args: argparse.Namespace) -> None:
    try:
        health_url = _proxy_health_url_from_base_url(args.judge_base_url)
        if health_url:
            try:
                import httpx

                with httpx.Client(proxy=None, trust_env=not args.disable_env_proxies) as http_client:
                    response = http_client.get(health_url, timeout=10.0)
                    if response.status_code == 200:
                        print(
                            "[filter-sft-judge] proxy health check OK "
                            f"url={health_url}",
                            flush=True,
                        )
                    else:
                        print(
                            "[filter-sft-judge][WARN] proxy health check returned "
                            f"status={response.status_code} url={health_url}",
                            flush=True,
                        )
            except Exception as health_exc:
                print(
                    "[filter-sft-judge][WARN] proxy health check failed "
                    f"url={health_url}: {type(health_exc).__name__}: {health_exc}",
                    flush=True,
                )

        request_kwargs: dict[str, Any] = {
            "model": args.judge_model,
            "messages": [
                {
                    "role": "user",
                    "content": "Reply with exactly: OK",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 4,
            "timeout": 30.0,
        }
        if args.disable_thinking:
            request_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        response = client.chat.completions.create(**request_kwargs)
        content = response.choices[0].message.content or ""
    except Exception as exc:
        raise SystemExit(
            "[filter-sft-judge][FATAL] judge endpoint preflight failed: "
            f"{type(exc).__name__}: {exc}\n"
            f"[filter-sft-judge][FATAL] base_url={args.judge_base_url} model={args.judge_model}\n"
            "[filter-sft-judge][HINT] Start the OpenAI-compatible judge server first, "
            "fix JUDGE_BASE_URL/JUDGE_MODEL, or rerun with SFT_JUDGE_PREFLIGHT=0 if you intentionally want to skip this check."
        ) from exc

    print(
        "[filter-sft-judge] judge endpoint preflight OK "
        f"base_url={args.judge_base_url} model={args.judge_model} "
        f"sample_response={_shorten_text(content, 80)!r}",
        flush=True,
    )


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve(strict=False)
    output_path = Path(args.output).expanduser().resolve(strict=False)
    audit_path = (
        Path(args.audit_output).expanduser().resolve(strict=False)
        if args.audit_output
        else _default_audit_path(output_path)
    )
    summary_path = (
        Path(args.summary_output).expanduser().resolve(strict=False)
        if args.summary_output
        else _default_summary_path(output_path)
    )
    parquet_path = (
        Path(args.parquet_output).expanduser().resolve(strict=False)
        if args.parquet_output
        else None
    )

    if not input_path.is_file():
        raise SystemExit(f"input does not exist: {input_path}")
    if output_path == input_path:
        raise SystemExit("refusing to overwrite input path with --output")
    if parquet_path is not None and parquet_path == input_path:
        raise SystemExit("refusing to overwrite input path with --parquet-output")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    client = None
    if not args.dry_run:
        client = _build_openai_client(args)
        if args.preflight:
            _preflight_judge_endpoint(client, args)
        elif args.disable_env_proxies:
            print(
                "[filter-sft-judge] judge preflight skipped; env proxies disabled for judge client",
                flush=True,
            )

    stats: Counter[str] = Counter()
    score_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()
    request_error_counts: Counter[str] = Counter()
    kept_rows_for_parquet: list[dict[str, Any]] = []
    considered_after_start = 0
    last_judge_error = ""

    started_at = time.time()
    with output_path.open("w", encoding="utf-8") as out_f, audit_path.open("w", encoding="utf-8") as audit_f:
        for input_index, row, load_error in _iter_input_rows(input_path):
            stats["input_rows_seen"] += 1
            if input_index < int(args.start_index):
                stats["input_rows_before_start"] += 1
                continue
            if args.max_samples > 0 and considered_after_start >= int(args.max_samples):
                break
            considered_after_start += 1
            stats["input_rows_considered"] += 1

            if row is None:
                audit_record = {
                    **_base_audit_record(input_path=input_path, input_index=input_index, row=None),
                    "status": "invalid_row",
                    "kept": False,
                    "error": load_error,
                    "timestamp": time.time(),
                }
                _write_jsonl_record(audit_f, audit_record)
                stats["invalid_rows"] += 1
                continue

            audit_base = _base_audit_record(input_path=input_path, input_index=input_index, row=row)
            metadata = _as_dict(row.get("metadata"))
            candidate, candidate_skip_reason = _is_candidate(metadata, args.candidate_correctness_key)
            if not candidate:
                audit_record = {
                    **audit_base,
                    "status": "skipped_not_candidate",
                    "kept": False,
                    "skip_reason": candidate_skip_reason,
                    "timestamp": time.time(),
                }
                _write_jsonl_record(audit_f, audit_record)
                stats["skipped_not_candidate"] += 1
                continue

            messages = _as_list(row.get("messages"))
            if not messages or not all(isinstance(message, dict) for message in messages):
                audit_record = {
                    **audit_base,
                    "status": "invalid_messages",
                    "kept": False,
                    "error": "messages_missing_or_not_list_of_objects",
                    "timestamp": time.time(),
                }
                _write_jsonl_record(audit_f, audit_record)
                stats["invalid_messages"] += 1
                continue

            final_response_text = _last_assistant_content(messages)
            if not final_response_text:
                audit_record = {
                    **audit_base,
                    "status": "invalid_messages",
                    "kept": False,
                    "error": "missing_assistant_response",
                    "timestamp": time.time(),
                }
                _write_jsonl_record(audit_f, audit_record)
                stats["missing_assistant_response"] += 1
                continue

            final_answer = _get_final_answer(metadata, final_response_text)
            terminal_feedback = flatten_message_content(metadata.get("terminal_feedback")).strip()
            choices = metadata.get("choices")
            ground_truth_code, ground_truth_code_source = _get_ground_truth_code(row, metadata)

            stats["candidate_rows"] += 1
            if ground_truth_code:
                stats["gtcode_present_rows"] += 1
            else:
                stats["gtcode_missing_rows"] += 1
            judge_result = (
                _dry_run_judge_result(
                    args,
                    ground_truth_code=ground_truth_code,
                    ground_truth_code_source=ground_truth_code_source,
                )
                if args.dry_run
                else _call_judge(
                    client=client,
                    args=args,
                    messages=messages,
                    final_response_text=final_response_text,
                    final_answer=final_answer,
                    terminal_feedback=terminal_feedback,
                    choices=choices,
                    ground_truth_code=ground_truth_code,
                    ground_truth_code_source=ground_truth_code_source,
                )
            )
            score = judge_result.get("judge_score")
            score_key = "none" if score is None else str(score)
            score_counts[score_key] += 1

            verdict = _judge_verdict(score, int(args.pass_score_min))
            verdict_counts[verdict] += 1
            judge_error = str(judge_result.get("judge_error") or "").strip()
            if judge_error:
                last_judge_error = judge_error
                request_error_type = judge_error.split(":", 1)[0].strip() or "unknown"
                request_error_counts[request_error_type] += 1
                stats["judge_request_errors"] += 1
                if args.fail_fast_on_request_error:
                    audit_record = {
                        **audit_base,
                        **judge_result,
                        "judge_verdict": verdict,
                        "status": "judge_request_error",
                        "kept": False,
                        "pass_score_min": int(args.pass_score_min),
                        "unknown_policy": args.unknown_policy,
                    }
                    _write_jsonl_record(audit_f, audit_record)
                    raise SystemExit(
                        "[filter-sft-judge][FATAL] judge request failed at "
                        f"input_index={input_index}: {_shorten_text(judge_error, 500)}\n"
                        f"[filter-sft-judge][FATAL] base_url={args.judge_base_url} model={args.judge_model}\n"
                        "[filter-sft-judge][HINT] Check that the judge endpoint is running and reachable. "
                        "If you intentionally want failed judge calls to become unknown rows, rerun with "
                        "SFT_JUDGE_FAIL_FAST_ON_REQUEST_ERROR=0."
                    )

            try:
                kept = _decide_keep(
                    score,
                    unknown_policy=args.unknown_policy,
                    pass_score_min=int(args.pass_score_min),
                )
            except RuntimeError as exc:
                audit_record = {
                    **audit_base,
                    **judge_result,
                    "judge_verdict": verdict,
                    "status": "unknown_policy_error",
                    "kept": False,
                    "error": str(exc),
                }
                _write_jsonl_record(audit_f, audit_record)
                raise

            audit_record = {
                **audit_base,
                **judge_result,
                "judge_verdict": verdict,
                "status": "kept" if kept else "dropped",
                "kept": kept,
                "pass_score_min": int(args.pass_score_min),
                "unknown_policy": args.unknown_policy,
            }
            _write_jsonl_record(audit_f, audit_record)

            if kept:
                kept_row = row
                if not args.no_normalize_step_loss_mask:
                    kept_row, norm_stats = _normalize_step_loss_masks_for_sft(kept_row)
                    for norm_key, norm_value in norm_stats.items():
                        stats[f"step_loss_mask_{norm_key}"] += int(norm_value)
                if not args.no_append_judge_metadata:
                    kept_row = _append_judge_metadata(kept_row, audit_record, args)
                _write_jsonl_record(out_f, kept_row)
                stats["kept_rows"] += 1
                if parquet_path is not None:
                    kept_rows_for_parquet.append(kept_row)
            else:
                if score is None:
                    stats["dropped_unknown"] += 1
                elif score < int(args.pass_score_min):
                    stats["dropped_by_judge"] += 1
                else:
                    stats["dropped_other"] += 1

            if args.progress_every > 0 and stats["input_rows_considered"] % int(args.progress_every) == 0:
                print(
                    "[filter-sft-judge] "
                    f"considered={stats['input_rows_considered']} "
                    f"candidates={stats['candidate_rows']} "
                    f"kept={stats['kept_rows']} "
                    f"dropped={stats['dropped_by_judge'] + stats['dropped_unknown']} "
                    f"unknown={stats['dropped_unknown']} "
                    f"judge_errors={stats['judge_request_errors']} "
                    f"scores={_counter_summary(score_counts)} "
                    f"verdicts={_counter_summary(verdict_counts)}"
                    + (f" last_error={_shorten_text(last_judge_error)}" if last_judge_error else ""),
                    flush=True,
                )

    if parquet_path is not None:
        _write_parquet(parquet_path, kept_rows_for_parquet)

    elapsed = time.time() - started_at
    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "parquet_output": str(parquet_path) if parquet_path is not None else None,
        "audit_output": str(audit_path),
        "summary_output": str(summary_path),
        "judge_model": args.judge_model,
        "judge_base_url": args.judge_base_url,
        "judge_temperature": float(args.judge_temperature),
        "max_tokens": int(args.max_tokens),
        "judge_full_history": bool(args.judge_full_history),
        "judge_max_history_turns": int(args.max_history_turns),
        "judge_include_gtcode": bool(args.judge_include_gtcode),
        "candidate_correctness_key": args.candidate_correctness_key,
        "pass_score_min": int(args.pass_score_min),
        "unknown_policy": args.unknown_policy,
        "dry_run": bool(args.dry_run),
        "disable_thinking": bool(args.disable_thinking),
        "normalize_step_loss_mask": not bool(args.no_normalize_step_loss_mask),
        "start_index": int(args.start_index),
        "max_samples": int(args.max_samples),
        "elapsed_seconds": elapsed,
        "stats": dict(stats),
        "judge_score_counts": dict(score_counts),
        "judge_verdict_counts": dict(verdict_counts),
        "judge_request_error_counts": dict(request_error_counts),
        "last_judge_error": last_judge_error,
    }
    _write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
