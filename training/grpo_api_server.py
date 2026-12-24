"""GRPO + distillation combined API server with session-based deferred PRM evaluation.

Combines standard GRPO reinforcement learning (environment reward) with
self-distillation (teacher logprobs from hint-augmented context).

Reward logic:
  - If the model fails the intermediate answer-format retry check:
    - Use a fixed retry-format penalty (default -1).
  - Otherwise -> Wait for session_done.
    - For training runs, the episode-level final reward is first corrected by the
      groundedness judge, then normalized within same-question groups
      (default group size = 4) before being combined with per-step PRM scores.
    - Deterministic verified progress/dataflow steps skip PRM and receive direct process reward.
    - Residual non-format-error non-terminal steps run custom PRM, which gives: 1, 0, or -1.
    - Total step reward uses the configured reward mode:
      additive or direction-locked smooth.
    - The terminal answer turn itself skips PRM and distillation; it only receives the episode final reward.
    - If the answer was externally graded correct, an episode-level groundedness judge can still flip
      the final reward to a negative value when the answer appears guessed rather than supported.
  - If the final turn still fails the required answer format:
    - Use a fixed final-format penalty (default -2).
  - All valid turns within a session are grouped by `group_id` (question_id)
    so SLIME computes normalized GRPO advantages properly across multiple rollouts.

Self-distillation:
  - Every non-terminal turn can trigger distillation hint extraction + teacher logprobs computation.
  - Both signals (RL reward + teacher logprobs) feed into combined advantage.
"""

import ast
import asyncio
import collections
import copy
import fnmatch
import json
import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

import torch
from gt_dataflow_utils import (
    compute_gt_dataflow_progress_annotations_by_turn as _shared_compute_gt_dataflow_progress_annotations_by_turn,
    extract_gt_dataflow_steps as _shared_extract_gt_dataflow_steps,
)
from judge_prompt_utils import build_episode_groundedness_prompt as _shared_build_episode_groundedness_prompt
from api_server_base import (
    APIServerBase,
    _CYAN,
    _RESET,
    _append_hint_to_messages,
    _flatten_message_content,
    _normalize_messages_for_template,
    generate,  # noqa: F401
    reward_func,  # noqa: F401
)
from slime.utils.types import Sample

logger = logging.getLogger(__name__)

__all__ = ["GrpoAPIServer", "generate", "reward_func"]

_ASSISTANT_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG_IN_CODE_RE = re.compile(r"<\s*/?\s*answer\s*>", re.IGNORECASE)
_OBSERVATION_IN_CODE_RE = re.compile(r"\bobservation\b", re.IGNORECASE)
_FORBIDDEN_CODEBLOCK_HINT = "**Never output the answer tag or Observation within code blocks!!!**"
_EARTH_AGENT_DOC_TOOL_RE = re.compile(
    r"earth_agent\.doc\(\s*.*?,\s*(['\"])([^'\"]+)\1",
    re.DOTALL,
)
_EARTH_AGENT_CALL_TOOL_RE = re.compile(
    r"earth_agent\.call\(\s*.*?,\s*(['\"])([^'\"]+)\1",
    re.DOTALL,
)
_EARTH_AGENT_FILELIST_RE = re.compile(r"earth_agent\.filelist\(\s*", re.IGNORECASE)
_EARTH_AGENT_SKILL_RE = re.compile(r"earth_agent\.skill\(\s*", re.IGNORECASE)
_EARTH_AGENT_TOOLS_RE = re.compile(r"earth_agent\.tools\(\s*", re.IGNORECASE)
_EARTH_AGENT_SKILL_KIT_RE = re.compile(
    r"earth_agent\.skill\(\s*(['\"])([^'\"]+)\1",
    re.DOTALL,
)
_TRUE_ENV_VALUES = {"1", "true", "yes", "on"}
_EARTH_AGENT_TOOLS_KIT_RE = re.compile(
    r"earth_agent\.tools\(\s*(['\"])([^'\"]+)\1",
    re.DOTALL,
)
_GT_DATAFLOW_OUTPUT_ARG_NAMES = {"output_path", "output_paths", "output_path_list", "save_name", "save_path"}
_FILE_PATH_EXTENSIONS = (
    ".tif",
    ".tiff",
    ".vrt",
    ".img",
    ".nc",
    ".csv",
    ".json",
    ".txt",
    ".npy",
    ".npz",
    ".shp",
    ".geojson",
    ".gpkg",
    ".xml",
    ".dat",
    ".bin",
)
_FILE_PATH_VAR_MARKERS = ("path", "paths", "file", "files", "raster", "image", "images", "tif", "tiff", "vrt", "mask")
_VALID_REWARD_MODES = {"additive", "direction_locked_smooth"}
_NO_OUTPUT_MARKERS = {"(无输出)", "(no output)", "no output"}
_PROGRESS_FAILURE_MARKERS = (
    "traceback",
    "[error]",
    "error:",
    "exception",
    "runtimeerror",
    "valueerror",
    "typeerror",
    "keyerror",
    "indexerror",
    "attributeerror",
    "permissionerror",
    "filenotfounderror",
    "modulenotfounderror",
    "failed",
    "错误",
    "失败",
)
_QUOTED_PATH_RE = re.compile(
    r"""['"]([^'"]*(?:[\\/][^'"]+|[^'"]+\.(?:tif|tiff|vrt|img|nc|csv|json|txt|npy|npz|shp|geojson|gpkg|xml|dat|bin)))['"]""",
    re.IGNORECASE,
)
_BARE_PATH_RE = re.compile(
    r"""(?P<path>(?:[A-Za-z]:[\\/]|/|\./|\.\./)[^\s,\]\)"']+|[^\s,\]\)"']+\.(?:tif|tiff|vrt|img|nc|csv|json|txt|npy|npz|shp|geojson|gpkg|xml|dat|bin))""",
    re.IGNORECASE,
)


def _detect_execution_error(text: str) -> bool:
    """Best-effort raw marker detection for audit/debug only."""
    if not text:
        return False
    if "[Error]" in text or ("Traceback" in text and "[stderr]" in text):
        return True
    return False


def _detect_retry_format_error(text: str) -> bool:
    if not text:
        return False
    return "[FORMAT_ERROR_RETRY]" in text


def _detect_missing_action_retry(text: str) -> bool:
    if not _detect_retry_format_error(text):
        return False
    normalized = str(text).lower()
    missing_action_markers = (
        "did not contain a valid next action",
        "neither executable code nor a final answer was available",
        "neither a python code block nor a standalone final answer",
    )
    return any(marker in normalized for marker in missing_action_markers)


def _detect_premature_final_answer_retry(text: str) -> bool:
    if not _detect_retry_format_error(text):
        return False
    normalized = str(text).lower()
    premature_markers = (
        "tried to finish with a final answer too early",
        "successful earth_agent.call executions=",
        "successful code executions=",
        "premature_final_answer",
    )
    return any(marker in normalized for marker in premature_markers)


def _detect_premature_final_answer_episode(session_meta: dict[str, Any] | None) -> bool:
    if not isinstance(session_meta, dict):
        return False
    answer_source = str(session_meta.get("answer_source", "") or "").strip().lower()
    if answer_source == "forced_failure_premature_final_answer":
        return True
    terminal_feedback = str(session_meta.get("terminal_feedback", "") or "").lower()
    return (
        "tried to finish with a final answer too early" in terminal_feedback
        or "successful earth_agent.call executions=" in terminal_feedback
        or "successful code executions=" in terminal_feedback
    )


def _detect_final_format_error(text: str) -> bool:
    if not text:
        return False
    return "[FORMAT_ERROR_FINAL]" in text


def _detect_forbidden_codeblock_output(response_text: str) -> str | None:
    if not response_text:
        return None

    for block in _ASSISTANT_CODE_BLOCK_RE.findall(response_text):
        if _ANSWER_TAG_IN_CODE_RE.search(block):
            return "answer_tag_in_code_block"
        if _OBSERVATION_IN_CODE_RE.search(block):
            return "observation_in_code_block"
    return None


def _extract_task_and_history(messages: list[dict[str, Any]]) -> tuple[str, str]:
    non_system_messages: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "system":
            continue
        content = _flatten_message_content(msg.get("content")).strip()
        if not content:
            continue
        non_system_messages.append(
            {
                "role": str(msg.get("role", "unknown")),
                "content": content,
            }
        )

    if not non_system_messages:
        return "(missing task statement)", "(no prior interaction history)"

    task_text = non_system_messages[0]["content"]
    history_messages = non_system_messages[1:]
    if not history_messages:
        return task_text, "(no prior interaction history beyond the task statement)"

    history_text = "\n\n".join(
        f"[{msg['role'].upper()}]\n{msg['content']}"
        for msg in history_messages
    )
    return task_text, history_text


def _normalize_reference_plan_payload(raw: object) -> object | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        return text or None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return raw if math.isfinite(raw) else None
    if isinstance(raw, tuple):
        raw = list(raw)
    if isinstance(raw, list):
        items = [
            item
            for item in (_normalize_reference_plan_payload(item) for item in raw)
            if item is not None
        ]
        return items or None
    if isinstance(raw, dict):
        payload = {
            str(key): value
            for key, value in (
                (key, _normalize_reference_plan_payload(value))
                for key, value in raw.items()
            )
            if value is not None
        }
        return payload or None
    text = str(raw).strip()
    return text or None


def _format_reference_plan_text(reference_plan: object) -> str:
    payload = _normalize_reference_plan_payload(reference_plan)
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _format_reference_plan_section(reference_plan: object) -> str:
    plan_text = _format_reference_plan_text(reference_plan)
    if not plan_text:
        return ""
    return (
        "## Reference Plan From Dataset\n"
        "This plan is loaded from the dataset as process guidance for judging local progress. "
        "Use it as context, but do not treat it as a guaranteed final answer and do not leak hidden answers.\n"
        f"{plan_text}\n\n"
    )


def _augment_hint_with_reference_plan(hint_text: str, reference_plan: object) -> str:
    plan_text = _format_reference_plan_text(reference_plan)
    hint_text = str(hint_text or "").strip()
    if not plan_text:
        return hint_text
    return (
        f"{hint_text}\n\n"
        "[Reference plan from dataset for teacher context]\n"
        "Use this as task-process guidance when evaluating the assistant response; do not reveal hidden final answers.\n"
        f"{plan_text}"
    ).strip()


def _build_future_trajectory_context(
    pending: dict[int, dict[str, Any]],
    *,
    current_turn_num: int,
) -> str:
    future_turns = [turn_num for turn_num in sorted(pending.keys()) if turn_num > current_turn_num]
    if not future_turns:
        return "(no future trajectory after this step)"

    chunks: list[str] = []
    for turn_num in future_turns:
        turn_data = pending[turn_num]
        response_text = str(turn_data.get("response_text", "") or "").strip()
        next_state_text = str(turn_data.get("_next_state_text", "") or "").strip()
        next_state_role = str(turn_data.get("_next_state_role", "user") or "user")
        chunk = [f"[TURN {turn_num}]"]
        if response_text:
            chunk.append(f"[ASSISTANT]\n{response_text}")
        if next_state_text:
            chunk.append(f"[NEXT_STATE role={next_state_role}]\n{next_state_text}")
        chunks.append("\n".join(chunk))
    return "\n\n".join(chunks)


def _detect_response_length_truncation(turn_data: dict[str, Any]) -> bool:
    return str(turn_data.get("response_finish_reason", "") or "").strip().lower() == "length"


def _detect_prompt_truncation(turn_data: dict[str, Any]) -> bool:
    prompt_truncation = turn_data.get("prompt_truncation")
    return bool(isinstance(prompt_truncation, dict) and prompt_truncation.get("truncated"))


def _build_custom_prm_prompt(
    messages: list[dict[str, Any]],
    response_text: str,
    next_state_text: str,
    final_reward: float,
    future_context_text: str,
    reference_plan: object = None,
) -> list[dict]:
    task_text, history_text = _extract_task_and_history(messages)
    reference_plan_section = _format_reference_plan_section(reference_plan)
    outcome_str = "Correct" if final_reward > 0.0 else "Wrong"
    scoring_rules = (
        "The final outcome is REFERENCE ONLY, not the primary criterion.\n"
        "Primary criterion: did the CURRENT step locally provide valid information or push the task forward?\n"
        "The final outcome is REFERENCE ONLY, not the primary criterion.\n"
        "Primary criterion: did the CURRENT step locally provide valid information or push the task forward?\n"
        "- Output \\boxed{1} if the step provides useful information or makes correct progress. Examples: successfully retrieving files, correctly obtaining required tool descriptions, or properly grouping/pairing files for processing.\n"
        "- Output \\boxed{-1} if the step is logically wrong, harmful, or failed. Examples: returning error messages, failing to process files correctly, or providing only error info without progress.\n"
        "- Output \\boxed{0} if the step is uncertain (if you are unsure, output 0), mixed, redundant (e.g., re-retrieving already known file/tool details), or irrelevant.\n"
        "- You may output \\boxed{1}, \\boxed{0}, or \\boxed{-1} regardless of the final task outcome."        
    )

    system = (
        "You are evaluating one specific step in an agent trajectory.\n"
        "You will be given the task, the prior interaction history, the current step to judge, "
        "the immediate feedback after that step, the future trajectory after that step, and the final task outcome as REFERENCE ONLY.\n"
        "The main judgment criterion is the CURRENT step's local helpfulness to the overall task.\n"
        "You may use the future trajectory as delayed feedback to understand the downstream impact of the current step, "
        "but you must still judge the CURRENT step itself rather than grading the whole episode.\n"
        "Do not treat the mere presence of an error marker as an automatic -1. Judge the full content and whether the step still provides useful task progress.\n\n"
        f"{scoring_rules}\n\n"
        "Output format rules (strict):\n"
        "- First write a short rationale in 1-3 sentences.\n"
        "- On the FINAL line, output exactly one boxed score token: \\boxed{1}, \\boxed{0}, or \\boxed{-1}.\n"
        "- Do not output more than one boxed token.\n"
        "- Do not add any text after the final boxed token.\n\n"
        "Example output:\n"
        "The step computed a useful intermediate result and clearly advanced the task.\n"
        "\\boxed{1}"
    )
    user = (
        f"## Task\n{task_text}\n\n"
        f"{reference_plan_section}"
        f"## Prior Interaction History\n{history_text}\n\n"
        f"## Current Step Response To Judge\n{response_text}\n\n"
        f"## Immediate Feedback After This Step\n{next_state_text}\n\n"
        f"## Future Trajectory After This Step\n{future_context_text}\n\n"
        f"## Final Outcome Reference\n{outcome_str}\n\n"
        "Follow the format strictly: short rationale first, then exactly one final boxed score token on the last line."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_hint_judge_messages_with_history(
    messages: list[dict[str, Any]],
    response_text: str,
    next_state_text: str,
    next_state_role: str,
    reference_plan: object = None,
) -> list[dict]:
    task_text, history_text = _extract_task_and_history(messages)
    reference_plan_section = _format_reference_plan_section(reference_plan)
    system = (
        "You are a hindsight hint extractor for one agent step.\n"
        "You will be given the task, prior interaction history, the current step response, "
        "and the immediate feedback after that step.\n"
        "You do NOT know the final task outcome and must not assume it.\n"
        "Use the history only for context and disambiguation. Focus on whether the immediate feedback "
        "reveals actionable hindsight that could improve the CURRENT step.\n\n"
        "Output format rules (strict):\n"
        "- If the decision is positive, output EXACTLY in this structure:\n"
        "  [HINT_START]\n"
        "  <1-3 sentence concise, actionable hint>\n"
        "  [HINT_END]\n"
        "  \\boxed{1}\n"
        "- If the decision is negative, output ONLY: \\boxed{-1}\n"
        "- Do not output any extra rationale, explanation, or additional boxed token.\n"
        "- Do not leak the final answer. The hint should improve the step, not solve the whole task directly.\n\n"
        "Example positive output:\n"
        "[HINT_START]\n"
        "Use the file naming pattern to verify that all required files were included before aggregating results. Print the intermediate counts to catch missing files early.\n"
        "[HINT_END]\n"
        "\\boxed{1}"
    )
    user = (
        f"## Task\n{task_text}\n\n"
        f"{reference_plan_section}"
        f"## Prior Interaction History\n{history_text}\n\n"
        f"## Current Step Response\n{response_text}\n\n"
        f"## Immediate Feedback After This Step [role: {next_state_role}]\n{next_state_text}\n\n"
        "Now decide whether the immediate feedback reveals useful hindsight for improving the current step, and follow the required format exactly."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_episode_groundedness_prompt(
    messages: list[dict[str, Any]],
    final_response_text: str,
    final_answer: str,
    terminal_feedback: str,
    choices: object = None,
    max_history_turns: int = 6,
) -> list[dict]:
    return _shared_build_episode_groundedness_prompt(
        messages=messages,
        final_response_text=final_response_text,
        final_answer=final_answer,
        terminal_feedback=terminal_feedback,
        choices=choices,
        max_history_turns=max_history_turns,
    )


def _select_best_hint(votes: list[dict[str, Any]]) -> dict[str, Any] | None:
    good = [
        vote for vote in votes
        if vote.get("score") == 1 and isinstance(vote.get("hint"), str) and len(vote["hint"].strip()) > 10
    ]
    if not good:
        return None
    return max(good, key=lambda vote: len(vote["hint"].strip()))


def _majority_vote(scores: list[int | None], *, tie_value: float = 0.0) -> float | None:
    valid = [int(score) for score in scores if score is not None]
    if not valid:
        return None
    counter = collections.Counter(valid)
    top_count = counter.most_common(1)[0][1]
    winners = [score for score, count in counter.items() if count == top_count]
    if len(winners) > 1:
        return tie_value
    return float(winners[0])


def _normalize_plan_tools(raw: object) -> list[str]:
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for item in raw:
        tool_name = str(item).strip()
        if not tool_name or tool_name in seen:
            continue
        seen.add(tool_name)
        ordered.append(tool_name)
    return ordered


def _normalize_progress_plan_tools(raw: object) -> list[str]:
    return [tool_name for tool_name in _normalize_plan_tools(raw) if tool_name != "get_filelist"]


def _normalize_toolkit_mapping(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    mapping: dict[str, str] = {}
    for tool_name, kit_name in raw.items():
        normalized_tool_name = str(tool_name or "").strip()
        normalized_kit_name = str(kit_name or "").strip()
        if not normalized_tool_name or not normalized_kit_name:
            continue
        mapping[normalized_tool_name] = normalized_kit_name
    return mapping


def _extract_plan_tool_interactions(response_text: str) -> dict[str, set[str]]:
    doc_tools = {match[1].strip() for match in _EARTH_AGENT_DOC_TOOL_RE.findall(response_text or "") if match[1].strip()}
    call_tools = {match[1].strip() for match in _EARTH_AGENT_CALL_TOOL_RE.findall(response_text or "") if match[1].strip()}
    skill_kits = {match[1].strip() for match in _EARTH_AGENT_SKILL_KIT_RE.findall(response_text or "") if match[1].strip()}
    tools_kits = {match[1].strip() for match in _EARTH_AGENT_TOOLS_KIT_RE.findall(response_text or "") if match[1].strip()}
    if _EARTH_AGENT_FILELIST_RE.search(response_text or ""):
        call_tools.add("get_filelist")
    return {
        "doc_tools": doc_tools,
        "call_tools": call_tools,
        "skill_kits": skill_kits,
        "tools_kits": tools_kits,
    }


def _has_verified_progress_success(events: list[str]) -> bool:
    return any(
        event.startswith("dataflow_reward:") or event.startswith("ordered_progress_reward:")
        for event in events
    )


def _has_verified_progress_failure(events: list[str]) -> bool:
    return any(
        event.startswith("dataflow_out_of_order:")
        or event.startswith("dataflow_skipped:")
        or event.startswith("ordered_progress_out_of_order:")
        or event.startswith("ordered_progress_skipped:")
        for event in events
    )


def _has_verified_negative_event(events: list[str]) -> bool:
    return any(
        _has_verified_progress_failure([event])
        or event.startswith("dataflow_exec_error_bonus_discount:")
        or event.endswith(":wrong_observe")
        or event.endswith(":repeat_invalid")
        for event in events
    )


def _normalize_verified_positive_event_key(event: str) -> str | None:
    text = str(event or "").strip()
    if not text:
        return None
    if text == "verified_filelist:first_success":
        return text
    if text.startswith("verified_skill:") and text.endswith(":first_success"):
        return text
    if text.startswith("verified_tools:") and text.endswith(":first_success"):
        return text
    if text.startswith("verified_plan_doc:") and text.endswith(":first_success"):
        return text
    if text.startswith("ordered_progress_reward:"):
        parts = text.split(":")
        if len(parts) >= 2 and parts[1].strip():
            return f"ordered_progress_reward:{parts[1].strip()}"
        return text
    if text.startswith("dataflow_reward:"):
        return text
    return None


def _compute_verified_group_rarity_scale(
    *,
    hit_count: int,
    group_size: int,
    floor: float = 0.0,
    mode: str = "shared_budget",
    power: float = 1.0,
) -> float:
    if group_size <= 1:
        return 1.0
    bounded_hit_count = max(1, min(int(hit_count), int(group_size)))
    normalized_mode = str(mode or "shared_budget").strip().lower()
    if normalized_mode in {"shared_budget", "shared", "inverse_count", "inverse"}:
        scale = float(bounded_hit_count) ** (-max(0.0, float(power)))
    elif normalized_mode in {"linear_rarity", "rarity", "old"}:
        scale = float(group_size - bounded_hit_count) / float(group_size - 1)
    else:
        scale = 1.0 / float(bounded_hit_count)
    scale = max(float(floor), scale)
    return max(0.0, min(1.0, scale))


def _extract_python_code_blocks(response_text: str) -> list[str]:
    return [block for block in _ASSISTANT_CODE_BLOCK_RE.findall(response_text or "") if block.strip()]


def _extract_assigned_names_from_target(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names.update(_extract_assigned_names_from_target(elt))
        return names
    if isinstance(target, ast.Starred):
        return _extract_assigned_names_from_target(target.value)
    return set()


def _extract_name_ids(node: ast.AST) -> set[str]:
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and child.id != "earth_agent"
    }


def _is_numeric_scalar(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _expr_has_numeric_signal(node: ast.AST, numeric_var_names: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and _is_numeric_scalar(child.value):
            return True
        if isinstance(child, ast.Name) and child.id in numeric_var_names:
            return True
    return False


def _extract_string_literals(node: ast.AST) -> set[str]:
    literals: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            text = child.value.strip()
            if text:
                literals.add(text)
    return literals


def _string_template_from_ast(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return str(node.value)
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                parts.append("*")
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _string_template_from_ast(node.left)
        right = _string_template_from_ast(node.right)
        if left is None or right is None:
            return None
        return left + right
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        base = _string_template_from_ast(node.func.value)
        if base is None:
            return None
        return re.sub(r"\{[^{}]*\}", "*", base)
    return None


def _extract_pathlike_string_templates(node: ast.AST) -> set[str]:
    templates: set[str] = set()
    for child in ast.walk(node):
        template = _string_template_from_ast(child)
        if template:
            cleaned = template.strip()
            if cleaned:
                templates.add(cleaned)
    return templates


def _extract_tool_name_from_call(node: ast.Call) -> str | None:
    func = node.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "call"
        and isinstance(func.value, ast.Name)
        and func.value.id == "earth_agent"
    ):
        return None

    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
        tool_name = node.args[1].value.strip()
        return tool_name or None

    for keyword in node.keywords:
        if keyword.arg == "tool_name" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            tool_name = keyword.value.value.strip()
            return tool_name or None
    return None


def _extract_assigned_names_for_call(node: ast.Call, parent_map: dict[ast.AST, ast.AST]) -> set[str]:
    current: ast.AST = node
    while current in parent_map:
        current = parent_map[current]
        if isinstance(current, ast.Assign):
            names: set[str] = set()
            for target in current.targets:
                names.update(_extract_assigned_names_from_target(target))
            return names
        if isinstance(current, ast.AnnAssign):
            return _extract_assigned_names_from_target(current.target)
        if isinstance(current, ast.NamedExpr):
            return _extract_assigned_names_from_target(current.target)
        if isinstance(current, ast.Expr):
            break
    return set()


def _extract_earth_agent_call_events(response_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    event_index = 0

    class _Collector(ast.NodeVisitor):
        def __init__(self) -> None:
            self.parent_map: dict[ast.AST, ast.AST] = {}

        def generic_visit(self, node: ast.AST):
            for child in ast.iter_child_nodes(node):
                self.parent_map[child] = node
                self.visit(child)

        def visit_Call(self, node: ast.Call):
            nonlocal event_index
            tool_name = _extract_tool_name_from_call(node)
            if tool_name:
                arg_nodes = list(node.args[2:])
                kw_value_nodes = [kw.value for kw in node.keywords if kw.arg not in {"kit", "tool_name"}]
                used_names: set[str] = set()
                string_literals: set[str] = set()
                for arg_node in arg_nodes:
                    used_names.update(_extract_name_ids(arg_node))
                    string_literals.update(_extract_string_literals(arg_node))
                for value_node in kw_value_nodes:
                    used_names.update(_extract_name_ids(value_node))
                    string_literals.update(_extract_string_literals(value_node))

                events.append(
                    {
                        "event_index": event_index,
                        "tool_name": tool_name,
                        "assigned_names": _extract_assigned_names_for_call(node, self.parent_map),
                        "used_names": used_names,
                        "string_literals": string_literals,
                        "lineno": int(getattr(node, "lineno", 0) or 0),
                        "col_offset": int(getattr(node, "col_offset", 0) or 0),
                    }
                )
                event_index += 1

            self.generic_visit(node)

    for block_index, code in enumerate(_extract_python_code_blocks(response_text)):
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        start_len = len(events)
        collector = _Collector()
        collector.visit(tree)
        for event in events[start_len:]:
            event["block_index"] = block_index

    events.sort(
        key=lambda item: (
            int(item.get("block_index", 0)),
            int(item.get("lineno", 0)),
            int(item.get("col_offset", 0)),
            int(item.get("event_index", 0)),
        )
    )
    return events


def _looks_like_file_path_literal(value: str) -> bool:
    normalized = str(value or "").strip().strip("\"'")
    if not normalized:
        return False
    if any(marker in normalized for marker in ("{", "}", "*")):
        return False
    lowered = normalized.lower()
    if lowered in _FILE_PATH_EXTENSIONS:
        return False
    return lowered.endswith(_FILE_PATH_EXTENSIONS)


def _looks_like_file_path_template(value: str) -> bool:
    normalized = str(value or "").strip().strip("\"'")
    if not normalized or "*" not in normalized:
        return False
    return normalized.lower().endswith(_FILE_PATH_EXTENSIONS)


def _looks_like_file_var_name(name: str) -> bool:
    lowered = str(name or "").strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in _FILE_PATH_VAR_MARKERS)


def _extract_call_name_from_ast(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return "<call>"


def _extract_statement_target_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        names: set[str] = set()
        for target in stmt.targets:
            names.update(_extract_assigned_names_from_target(target))
        return names
    if isinstance(stmt, ast.AnnAssign):
        return _extract_assigned_names_from_target(stmt.target)
    return set()


def _iter_ordered_statements(statements: list[ast.stmt]):
    for stmt in statements:
        yield stmt
        nested_blocks: list[list[ast.stmt]] = []
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            nested_blocks.extend([stmt.body, stmt.orelse])
        elif isinstance(stmt, ast.If):
            nested_blocks.extend([stmt.body, stmt.orelse])
        elif isinstance(stmt, ast.Try):
            nested_blocks.extend([stmt.body, stmt.orelse, stmt.finalbody])
            nested_blocks.extend(handler.body for handler in stmt.handlers)
        elif isinstance(stmt, ast.FunctionDef):
            nested_blocks.append(stmt.body)
        for block in nested_blocks:
            yield from _iter_ordered_statements(block)


def _dataflow_family_key(value: str) -> str:
    return _path_basename_key(value)


def _ordered_unique(values) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        ordered.append(cleaned)
    return ordered


def _normalize_family_key(value: str) -> str:
    return str(value or "").strip().lower()


def _family_key_matches(expected: str, candidate: str) -> bool:
    normalized_expected = _normalize_family_key(expected)
    normalized_candidate = _normalize_family_key(candidate)
    if not normalized_expected or not normalized_candidate:
        return False
    if normalized_expected == normalized_candidate:
        return True
    if normalized_expected.startswith("glob:"):
        return fnmatch.fnmatch(normalized_candidate, normalized_expected.split(":", 1)[1])
    if normalized_candidate.startswith("glob:"):
        return fnmatch.fnmatch(normalized_expected, normalized_candidate.split(":", 1)[1])
    return False


def _family_keys_covered(expected_values, observed_values) -> bool:
    observed = [_normalize_family_key(item) for item in observed_values if _normalize_family_key(item)]
    if not observed:
        return False
    for expected in expected_values:
        normalized_expected = _normalize_family_key(expected)
        if not normalized_expected:
            continue
        if not any(_family_key_matches(normalized_expected, candidate) for candidate in observed):
            return False
    return True


def _literal_file_family_keys(value: ast.AST) -> list[str]:
    return _ordered_unique(
        _dataflow_family_key(item)
        for item in _extract_string_literals(value)
        if _looks_like_file_path_literal(item)
    )


def _template_file_family_keys(value: ast.AST) -> list[str]:
    return _ordered_unique(
        f"glob:{_dataflow_family_key(item)}"
        for item in _extract_pathlike_string_templates(value)
        if _looks_like_file_path_template(item)
    )


def _expr_file_family_keys(value: ast.AST, var_families: dict[str, set[str]]) -> list[str]:
    keys: list[str] = []
    keys.extend(_literal_file_family_keys(value))
    keys.extend(_template_file_family_keys(value))
    for name in sorted(_extract_name_ids(value)):
        keys.extend(sorted(var_families.get(name, set())))
    return _ordered_unique(keys)


def _assign_var_families(
    target_names: set[str],
    families: list[str],
    var_families: dict[str, set[str]],
) -> None:
    if not target_names or not families:
        return
    family_set = set(families)
    for name in target_names:
        var_families.setdefault(name, set()).update(family_set)


def _file_family_args_for_call(
    node: ast.Call,
    var_families: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positional: list[dict[str, Any]] = []
    keywords: list[dict[str, Any]] = []
    for index, arg in enumerate(node.args):
        families = _expr_file_family_keys(arg, var_families)
        if families:
            positional.append(
                {
                    "arg_index": index,
                    "arg_name": None,
                    "family_keys": families,
                }
            )
    for keyword in node.keywords:
        families = _expr_file_family_keys(keyword.value, var_families)
        if families:
            keywords.append(
                {
                    "arg_index": None,
                    "arg_name": keyword.arg,
                    "family_keys": families,
                }
            )
    return positional, keywords


def _split_call_input_output_families(
    node: ast.Call,
    target_names: set[str],
    var_families: dict[str, set[str]],
) -> tuple[list[str], list[str]]:
    positional, keywords = _file_family_args_for_call(node, var_families)
    output_family_keys: list[str] = []
    input_family_keys: list[str] = []

    for item in keywords:
        if item.get("arg_name") in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
            output_family_keys.extend(item["family_keys"])
        else:
            input_family_keys.extend(item["family_keys"])

    positional_inputs = list(positional)
    if target_names and not output_family_keys and positional and len(node.args) >= 2:
        output_item = positional[-1]
        output_family_keys.extend(output_item["family_keys"])
        positional_inputs = positional[:-1]

    for item in positional_inputs:
        input_family_keys.extend(item["family_keys"])

    if target_names and not output_family_keys:
        for name in sorted(target_names):
            if _looks_like_file_var_name(name):
                output_family_keys.append(f"var:{name.lower()}")

    return _ordered_unique(input_family_keys), _ordered_unique(output_family_keys)


def _call_has_numeric_non_output_inputs(node: ast.Call, numeric_var_names: set[str]) -> bool:
    for arg in node.args:
        if _expr_has_numeric_signal(arg, numeric_var_names):
            return True
    for keyword in node.keywords:
        if keyword.arg in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
            continue
        if _expr_has_numeric_signal(keyword.value, numeric_var_names):
            return True
    return False


def _extract_gt_dataflow_steps(
    gt_code: str,
    *,
    plan_tools: object = None,
    toolkit: object = None,
    pre_computed_steps: object = None,
) -> list[dict[str, Any]]:
    return _shared_extract_gt_dataflow_steps(
        gt_code,
        plan_tools=plan_tools,
        toolkit=toolkit,
        pre_computed_steps=pre_computed_steps,
    )


def _classify_turn_action_category(
    response_text: str,
    *,
    is_terminal_feedback_turn: bool,
) -> str:
    text = str(response_text or "")
    if is_terminal_feedback_turn:
        return "earth_final_answer"
    if _extract_earth_agent_call_events(text):
        return "earth_call"
    if _EARTH_AGENT_FILELIST_RE.search(text):
        return "earth_filelist"
    if _EARTH_AGENT_DOC_TOOL_RE.search(text) or _EARTH_AGENT_SKILL_RE.search(text) or _EARTH_AGENT_TOOLS_RE.search(text):
        return "earth_observe"
    if _extract_python_code_blocks(text):
        return "non_earth_code"
    if text.strip():
        return "non_earth_text"
    return "empty_response"


def _extract_observation_payload(text: str) -> str:
    payload = str(text or "")
    prefix = "Code execution output:\n"
    if payload.startswith(prefix):
        payload = payload[len(prefix):]
    return payload.strip()


def _looks_like_nonempty_success_output(text: str) -> bool:
    payload = _extract_observation_payload(text)
    if not payload:
        return False
    if payload.strip().lower() in _NO_OUTPUT_MARKERS:
        return False
    if payload.strip() in {"[]", "{}", "()", "None", "null"}:
        return False
    lowered = payload.lower()
    return not any(marker in lowered for marker in _PROGRESS_FAILURE_MARKERS)


def _normalize_pathlike_token(value: str) -> str:
    normalized = str(value or "").strip().strip("\"'")
    return normalized.rstrip(",;")


def _extract_observed_output_paths(text: str) -> list[str]:
    payload = _extract_observation_payload(text)
    if not payload:
        return []

    candidates: list[str] = []
    for match in _QUOTED_PATH_RE.findall(payload):
        normalized = _normalize_pathlike_token(match)
        if normalized:
            candidates.append(normalized)
    for match in _BARE_PATH_RE.finditer(payload):
        normalized = _normalize_pathlike_token(match.group("path"))
        if normalized:
            candidates.append(normalized)

    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        ordered.append(candidate)
    return ordered


def _path_key(value: str) -> str:
    return _normalize_pathlike_token(value).replace("\\", "/").lower()


def _path_basename_key(value: str) -> str:
    normalized = _path_key(value)
    return normalized.rsplit("/", 1)[-1]


def _string_literals_reference_paths(string_literals: set[str], candidate_paths: set[str]) -> bool:
    if not string_literals or not candidate_paths:
        return False

    normalized_literals = {_normalize_pathlike_token(item) for item in string_literals if _normalize_pathlike_token(item)}
    normalized_candidates = {_normalize_pathlike_token(item) for item in candidate_paths if _normalize_pathlike_token(item)}
    if not normalized_literals or not normalized_candidates:
        return False

    literal_keys = {_path_key(item) for item in normalized_literals}
    literal_basenames = {_path_basename_key(item) for item in normalized_literals}
    for candidate in normalized_candidates:
        candidate_key = _path_key(candidate)
        candidate_basename = _path_basename_key(candidate)
        if candidate_key in literal_keys:
            return True
        if candidate_basename and candidate_basename in literal_basenames:
            return True
        if any(candidate_key in literal_key or literal_key in candidate_key for literal_key in literal_keys):
            return True
    return False


def _find_matching_progress_candidate_index(
    event: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> int | None:
    used_names = set(event.get("used_names") or [])
    string_literals = set(event.get("string_literals") or [])
    for idx, candidate in enumerate(candidates):
        assigned_names = set(candidate.get("assigned_names") or [])
        candidate_paths = set(candidate.get("output_paths") or [])
        if assigned_names and used_names and assigned_names & used_names:
            return idx
        if candidate_paths and _string_literals_reference_paths(string_literals, candidate_paths):
            return idx
    return None


def _family_semantic_tokens(family_key: str) -> set[str]:
    normalized = str(family_key or "").strip().lower()
    if normalized.startswith("var:"):
        normalized = normalized.split(":", 1)[1]
    tokens = re.split(r"[^a-z0-9]+", normalized)
    out: set[str] = set()
    for token in tokens:
        if not token:
            continue
        if any(ch.isalpha() for ch in token):
            if len(token) >= 2:
                out.add(token)
        elif len(token) >= 4:
            out.add(token)
    return out


def _event_text_corpus(event: dict[str, Any]) -> str:
    chunks = list(event.get("used_names") or [])
    chunks.extend(list(event.get("string_literals") or []))
    return " ".join(str(chunk or "").lower() for chunk in chunks)


def _event_matches_initial_family(event: dict[str, Any], family_key: str) -> bool:
    if not family_key or family_key.startswith("var:"):
        return False
    if _string_literals_reference_paths(set(event.get("string_literals") or []), {family_key}):
        return True
    if family_key.startswith("glob:"):
        literal_basenames = {
            _path_basename_key(item)
            for item in set(event.get("string_literals") or [])
            if _normalize_pathlike_token(item)
        }
        if any(_family_key_matches(family_key, basename) for basename in literal_basenames):
            return True
    corpus = _event_text_corpus(event)
    family_tokens = _family_semantic_tokens(family_key)
    if not family_tokens:
        return False
    alpha_tokens = [token for token in family_tokens if any(ch.isalpha() for ch in token)]
    probe_tokens = alpha_tokens if alpha_tokens else list(family_tokens)
    return any(token in corpus for token in probe_tokens)


def _event_matches_available_family(
    event: dict[str, Any],
    family_key: str,
    available_artifacts: list[dict[str, Any]],
) -> bool:
    for artifact in available_artifacts:
        artifact_family_keys = set(artifact.get("family_keys") or [])
        if not any(_family_key_matches(family_key, candidate) for candidate in artifact_family_keys):
            continue
        assigned_names = set(artifact.get("assigned_names") or [])
        if assigned_names and assigned_names & set(event.get("used_names") or []):
            return True
        output_paths = set(artifact.get("output_paths") or [])
        if output_paths and _string_literals_reference_paths(set(event.get("string_literals") or []), output_paths):
            return True
    return False


def _event_matches_expected_families(
    event: dict[str, Any],
    family_keys: list[str],
    *,
    available_artifacts: list[dict[str, Any]],
) -> bool:
    for family_key in family_keys:
        if _event_matches_available_family(event, family_key, available_artifacts):
            continue
        if _event_matches_initial_family(event, family_key):
            continue
        return False
    return True


def _observed_output_family_keys(paths: set[str]) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        normalized = _normalize_pathlike_token(path)
        if not normalized:
            continue
        keys.add(_dataflow_family_key(normalized))
    return keys


def _runtime_record_family_keys(record: dict[str, Any], field_name: str) -> list[str]:
    return _ordered_unique(
        _dataflow_family_key(path)
        for path in (record.get(field_name) or [])
        if _normalize_pathlike_token(path)
    )


def _attach_runtime_call_audit_to_events(
    response_text: str,
    runtime_call_audit: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    static_events = _extract_earth_agent_call_events(response_text)
    runtime_records = [item for item in (runtime_call_audit or []) if isinstance(item, dict)]
    if not static_events or not runtime_records:
        return static_events

    enriched_events: list[dict[str, Any]] = []
    runtime_index = 0
    produced_path_keys_by_tool: dict[str, set[str]] = {}
    for event in static_events:
        enriched = dict(event)
        event_tool_name = str(event.get("tool_name") or "")
        while runtime_index < len(runtime_records):
            record = runtime_records[runtime_index]
            runtime_index += 1
            if str(record.get("tool_name") or "") != event_tool_name:
                continue
            enriched["runtime_call_audit"] = copy.deepcopy(record)
            runtime_input_family_keys = _runtime_record_family_keys(record, "input_paths")
            input_path_keys = {
                _normalize_family_key(item)
                for item in runtime_input_family_keys
                if _normalize_family_key(item)
            }
            for producer_tool_name, produced_path_keys in produced_path_keys_by_tool.items():
                if input_path_keys & produced_path_keys:
                    runtime_input_family_keys.append(f"toolout:{producer_tool_name}")
            enriched["runtime_input_family_keys"] = _ordered_unique(runtime_input_family_keys)
            runtime_output_family_keys = _ordered_unique(
                _runtime_record_family_keys(record, "output_arg_paths")
                + _runtime_record_family_keys(record, "returned_paths")
            )
            if event_tool_name:
                runtime_output_family_keys.append(f"toolout:{event_tool_name}")
            enriched["runtime_output_family_keys"] = _ordered_unique(runtime_output_family_keys)
            if event_tool_name:
                produced_path_keys_by_tool.setdefault(event_tool_name, set()).update(
                    {
                        _normalize_family_key(item)
                        for item in runtime_output_family_keys
                        if _normalize_family_key(item) and not str(item).startswith("toolout:")
                    }
                )
            break
        enriched_events.append(enriched)
    return enriched_events


def _value_contains_numeric_signal(value: Any) -> bool:
    if _is_numeric_scalar(value):
        return True
    if isinstance(value, dict):
        return any(_value_contains_numeric_signal(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_value_contains_numeric_signal(item) for item in value)
    return False


def _runtime_call_has_file_and_numeric_inputs(runtime_call_audit: dict[str, Any] | None) -> bool:
    if not isinstance(runtime_call_audit, dict):
        return False
    if not list(runtime_call_audit.get("input_paths") or []):
        return False
    resolved_kwargs = runtime_call_audit.get("resolved_kwargs")
    if not isinstance(resolved_kwargs, dict):
        return False
    for key, value in resolved_kwargs.items():
        if key in _GT_DATAFLOW_OUTPUT_ARG_NAMES:
            continue
        if _value_contains_numeric_signal(value):
            return True
    return False


def _normalize_curriculum_stage(raw: Any) -> str | None:
    stage = str(raw or "").strip()
    return stage or None


def _normalize_curriculum_reward_profile(raw: Any) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None

    def _as_nonnegative_float(value: Any) -> float | None:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return max(0.0, parsed)

    raw_scale = _as_nonnegative_float(raw.get("final_reward_raw_scale"))
    group_bonus_scale = _as_nonnegative_float(raw.get("final_reward_group_bonus_scale"))
    if raw_scale is None or group_bonus_scale is None:
        return None
    return {
        "final_reward_raw_scale": raw_scale,
        "final_reward_group_bonus_scale": group_bonus_scale,
    }


def _get_env_nonnegative_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.getenv(name, str(default))))
    except ValueError:
        return float(default)


def _get_env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_group_normalization_source_mode(raw: Any) -> str:
    mode = str(raw or "").strip().lower().replace("-", "_")
    aliases = {
        "pre": "pre_length",
        "pre_length": "pre_length",
        "pre_length_corrected": "pre_length",
        "pre_length_corrected_final_reward": "pre_length",
        "post": "post_length",
        "post_length": "post_length",
        "corrected": "post_length",
        "corrected_final_reward": "post_length",
        "quality": "quality_adjusted",
        "quality_adjusted": "quality_adjusted",
        "process_quality": "quality_adjusted",
    }
    return aliases.get(mode, "quality_adjusted")


def _normalize_reward_counterfactual_stage(raw: Any) -> str | None:
    stage = str(raw or "").strip().lower()
    if stage in {"1", "stage1", "stage_1", "first", "guided", "guided_bootstrap"}:
        return "guided_bootstrap"
    if stage in {"2", "stage2", "stage_2", "second", "unguided", "unguided_consolidation"}:
        return "unguided_consolidation"
    if stage in {"3", "stage3", "stage_3", "third", "relative", "relative_refinement"}:
        return "relative_refinement"
    return None


def _build_reward_counterfactual_stage_profile(stage: str) -> dict[str, float] | None:
    normalized_stage = _normalize_reward_counterfactual_stage(stage)
    if normalized_stage == "guided_bootstrap":
        return {
            "final_reward_raw_scale": _get_env_nonnegative_float(
                "SKILLS_AGENT_CURRICULUM_GUIDED_FINAL_REWARD_RAW_SCALE",
                0.3,
            ),
            "final_reward_group_bonus_scale": _get_env_nonnegative_float(
                "SKILLS_AGENT_CURRICULUM_GUIDED_FINAL_REWARD_GROUP_BONUS_SCALE",
                0.5,
            ),
        }
    if normalized_stage == "unguided_consolidation":
        return {
            "final_reward_raw_scale": _get_env_nonnegative_float(
                "SKILLS_AGENT_CURRICULUM_UNGUIDED_FINAL_REWARD_RAW_SCALE",
                0.3,
            ),
            "final_reward_group_bonus_scale": _get_env_nonnegative_float(
                "SKILLS_AGENT_CURRICULUM_UNGUIDED_FINAL_REWARD_GROUP_BONUS_SCALE",
                0.5,
            ),
        }
    if normalized_stage == "relative_refinement":
        return {
            "final_reward_raw_scale": _get_env_nonnegative_float(
                "SKILLS_AGENT_CURRICULUM_RELATIVE_FINAL_REWARD_RAW_SCALE",
                0.1,
            ),
            "final_reward_group_bonus_scale": _get_env_nonnegative_float(
                "SKILLS_AGENT_CURRICULUM_RELATIVE_FINAL_REWARD_GROUP_BONUS_SCALE",
                1.0,
            ),
        }
    return None


class GrpoAPIServer(APIServerBase):
    """Combined GRPO + distillation training server with Session-Deferred Evaluation."""

    def __init__(self, args, output_queue, submission_enabled):
        super().__init__(args, output_queue, submission_enabled)

        # Mapping: session_id -> group_id (str to int)
        self._session_group_ids = {}
        self._session_metadata: dict[str, dict[str, Any]] = {}
        self._pending_grouped_session_evals: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
        self._deferred_grouped_session_eval_batches: list[
            tuple[tuple[Any, Any], list[dict[str, Any]], bool]
        ] = []
        self._zero_accuracy_baseline_history: dict[tuple[Any, Any], list[list[dict[str, Any]]]] = {}
        self._success_replay_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._success_replay_counter = 0
        self._finalizing_session_ids: set[str] = set()
        self._finalized_session_ids: set[str] = set()
        self._epoch_state_lock = threading.Lock()
        self._active_request_count = 0
        self._active_session_eval_count = 0
        self._audit_lock = threading.Lock()

        # Configurable settings
        self._format_error_retry_reward = float(os.getenv("GRPO_FORMAT_ERROR_RETRY_REWARD", "-1.5"))
        self._format_error_final_reward = float(os.getenv("GRPO_FORMAT_ERROR_FINAL_REWARD", "-2.5"))
        self._disable_distill = os.getenv("GRPO_DISABLE_DISTILL", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._group_sync_enabled = os.getenv("GRPO_GROUP_SYNC_ENABLED", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._disable_train_sample_submission = os.getenv(
            "GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._defer_reward_evaluation = os.getenv(
            "GRPO_DEFER_REWARD_EVALUATION", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        raw_reward_mode = os.getenv("GRPO_REWARD_MODE", "direction_locked_smooth").strip().lower()
        if raw_reward_mode not in _VALID_REWARD_MODES:
            logger.warning(
                "[GRPO] invalid GRPO_REWARD_MODE=%r, fallback to 'direction_locked_smooth'",
                raw_reward_mode,
            )
            raw_reward_mode = "direction_locked_smooth"
        self._reward_mode = raw_reward_mode
        self._pure_grpo_episode_reward_only = _get_env_bool(
            "GRPO_PURE_GRPO_EPISODE_REWARD_ONLY",
            False,
        )
        self._direction_locked_mag_floor = max(
            0.0,
            float(os.getenv("GRPO_DIRECTION_LOCKED_MAG_FLOOR", "0.5")),
        )
        self._direction_locked_step_tanh_temp = max(
            1e-6,
            float(os.getenv("GRPO_DIRECTION_LOCKED_STEP_TANH_TEMP", "0.75")),
        )
        self._failed_episode_progress_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_FAILED_EPISODE_PROGRESS_REWARD_SCALE", "1.0")),
        )
        self._failed_episode_doc_reference_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_FAILED_EPISODE_DOC_REFERENCE_REWARD_SCALE", "0.10")),
        )
        self._failed_episode_kit_reference_aux_weight = min(
            1.0,
            max(
                0.0,
                float(os.getenv("GRPO_FAILED_EPISODE_KIT_REFERENCE_AUX_WEIGHT", "0.25")),
            ),
        )
        self._failed_episode_tool_reference_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_FAILED_EPISODE_TOOL_REFERENCE_REWARD_SCALE", "0.20")),
        )
        self._failed_episode_reward_floor = float(
            os.getenv("GRPO_FAILED_EPISODE_REWARD_FLOOR", "-2.0")
        )
        self._equalize_failed_episode_base_reward = _get_env_bool(
            "GRPO_EQUALIZE_FAILED_EPISODE_BASE_REWARD",
            False,
        )
        self._failed_episode_base_reward = max(
            self._failed_episode_reward_floor,
            min(
                0.0,
                float(os.getenv("GRPO_FAILED_EPISODE_BASE_REWARD", "-1.0")),
            ),
        )
        self._equalize_failed_episode_skip_negative_shaping = _get_env_bool(
            "GRPO_EQUALIZE_FAILED_EPISODE_SKIP_NEGATIVE_SHAPING",
            self._equalize_failed_episode_base_reward,
        )
        self._final_reward_raw_scale = max(
            0.0,
            float(os.getenv("GRPO_FINAL_REWARD_RAW_SCALE", "1.0")),
        )
        self._final_reward_group_bonus_scale = max(
            0.0,
            float(os.getenv("GRPO_FINAL_REWARD_GROUP_BONUS_SCALE", "1.0")),
        )
        self._final_reward_raw_success_group_decay_enabled = os.getenv(
            "GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_ENABLED",
            "1",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._final_reward_raw_success_group_decay_mode = str(
            os.getenv("GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_MODE", "shared_budget")
        ).strip().lower()
        self._final_reward_raw_success_group_decay_power = max(
            0.0,
            float(os.getenv("GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_POWER", "1.0")),
        )
        self._final_reward_raw_success_group_decay_floor = max(
            0.0,
            min(
                1.0,
                float(os.getenv("GRPO_FINAL_REWARD_RAW_SUCCESS_GROUP_DECAY_FLOOR", "0.0")),
            ),
        )
        self._final_reward_raw_failure_group_decay_enabled = os.getenv(
            "GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_ENABLED",
            "0",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._final_reward_raw_failure_group_decay_mode = str(
            os.getenv("GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_MODE", "shared_budget")
        ).strip().lower()
        self._final_reward_raw_failure_group_decay_power = max(
            0.0,
            float(os.getenv("GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_POWER", "1.0")),
        )
        self._final_reward_raw_failure_group_decay_floor = max(
            0.0,
            min(
                1.0,
                float(os.getenv("GRPO_FINAL_REWARD_RAW_FAILURE_GROUP_DECAY_FLOOR", "0.0")),
            ),
        )
        self._record_stage_reward_counterfactuals = os.getenv(
            "GRPO_RECORD_STAGE_REWARD_COUNTERFACTUALS",
            "0",
        ).strip().lower() in {"1", "true", "yes", "on"}
        counterfactual_stage_raw = os.getenv(
            "GRPO_STAGE_REWARD_COUNTERFACTUAL_STAGES",
            "guided_bootstrap,relative_refinement",
        )
        self._stage_reward_counterfactual_profiles: dict[str, dict[str, float]] = {}
        for raw_stage in re.split(r"[,;\s]+", counterfactual_stage_raw):
            stage = _normalize_reward_counterfactual_stage(raw_stage)
            if not stage or stage in self._stage_reward_counterfactual_profiles:
                continue
            profile = _build_reward_counterfactual_stage_profile(stage)
            if profile is not None:
                self._stage_reward_counterfactual_profiles[stage] = profile
        self._truncation_max_step_penalty_steps = max(
            0,
            int(os.getenv("GRPO_TRUNCATION_MAX_STEP_PENALTY_STEPS", os.getenv("SKILLS_AGENT_MAX_TURNS", "15"))),
        )
        self._non_terminal_turn_cost = max(
            0.0,
            float(os.getenv("GRPO_NON_TERMINAL_TURN_COST", "0.0")),
        )
        self._truncation_max_step_penalty_per_step = max(
            0.0,
            float(
                os.getenv(
                    "GRPO_TRUNCATION_MAX_STEP_PENALTY_PER_STEP",
                    os.getenv("GRPO_NON_TERMINAL_TURN_COST", "0.0"),
                )
            ),
        )
        self._success_length_penalty_per_turn = max(
            0.0,
            float(os.getenv("GRPO_SUCCESS_LENGTH_PENALTY_PER_TURN", "0.0")),
        )
        self._success_length_penalty_min_reward = max(
            0.0,
            float(os.getenv("GRPO_SUCCESS_LENGTH_PENALTY_MIN_REWARD", "0.01")),
        )
        self._success_length_penalty_group_accuracy_threshold = min(
            1.0,
            max(
                0.0,
                float(
                    os.getenv(
                        "GRPO_SUCCESS_LENGTH_PENALTY_GROUP_ACCURACY_THRESHOLD",
                        "0.0",
                    )
                ),
            ),
        )
        self._plan_progress_budget = max(
            0.0,
            float(os.getenv("GRPO_PLAN_PROGRESS_BUDGET", "0.5")),
        )
        self._dataflow_exec_error_progress_bonus_multiplier = min(
            1.0,
            max(
                0.0,
                float(os.getenv("GRPO_DATAFLOW_EXEC_ERROR_PROGRESS_BONUS_MULTIPLIER", "0.5")),
            ),
        )
        self._execution_error_turn_penalty = max(
            0.0,
            float(
                os.getenv(
                    "GRPO_EXECUTION_ERROR_TURN_PENALTY",
                    os.getenv("GRPO_EXECUTION_ERROR_REWARD_PENALTY", "0.10"),
                )
            ),
        )
        self._group_normalization_source_mode = _normalize_group_normalization_source_mode(
            os.getenv("GRPO_GROUP_NORMALIZATION_SOURCE_MODE", "quality_adjusted")
        )
        self._group_normalization_exec_error_penalty = max(
            0.0,
            float(os.getenv("GRPO_GROUP_NORMALIZATION_EXEC_ERROR_PENALTY", "0.25")),
        )
        self._group_normalization_retry_format_error_penalty = max(
            0.0,
            float(os.getenv("GRPO_GROUP_NORMALIZATION_RETRY_FORMAT_ERROR_PENALTY", "0.25")),
        )
        self._group_normalization_final_format_error_penalty = max(
            0.0,
            float(os.getenv("GRPO_GROUP_NORMALIZATION_FINAL_FORMAT_ERROR_PENALTY", "0.50")),
        )
        self._group_normalization_premature_final_penalty = max(
            0.0,
            float(os.getenv("GRPO_GROUP_NORMALIZATION_PREMATURE_FINAL_PENALTY", "2.0")),
        )
        self._group_normalization_quality_penalty_group_accuracy_threshold = min(
            1.0,
            max(
                0.0,
                float(
                    os.getenv(
                        "GRPO_GROUP_NORMALIZATION_QUALITY_PENALTY_GROUP_ACCURACY_THRESHOLD",
                        os.getenv(
                            "GRPO_SUCCESS_LENGTH_PENALTY_GROUP_ACCURACY_THRESHOLD",
                            "0.0",
                        ),
                    )
                ),
            ),
        )
        self._success_replay_enabled = os.getenv(
            "GRPO_SUCCESS_REPLAY_ENABLED",
            "0",
        ).strip().lower() in {"1", "true", "yes", "on"}
        raw_success_replay_mode = os.getenv(
            "GRPO_SUCCESS_REPLAY_MODE",
            "replace_one",
        ).strip().lower().replace("-", "_")
        if raw_success_replay_mode not in {"replace_one", "anchor", "off", "disabled", "none"}:
            logger.warning(
                "[GRPO] invalid GRPO_SUCCESS_REPLAY_MODE=%r, fallback to 'replace_one'",
                raw_success_replay_mode,
            )
            raw_success_replay_mode = "replace_one"
        if raw_success_replay_mode in {"off", "disabled", "none"}:
            self._success_replay_enabled = False
            raw_success_replay_mode = "off"
        self._success_replay_mode = raw_success_replay_mode
        self._success_replay_only_all_wrong = os.getenv(
            "GRPO_SUCCESS_REPLAY_ONLY_ALL_WRONG",
            "1",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._success_replay_min_corrected_reward = max(
            0.0,
            float(os.getenv("GRPO_SUCCESS_REPLAY_MIN_CORRECTED_REWARD", "0.0")),
        )
        self._zero_accuracy_resample_enabled = _get_env_bool(
            "GRPO_ZERO_ACCURACY_RESAMPLE_ENABLED",
            True,
        )
        self._zero_accuracy_max_attempts = max(
            1,
            int(os.getenv("GRPO_ZERO_ACCURACY_MAX_ATTEMPTS", "3")),
        )
        self._zero_accuracy_min_correct = max(
            1,
            int(os.getenv("GRPO_ZERO_ACCURACY_MIN_CORRECT", "1")),
        )
        self._prm_residual_scale = max(
            0.0,
            float(os.getenv("GRPO_PRM_RESIDUAL_SCALE", "0.2")),
        )
        self._verified_filelist_bonus = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_FILELIST_BONUS", "0.05")),
        )
        self._verified_plan_skill_bonus = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_PLAN_SKILL_BONUS", "0.03")),
        )
        self._verified_plan_tools_bonus = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_PLAN_TOOLS_BONUS", "0.03")),
        )
        self._verified_plan_doc_bonus = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_PLAN_DOC_BONUS", "0.04")),
        )
        self._verified_repeat_observe_penalty = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_REPEAT_OBSERVE_PENALTY", "0.02")),
        )
        self._verified_wrong_observe_penalty = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_WRONG_OBSERVE_PENALTY", "0.04")),
        )
        self._verified_progress_negative_penalty = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_PROGRESS_NEGATIVE_PENALTY", "0.10")),
        )
        self._verified_group_rarity_decay_enabled = os.getenv(
            "GRPO_VERIFIED_GROUP_RARITY_DECAY_ENABLED",
            "1",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._verified_group_rarity_decay_floor = max(
            0.0,
            min(
                1.0,
                float(os.getenv("GRPO_VERIFIED_GROUP_RARITY_DECAY_FLOOR", "0.0")),
            ),
        )
        self._verified_group_rarity_decay_mode = str(
            os.getenv("GRPO_VERIFIED_GROUP_RARITY_DECAY_MODE", "shared_budget")
        ).strip().lower()
        self._verified_group_rarity_decay_power = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_GROUP_RARITY_DECAY_POWER", "1.0")),
        )
        self._verified_process_reward_floor = max(
            0.0,
            float(os.getenv("GRPO_VERIFIED_PROCESS_REWARD_FLOOR", "0.005")),
        )
        local_step_score_abs_clip_raw = os.getenv("GRPO_LOCAL_STEP_SCORE_ABS_CLIP")
        if local_step_score_abs_clip_raw is None or not local_step_score_abs_clip_raw.strip():
            self._local_step_score_abs_clip = 0.0 if self._reward_mode == "direction_locked_smooth" else 0.0
            self._local_step_score_abs_clip_from_env = False
        else:
            try:
                self._local_step_score_abs_clip = max(0.0, float(local_step_score_abs_clip_raw))
            except ValueError:
                self._local_step_score_abs_clip = 0.0 if self._reward_mode == "direction_locked_smooth" else 0.0
                logger.warning(
                    "[GRPO] invalid GRPO_LOCAL_STEP_SCORE_ABS_CLIP=%r, fallback to %.2f",
                    local_step_score_abs_clip_raw,
                    self._local_step_score_abs_clip,
                )
            self._local_step_score_abs_clip_from_env = True
        self._episode_groundedness_check_enabled = os.getenv(
            "GRPO_ENABLE_EPISODE_GROUNDEDNESS_JUDGE", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._episode_groundedness_disable_thinking = os.getenv(
            "GRPO_EPISODE_GROUNDEDNESS_DISABLE_THINKING", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._episode_guess_penalty_reward = float(
            os.getenv("GRPO_EPISODE_GUESS_PENALTY_REWARD", "-1.0")
        )
        self._earth_call_turn_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_EARTH_CALL_TURN_REWARD_SCALE", "1.0")),
        )
        self._earth_filelist_turn_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_EARTH_FILELIST_TURN_REWARD_SCALE", "1.0")),
        )
        self._earth_observe_turn_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_EARTH_OBSERVE_TURN_REWARD_SCALE", "0.8")),
        )
        self._non_earth_turn_reward_scale = max(
            0.0,
            float(os.getenv("GRPO_NON_EARTH_TURN_REWARD_SCALE", "0.25")),
        )
        terminal_turn_scale_raw = os.getenv(
            "GRPO_FINAL_ANSWER_TURN_REWARD_SCALE",
            os.getenv("GRPO_TERMINAL_TURN_REWARD_SCALE", "1.0"),
        )
        self._terminal_turn_reward_scale = max(
            0.0,
            float(terminal_turn_scale_raw),
        )
        self._wrong_final_answer_turn_min_penalty = max(
            0.0,
            float(os.getenv("GRPO_WRONG_FINAL_ANSWER_TURN_MIN_PENALTY", "0.10")),
        )
        self._premature_final_retry_reward = min(
            0.0,
            float(os.getenv("GRPO_PREMATURE_FINAL_RETRY_REWARD", "-2.0")),
        )
        self._premature_final_terminal_min_reward = min(
            0.0,
            float(os.getenv("GRPO_PREMATURE_FINAL_TERMINAL_MIN_REWARD", "-3.0")),
        )
        self._confirmed_error_turn_reward_ceiling = min(
            0.0,
            float(os.getenv("GRPO_CONFIRMED_ERROR_TURN_REWARD_CEILING", "-0.005")),
        )
        drop_positive_confirmed_error_raw = os.getenv(
            "GRPO_DROP_POSITIVE_CONFIRMED_ERROR_TURN_ADVANTAGE_SAMPLES",
            os.getenv(
                "GRPO_DROP_POSITIVE_CONFIRMED_ERROR_TURN_SAMPLES",
                os.getenv("GRPO_DROP_CONFIRMED_ERROR_TURN_SAMPLES", "1"),
            ),
        )
        self._drop_positive_confirmed_error_turn_advantage_samples = (
            drop_positive_confirmed_error_raw.strip().lower() in _TRUE_ENV_VALUES
        )
        self._recovery_advantage_floor_enabled = _get_env_bool(
            "GRPO_RECOVERY_ADVANTAGE_FLOOR_ENABLED",
            False,
        )
        try:
            self._recovery_advantage_floor = float(
                os.getenv("GRPO_RECOVERY_ADVANTAGE_FLOOR", "0.0")
            )
        except ValueError:
            logger.warning(
                "[GRPO] invalid GRPO_RECOVERY_ADVANTAGE_FLOOR=%r, fallback to 0.0",
                os.getenv("GRPO_RECOVERY_ADVANTAGE_FLOOR"),
            )
            self._recovery_advantage_floor = 0.0
        if not math.isfinite(self._recovery_advantage_floor):
            logger.warning(
                "[GRPO] non-finite GRPO_RECOVERY_ADVANTAGE_FLOOR=%r, fallback to 0.0",
                self._recovery_advantage_floor,
            )
            self._recovery_advantage_floor = 0.0
        self._recovery_advantage_final_correct_only = _get_env_bool(
            "GRPO_RECOVERY_ADVANTAGE_FINAL_CORRECT_ONLY",
            True,
        )
        self._final_reward_group_size = max(1, int(os.getenv("GRPO_FINAL_REWARD_GROUP_SIZE", "4")))
        self._audit_enabled = os.getenv("GRPO_AUDIT_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"}
        self._audit_file = os.getenv("GRPO_AUDIT_FILE", "")
        self._session_audit_file = os.getenv("GRPO_SESSION_AUDIT_FILE", "")
        self._negative_judge_audit_file = os.getenv("GRPO_NEGATIVE_JUDGE_AUDIT_FILE", "")
        if not self._negative_judge_audit_file and self._session_audit_file:
            base, ext = os.path.splitext(self._session_audit_file)
            self._negative_judge_audit_file = f"{base}_negative_judge{ext or '.jsonl'}"
        if self._audit_enabled:
            self._init_audit_file(self._audit_file, "turn audit")
            self._init_audit_file(self._session_audit_file, "session audit")
            self._init_audit_file(self._negative_judge_audit_file, "negative judge audit")
        logger.info(
            "[GRPO] initialized: format_error_retry_reward=%.1f, format_error_final_reward=%.1f, "
            "disable_distill=%s, group_sync_enabled=%s, reward_mode=%s, pure_grpo_episode_reward_only=%s, "
            "direction_locked_mag_floor=%.2f, "
            "direction_locked_step_tanh_temp=%.2f, failed_episode_progress_reward_scale=%.2f, "
            "failed_episode_reference_reward_scale={doc:%.2f,tool:%.2f,kit_aux_weight:%.2f}, "
            "failed_episode_reward_floor=%.2f, "
            "failed_episode_base_equalization={enabled:%s,base_reward:%.2f,skip_negative_shaping:%s}, "
            "final_reward_raw_scale=%.2f, final_reward_group_bonus_scale=%.2f, "
            "final_reward_raw_group_decay={success:{enabled:%s,mode:%s,power:%.2f,floor:%.2f},"
            "failure:{enabled:%s,mode:%s,power:%.2f,floor:%.2f}}, "
            "stage_reward_counterfactuals={enabled:%s,stages:%s}, "
            "truncation_max_step_penalty_steps=%d, truncation_max_step_penalty_per_step=%.4f, "
            "non_terminal_turn_cost=%.4f, "
            "success_length_penalty={per_turn:%.4f,min_reward:%.4f,group_accuracy_threshold:%.4f}, "
            "plan_progress_budget=%.2f, "
            "dataflow_exec_error_progress_bonus_multiplier=%.2f, "
            "execution_error_turn_penalty=%.4f, "
            "group_normalization={source_mode:%s,exec_error_penalty:%.4f,retry_format_error_penalty:%.4f,"
            "final_format_error_penalty:%.4f,premature_final_penalty:%.4f,"
            "quality_penalty_group_accuracy_threshold:%.4f}, "
            "success_replay={enabled:%s,mode:%s,only_all_wrong:%s,min_corrected_reward:%.4f}, "
            "prm_residual_scale=%.2f, verified_filelist_bonus=%.2f, verified_plan_skill_bonus=%.2f, "
            "verified_plan_tools_bonus=%.2f, verified_plan_doc_bonus=%.2f, "
            "verified_repeat_observe_penalty=%.2f, verified_wrong_observe_penalty=%.2f, "
            "verified_progress_negative_penalty=%.2f, "
            "verified_group_rarity_decay={enabled:%s,mode:%s,power:%.2f,floor:%.2f}, "
            "verified_process_reward_floor=%.4f, "
            "local_step_score_abs_clip=%.2f, local_step_score_abs_clip_from_env=%s, "
            "episode_groundedness_check=%s, episode_guess_penalty_reward=%.1f, "
            "turn_reward_scales={earth_call:%.2f,filelist:%.2f,observe:%.2f,non_earth:%.2f,final_answer:%.2f}, "
            "wrong_final_answer_turn_min_penalty=%.4f, "
            "premature_final={retry_reward:%.4f,terminal_min_reward:%.4f}, "
            "confirmed_error_turn_reward_ceiling=%.4f, drop_positive_confirmed_error_turn_advantage_samples=%s, "
            "recovery_advantage_floor={enabled:%s,floor:%.4f,final_correct_only:%s}, "
            "final_reward_group_size=%d, audit_enabled=%s",
            self._format_error_retry_reward,
            self._format_error_final_reward,
            self._disable_distill,
            self._group_sync_enabled,
            self._reward_mode,
            self._pure_grpo_episode_reward_only,
            self._direction_locked_mag_floor,
            self._direction_locked_step_tanh_temp,
            self._failed_episode_progress_reward_scale,
            self._failed_episode_doc_reference_reward_scale,
            self._failed_episode_tool_reference_reward_scale,
            self._failed_episode_kit_reference_aux_weight,
            self._failed_episode_reward_floor,
            self._equalize_failed_episode_base_reward,
            self._failed_episode_base_reward,
            self._equalize_failed_episode_skip_negative_shaping,
            self._final_reward_raw_scale,
            self._final_reward_group_bonus_scale,
            self._final_reward_raw_success_group_decay_enabled,
            self._final_reward_raw_success_group_decay_mode,
            self._final_reward_raw_success_group_decay_power,
            self._final_reward_raw_success_group_decay_floor,
            self._final_reward_raw_failure_group_decay_enabled,
            self._final_reward_raw_failure_group_decay_mode,
            self._final_reward_raw_failure_group_decay_power,
            self._final_reward_raw_failure_group_decay_floor,
            self._record_stage_reward_counterfactuals,
            sorted(self._stage_reward_counterfactual_profiles.keys()),
            self._truncation_max_step_penalty_steps,
            self._truncation_max_step_penalty_per_step,
            self._non_terminal_turn_cost,
            self._success_length_penalty_per_turn,
            self._success_length_penalty_min_reward,
            self._success_length_penalty_group_accuracy_threshold,
            self._plan_progress_budget,
            self._dataflow_exec_error_progress_bonus_multiplier,
            self._execution_error_turn_penalty,
            self._group_normalization_source_mode,
            self._group_normalization_exec_error_penalty,
            self._group_normalization_retry_format_error_penalty,
            self._group_normalization_final_format_error_penalty,
            self._group_normalization_premature_final_penalty,
            self._group_normalization_quality_penalty_group_accuracy_threshold,
            self._success_replay_enabled,
            self._success_replay_mode,
            self._success_replay_only_all_wrong,
            self._success_replay_min_corrected_reward,
            self._prm_residual_scale,
            self._verified_filelist_bonus,
            self._verified_plan_skill_bonus,
            self._verified_plan_tools_bonus,
            self._verified_plan_doc_bonus,
            self._verified_repeat_observe_penalty,
            self._verified_wrong_observe_penalty,
            self._verified_progress_negative_penalty,
            self._verified_group_rarity_decay_enabled,
            self._verified_group_rarity_decay_mode,
            self._verified_group_rarity_decay_power,
            self._verified_group_rarity_decay_floor,
            self._verified_process_reward_floor,
            self._local_step_score_abs_clip,
            self._local_step_score_abs_clip_from_env,
            self._episode_groundedness_check_enabled,
            self._episode_guess_penalty_reward,
            self._earth_call_turn_reward_scale,
            self._earth_filelist_turn_reward_scale,
            self._earth_observe_turn_reward_scale,
            self._non_earth_turn_reward_scale,
            self._terminal_turn_reward_scale,
            self._wrong_final_answer_turn_min_penalty,
            self._premature_final_retry_reward,
            self._premature_final_terminal_min_reward,
            self._confirmed_error_turn_reward_ceiling,
            self._drop_positive_confirmed_error_turn_advantage_samples,
            self._recovery_advantage_floor_enabled,
            self._recovery_advantage_floor,
            self._recovery_advantage_final_correct_only,
            self._final_reward_group_size,
            self._audit_enabled,
        )
        if self._disable_train_sample_submission:
            logger.info(
                "[GRPO] train sample submission disabled; reward/audit computation remains enabled"
            )
        if self._defer_reward_evaluation:
            logger.info(
                "[GRPO] reward evaluation deferred; sessions will be scored only after explicit flush"
            )

    @staticmethod
    def _should_drop_zero_reward_rl_only_sample(reward: float, distill_result: dict[str, Any]) -> bool:
        if distill_result.get("accepted"):
            return False
        try:
            reward_value = float(reward)
        except (TypeError, ValueError):
            return False
        return abs(reward_value) <= 1e-8

    def _compose_turn_total_reward(
        self,
        *,
        training_final_reward: float,
        corrected_final_reward: float,
        local_step_score: float,
        verified_signal: float,
        prm_skipped_for_verified: bool,
        is_exec_error: bool,
        is_retry_format_error: bool,
        is_premature_final_answer_retry: bool,
        is_final_format_error: bool,
        is_terminal_feedback_turn: bool,
    ) -> tuple[float, str]:
        if is_final_format_error:
            return self._format_error_final_reward + float(verified_signal), "final_format_error"
        if is_premature_final_answer_retry:
            return self._premature_final_retry_reward, "premature_final_answer_retry"
        if is_retry_format_error:
            return self._format_error_retry_reward + float(verified_signal), "retry_format_error"
        if is_terminal_feedback_turn:
            return training_final_reward + float(verified_signal), "terminal_final_reward_only"
        if self._reward_mode == "direction_locked_smooth":
            dir_anchor = 1.0 if corrected_final_reward > 0.0 else -1.0
            if corrected_final_reward > 0.0:
                mag_anchor = max(float(training_final_reward), self._direction_locked_mag_floor)
            else:
                mag_anchor = max(abs(training_final_reward), self._direction_locked_mag_floor)
            step_factor = 0.5 + 0.5 * math.tanh(
                (dir_anchor * local_step_score) / self._direction_locked_step_tanh_temp
            )
            reward = dir_anchor * mag_anchor * step_factor
        else:
            reward = training_final_reward + local_step_score
        reward += float(verified_signal)
        if (
            is_exec_error
            and not is_retry_format_error
            and not is_final_format_error
            and not is_terminal_feedback_turn
            and self._execution_error_turn_penalty > 0.0
        ):
            reward -= self._execution_error_turn_penalty
        if self._non_terminal_turn_cost > 0.0:
            reward -= self._non_terminal_turn_cost
        return reward, self._reward_mode

    def _apply_wrong_final_answer_turn_min_penalty(
        self,
        *,
        turn_total_reward: float,
        corrected_final_reward: float,
        is_retry_format_error: bool,
        is_final_format_error: bool,
        is_terminal_feedback_turn: bool,
    ) -> tuple[float, bool]:
        if (
            self._wrong_final_answer_turn_min_penalty <= 0.0
            or not is_terminal_feedback_turn
            or is_retry_format_error
            or is_final_format_error
            or float(corrected_final_reward) > 0.0
        ):
            return float(turn_total_reward), False

        max_wrong_final_reward = -float(self._wrong_final_answer_turn_min_penalty)
        if float(turn_total_reward) <= max_wrong_final_reward:
            return float(turn_total_reward), False
        return max_wrong_final_reward, True

    def _apply_premature_final_terminal_min_reward(
        self,
        *,
        turn_total_reward: float,
        is_premature_final_answer_episode: bool,
        is_terminal_feedback_turn: bool,
    ) -> tuple[float, bool]:
        if (
            not is_premature_final_answer_episode
            or not is_terminal_feedback_turn
            or self._premature_final_terminal_min_reward >= 0.0
        ):
            return float(turn_total_reward), False
        if float(turn_total_reward) <= self._premature_final_terminal_min_reward:
            return float(turn_total_reward), False
        return float(self._premature_final_terminal_min_reward), True

    def _apply_confirmed_error_turn_reward_ceiling(
        self,
        *,
        turn_total_reward: float,
        is_confirmed_error_turn: bool,
    ) -> tuple[float, bool]:
        if not is_confirmed_error_turn:
            return float(turn_total_reward), False
        if float(turn_total_reward) <= self._confirmed_error_turn_reward_ceiling:
            return float(turn_total_reward), False
        return float(self._confirmed_error_turn_reward_ceiling), True

    def _apply_recovery_advantage_floor(
        self,
        *,
        turn_total_reward: float,
        is_recovery_turn_after_last_error: bool,
        corrected_final_reward: float,
    ) -> tuple[float, bool]:
        if not self._recovery_advantage_floor_enabled:
            return float(turn_total_reward), False
        if not is_recovery_turn_after_last_error:
            return float(turn_total_reward), False
        if self._recovery_advantage_final_correct_only and float(corrected_final_reward) <= 0.0:
            return float(turn_total_reward), False
        if float(turn_total_reward) >= self._recovery_advantage_floor:
            return float(turn_total_reward), False
        return float(self._recovery_advantage_floor), True

    @staticmethod
    def _normalize_final_rewards_within_group(final_rewards: list[float]) -> list[float]:
        if not final_rewards:
            return []
        values = torch.tensor(final_rewards, dtype=torch.float32)
        values = values - values.mean(dim=-1, keepdim=True)
        if values.numel() > 1:
            values = values / (values.std(dim=-1, keepdim=True) + 1e-6)
        else:
            values = torch.zeros_like(values)
        return [float(v.item()) for v in values]

    def _maybe_equalize_failed_episode_base_reward(
        self,
        *,
        judge_corrected_final_reward: float,
    ) -> tuple[float, dict[str, Any]]:
        """Optionally collapse all failed episodes to one baseline before uplifts."""
        original_reward = float(judge_corrected_final_reward)
        eligible = original_reward <= 0.0
        equalized_reward = original_reward
        info: dict[str, Any] = {
            "enabled": bool(self._equalize_failed_episode_base_reward),
            "eligible": bool(eligible),
            "applied": False,
            "base_reward": float(self._failed_episode_base_reward),
            "original_reward": float(original_reward),
            "equalized_reward": float(equalized_reward),
        }
        if not self._equalize_failed_episode_base_reward or not eligible:
            return equalized_reward, info

        equalized_reward = max(float(original_reward), float(self._failed_episode_base_reward))
        info["equalized_reward"] = equalized_reward
        info["applied"] = abs(equalized_reward - original_reward) > 1e-12
        return equalized_reward, info

    def _apply_failed_episode_progress_reward(
        self,
        *,
        judge_corrected_final_reward: float,
        progress_ratio: float,
    ) -> tuple[float, float]:
        """Soften judge-failed episode terminal rewards by plan completion ratio."""
        if judge_corrected_final_reward > 0.0:
            return judge_corrected_final_reward, 0.0
        if self._failed_episode_progress_reward_scale <= 0.0:
            return judge_corrected_final_reward, 0.0

        clamped_ratio = min(max(float(progress_ratio), 0.0), 1.0)
        uplift = self._failed_episode_progress_reward_scale * clamped_ratio
        adjusted_reward = min(0.0, judge_corrected_final_reward + uplift)
        adjusted_reward = max(self._failed_episode_reward_floor, adjusted_reward)
        applied_uplift = adjusted_reward - judge_corrected_final_reward
        return adjusted_reward, applied_uplift

    def _compute_failed_episode_reference_reward(
        self,
        *,
        pending: dict[int, dict[str, Any]],
        session_meta: dict[str, Any],
    ) -> tuple[float, dict[str, Any]]:
        """Give failed episodes small trajectory-level credit for relevant docs/tools."""
        reference_tools = set(_normalize_progress_plan_tools(session_meta.get("plan_tools")))
        toolkit = _normalize_toolkit_mapping(session_meta.get("toolkit"))
        relevant_kits = {
            str(kit_name).strip()
            for tool_name, kit_name in toolkit.items()
            if tool_name in reference_tools and str(kit_name).strip()
        }
        details: dict[str, Any] = {
            "reference_tool_count": len(reference_tools),
            "reference_kit_count": len(relevant_kits),
            "correct_doc_tools": [],
            "correct_doc_kits": [],
            "correct_call_tools": [],
            "doc_reference_ratio": 0.0,
            "doc_kit_auxiliary_ratio": 0.0,
            "kit_reference_aux_weight": float(self._failed_episode_kit_reference_aux_weight),
            "tool_reference_ratio": 0.0,
            "doc_reference_uplift": 0.0,
            "tool_reference_uplift": 0.0,
            "total_reference_uplift": 0.0,
        }
        if not reference_tools:
            return 0.0, details
        if (
            self._failed_episode_doc_reference_reward_scale <= 0.0
            and self._failed_episode_tool_reference_reward_scale <= 0.0
        ):
            return 0.0, details

        correct_doc_tools: set[str] = set()
        correct_doc_kits: set[str] = set()
        correct_call_tools: set[str] = set()
        for td in pending.values():
            interactions = _extract_plan_tool_interactions(str(td.get("response_text", "") or ""))
            correct_doc_tools.update(interactions.get("doc_tools", set()) & reference_tools)
            correct_call_tools.update(interactions.get("call_tools", set()) & reference_tools)
            if relevant_kits:
                correct_doc_kits.update(interactions.get("skill_kits", set()) & relevant_kits)
                correct_doc_kits.update(interactions.get("tools_kits", set()) & relevant_kits)

        tool_count = float(len(reference_tools))
        kit_count = float(len(relevant_kits))
        doc_tool_ratio = len(correct_doc_tools) / tool_count if tool_count > 0.0 else 0.0
        doc_kit_ratio = len(correct_doc_kits) / kit_count if kit_count > 0.0 else 0.0
        doc_kit_auxiliary_ratio = self._failed_episode_kit_reference_aux_weight * doc_kit_ratio
        doc_reference_ratio = min(max(doc_tool_ratio + doc_kit_auxiliary_ratio, 0.0), 1.0)
        tool_reference_ratio = min(max(len(correct_call_tools) / tool_count, 0.0), 1.0)
        doc_uplift = self._failed_episode_doc_reference_reward_scale * doc_reference_ratio
        tool_uplift = self._failed_episode_tool_reference_reward_scale * tool_reference_ratio
        total_uplift = doc_uplift + tool_uplift

        details.update(
            {
                "correct_doc_tools": sorted(correct_doc_tools),
                "correct_doc_kits": sorted(correct_doc_kits),
                "correct_call_tools": sorted(correct_call_tools),
                "doc_tool_reference_ratio": float(doc_tool_ratio),
                "doc_kit_reference_ratio": float(doc_kit_ratio),
                "doc_kit_auxiliary_ratio": float(doc_kit_auxiliary_ratio),
                "kit_reference_aux_weight": float(self._failed_episode_kit_reference_aux_weight),
                "doc_reference_ratio": float(doc_reference_ratio),
                "tool_reference_ratio": float(tool_reference_ratio),
                "doc_reference_uplift": float(doc_uplift),
                "tool_reference_uplift": float(tool_uplift),
                "total_reference_uplift": float(total_uplift),
            }
        )
        return float(total_uplift), details

    def _apply_failed_episode_reference_reward(
        self,
        *,
        corrected_final_reward: float,
        reference_uplift: float,
    ) -> tuple[float, float]:
        if corrected_final_reward > 0.0 or reference_uplift <= 0.0:
            return float(corrected_final_reward), 0.0
        adjusted_reward = min(0.0, float(corrected_final_reward) + float(reference_uplift))
        adjusted_reward = max(self._failed_episode_reward_floor, adjusted_reward)
        return float(adjusted_reward), float(adjusted_reward - corrected_final_reward)

    def _get_final_reward_raw_group_decay_info(
        self,
        *,
        corrected_reward: float,
        success_count: int,
        failure_count: int,
        group_size: int,
    ) -> dict[str, Any]:
        reward_value = float(corrected_reward)
        if reward_value > 0.0:
            kind = "success"
            enabled = bool(self._final_reward_raw_success_group_decay_enabled)
            count = int(success_count)
            mode = self._final_reward_raw_success_group_decay_mode
            power = self._final_reward_raw_success_group_decay_power
            floor = self._final_reward_raw_success_group_decay_floor
        elif reward_value < 0.0:
            kind = "failure"
            enabled = bool(self._final_reward_raw_failure_group_decay_enabled)
            count = int(failure_count)
            mode = self._final_reward_raw_failure_group_decay_mode
            power = self._final_reward_raw_failure_group_decay_power
            floor = self._final_reward_raw_failure_group_decay_floor
        else:
            kind = "zero"
            enabled = False
            count = 0
            mode = "none"
            power = 0.0
            floor = 0.0

        bounded_group_size = max(1, int(group_size))
        bounded_count = max(0, min(int(count), bounded_group_size))
        if enabled and bounded_count > 0:
            scale = _compute_verified_group_rarity_scale(
                hit_count=bounded_count,
                group_size=bounded_group_size,
                floor=floor,
                mode=mode,
                power=power,
            )
        else:
            scale = 1.0
        return {
            "enabled": bool(enabled),
            "applied": bool(enabled and scale < 1.0 - 1e-12),
            "kind": kind,
            "scale": float(scale),
            "count": int(bounded_count),
            "group_size": int(bounded_group_size),
            "mode": mode,
            "power": float(power),
            "floor": float(floor),
        }

    def _compose_training_final_rewards(
        self,
        corrected_final_rewards: list[float],
        reward_profiles: list[dict[str, float] | None] | None = None,
        group_normalization_rewards: list[float] | None = None,
    ) -> tuple[list[float], list[float], list[dict[str, Any]]]:
        if not corrected_final_rewards:
            return [], [], []
        if (
            isinstance(group_normalization_rewards, list)
            and len(group_normalization_rewards) == len(corrected_final_rewards)
        ):
            group_bonus_source_rewards = [float(value) for value in group_normalization_rewards]
        else:
            group_bonus_source_rewards = [float(value) for value in corrected_final_rewards]
        if len(group_bonus_source_rewards) > 1:
            grouped_bonus_rewards = self._normalize_final_rewards_within_group(group_bonus_source_rewards)
        else:
            grouped_bonus_rewards = [0.0] * len(group_bonus_source_rewards)
        normalized_profiles = (
            list(reward_profiles)
            if isinstance(reward_profiles, list) and len(reward_profiles) == len(corrected_final_rewards)
            else [None] * len(corrected_final_rewards)
        )
        group_size = len(corrected_final_rewards)
        success_count = sum(1 for value in corrected_final_rewards if float(value) > 0.0)
        failure_count = sum(1 for value in corrected_final_rewards if float(value) < 0.0)
        training_rewards: list[float] = []
        raw_group_decay_infos: list[dict[str, Any]] = []
        for corrected_reward, grouped_bonus_reward, profile in zip(
            corrected_final_rewards,
            grouped_bonus_rewards,
            normalized_profiles,
            strict=True,
        ):
            raw_scale = float((profile or {}).get("final_reward_raw_scale", self._final_reward_raw_scale))
            group_bonus_scale = float(
                (profile or {}).get("final_reward_group_bonus_scale", self._final_reward_group_bonus_scale)
            )
            raw_decay_info = self._get_final_reward_raw_group_decay_info(
                corrected_reward=float(corrected_reward),
                success_count=success_count,
                failure_count=failure_count,
                group_size=group_size,
            )
            raw_component_before_decay = raw_scale * float(corrected_reward)
            raw_component_after_decay = raw_component_before_decay * float(raw_decay_info["scale"])
            group_bonus_component = group_bonus_scale * float(grouped_bonus_reward)
            training_reward_before_clamp = raw_component_after_decay + group_bonus_component
            training_reward = training_reward_before_clamp
            sign_clamp_applied = False
            raw_decay_info.update(
                {
                    "raw_scale": float(raw_scale),
                    "group_bonus_scale": float(group_bonus_scale),
                    "raw_component_before_decay": float(raw_component_before_decay),
                    "raw_component_after_decay": float(raw_component_after_decay),
                    "group_bonus_component": float(group_bonus_component),
                    "training_reward_before_clamp": float(training_reward_before_clamp),
                    "sign_clamp_applied": bool(sign_clamp_applied),
                }
            )
            raw_group_decay_infos.append(raw_decay_info)
            training_rewards.append(float(training_reward))
        return grouped_bonus_rewards, training_rewards, raw_group_decay_infos

    def _compose_pure_grpo_training_final_rewards(
        self,
        episode_reward_sources: list[float],
    ) -> tuple[list[float], list[float], list[dict[str, Any]]]:
        """Pure GRPO baseline: group-normalize one final scalar per episode."""
        if not episode_reward_sources:
            return [], [], []
        grouped_rewards = self._normalize_final_rewards_within_group(
            [float(value) for value in episode_reward_sources]
        )
        raw_group_decay_infos: list[dict[str, Any]] = []
        group_size = len(episode_reward_sources)
        for source_reward, grouped_reward in zip(
            episode_reward_sources,
            grouped_rewards,
            strict=True,
        ):
            raw_group_decay_infos.append(
                {
                    "enabled": False,
                    "applied": False,
                    "kind": "pure_grpo_episode_reward_only",
                    "scale": 1.0,
                    "count": 0,
                    "group_size": int(group_size),
                    "mode": "none",
                    "power": 0.0,
                    "floor": 0.0,
                    "raw_scale": 0.0,
                    "group_bonus_scale": 1.0,
                    "raw_component_before_decay": 0.0,
                    "raw_component_after_decay": 0.0,
                    "group_bonus_component": float(grouped_reward),
                    "training_reward_before_clamp": float(grouped_reward),
                    "sign_clamp_applied": False,
                    "source_episode_reward": float(source_reward),
                    "note": (
                        "Pure GRPO baseline: one episode-level reward source is "
                        "z-score normalized within the group and broadcast to every "
                        "submitted response token."
                    ),
                }
            )
        return grouped_rewards, list(grouped_rewards), raw_group_decay_infos

    def _get_effective_final_reward_scales(
        self,
        session_meta: dict[str, Any],
    ) -> tuple[float, float]:
        profile = _normalize_curriculum_reward_profile(session_meta.get("curriculum_reward_profile"))
        if profile is None:
            return float(self._final_reward_raw_scale), float(self._final_reward_group_bonus_scale)
        return (
            float(profile.get("final_reward_raw_scale", self._final_reward_raw_scale)),
            float(profile.get("final_reward_group_bonus_scale", self._final_reward_group_bonus_scale)),
        )

    @staticmethod
    def _get_curriculum_stage_forward_threshold(stage: str | None) -> float | None:
        normalized_stage = str(stage or "").strip()
        if normalized_stage == "guided_bootstrap":
            env_name = "SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_ACCURACY_THRESHOLD"
            default = 5.0 / 6.0
        elif normalized_stage == "unguided_consolidation":
            env_name = "SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_ACCURACY_THRESHOLD"
            default = 5.0 / 6.0
        else:
            return None
        try:
            return max(0.0, float(os.getenv(env_name, str(default))))
        except ValueError:
            return default

    @staticmethod
    def _build_relative_reward_profile_override() -> dict[str, float]:
        try:
            raw_scale = max(
                0.0,
                float(os.getenv("SKILLS_AGENT_CURRICULUM_RELATIVE_FINAL_REWARD_RAW_SCALE", "0.1")),
            )
        except ValueError:
            raw_scale = 0.1
        try:
            group_bonus_scale = max(
                0.0,
                float(os.getenv("SKILLS_AGENT_CURRICULUM_RELATIVE_FINAL_REWARD_GROUP_BONUS_SCALE", "1.0")),
            )
        except ValueError:
            group_bonus_scale = 1.0
        return {
            "final_reward_raw_scale": float(raw_scale),
            "final_reward_group_bonus_scale": float(group_bonus_scale),
        }

    def _get_single_group_reward_profile_override(
        self,
        prepared_sessions: list[dict[str, Any]],
    ) -> tuple[dict[str, float] | None, dict[str, object]]:
        metadata: dict[str, object] = {
            "applied": False,
            "reason": "disabled",
            "effective_accuracy": None,
            "effective_accuracy_source": None,
            "threshold": None,
            "stage": None,
            "observed_runs": 0,
            "expected_group_size": int(self._final_reward_group_size),
        }
        enabled = str(
            os.getenv("SKILLS_AGENT_CURRICULUM_SINGLE_GROUP_RELATIVE_REWARD_OVERRIDE_ENABLED", "0")
        ).strip().lower() in {"1", "true", "yes", "on"}
        if not enabled:
            metadata["reason"] = "disabled_by_env"
            return None, metadata
        if not prepared_sessions:
            metadata["reason"] = "empty_group"
            return None, metadata

        stage = str(prepared_sessions[0].get("curriculum_stage") or "").strip()
        metadata["stage"] = stage or None
        threshold = self._get_curriculum_stage_forward_threshold(stage)
        metadata["threshold"] = threshold
        if threshold is None:
            metadata["reason"] = "stage_has_no_relative_override"
            return None, metadata

        observed_runs = len(prepared_sessions)
        metadata["observed_runs"] = observed_runs
        if observed_runs <= 0:
            metadata["reason"] = "no_observed_runs"
            return None, metadata
        require_full_group = str(
            os.getenv("SKILLS_AGENT_CURRICULUM_SINGLE_GROUP_RELATIVE_REWARD_REQUIRE_FULL_GROUP", "1")
        ).strip().lower() in {"1", "true", "yes", "on"}
        metadata["require_full_group"] = require_full_group
        if require_full_group and observed_runs < int(self._final_reward_group_size):
            metadata["reason"] = "incomplete_group"
            return None, metadata

        correct_count = sum(
            1
            for prepared in prepared_sessions
            if float(prepared.get("corrected_final_reward", 0.0) or 0.0) > 0.0
        )
        metadata["correct_count"] = int(correct_count)
        effective_accuracy = float(correct_count) / float(observed_runs)
        metadata["effective_accuracy"] = effective_accuracy
        metadata["effective_accuracy_source"] = "corrected_final_reward_sign"

        if effective_accuracy < float(threshold):
            metadata["reason"] = "below_threshold"
            return None, metadata

        metadata["applied"] = True
        metadata["reason"] = "single_group_high_accuracy_relative_reward"
        return self._build_relative_reward_profile_override(), metadata

    def _get_turn_reward_scale(
        self,
        *,
        response_text: str,
        is_terminal_feedback_turn: bool,
    ) -> tuple[str, float]:
        category = _classify_turn_action_category(
            response_text,
            is_terminal_feedback_turn=is_terminal_feedback_turn,
        )
        if category == "earth_call":
            return category, self._earth_call_turn_reward_scale
        if category == "earth_filelist":
            return category, self._earth_filelist_turn_reward_scale
        if category == "earth_observe":
            return category, self._earth_observe_turn_reward_scale
        if category == "earth_final_answer":
            return category, self._terminal_turn_reward_scale
        return category, self._non_earth_turn_reward_scale

    def _compute_verified_turn_signal(
        self,
        *,
        session_meta: dict[str, Any],
        response_text: str,
        turn_action_category: str,
        progress_info: dict[str, Any],
        verified_state: dict[str, Any],
    ) -> dict[str, Any]:
        signal = 0.0
        events: list[str] = []
        positive_components: list[dict[str, Any]] = []
        skip_prm = turn_action_category in {"earth_filelist", "earth_observe"}
        progress_events = [str(event) for event in (progress_info.get("events") or []) if str(event or "").strip()]
        plan_step_bonus = float(progress_info.get("bonus", 0.0) or 0.0)

        if plan_step_bonus != 0.0 and _has_verified_progress_success(progress_events):
            signal += plan_step_bonus
            events.extend(progress_events)
            skip_prm = True
            progress_reward_keys = []
            for event in progress_events:
                normalized_key = _normalize_verified_positive_event_key(event)
                if normalized_key is None or normalized_key in progress_reward_keys:
                    continue
                progress_reward_keys.append(normalized_key)
            if progress_reward_keys:
                per_key_bonus = plan_step_bonus / float(len(progress_reward_keys))
                for event_key in progress_reward_keys:
                    positive_components.append(
                        {
                            "event_key": event_key,
                            "value": float(per_key_bonus),
                        }
                    )

        if _has_verified_progress_failure(progress_events):
            signal -= self._verified_progress_negative_penalty
            events.extend(progress_events)
            skip_prm = True

        interactions = _extract_plan_tool_interactions(response_text)
        plan_tools = {
            str(tool_name).strip()
            for tool_name in (session_meta.get("plan_tools") or [])
            if str(tool_name).strip()
        }
        toolkit = _normalize_toolkit_mapping(session_meta.get("toolkit"))
        relevant_kits = {
            str(kit_name).strip()
            for tool_name, kit_name in toolkit.items()
            if tool_name in plan_tools and str(kit_name).strip()
        }

        if turn_action_category == "earth_filelist" and not bool(verified_state.get("filelist_rewarded", False)):
            if self._verified_filelist_bonus > 0.0:
                signal += self._verified_filelist_bonus
                events.append("verified_filelist:first_success")
                positive_components.append(
                    {
                        "event_key": "verified_filelist:first_success",
                        "value": float(self._verified_filelist_bonus),
                    }
                )
                skip_prm = True
            verified_state["filelist_rewarded"] = True
        elif turn_action_category == "earth_filelist":
            signal -= self._verified_repeat_observe_penalty
            events.append("verified_filelist:repeat_invalid")
            skip_prm = True

        if turn_action_category == "earth_observe" and plan_tools:
            rewarded_doc_tools = verified_state.setdefault("rewarded_doc_tools", set())
            rewarded_skill_kits = verified_state.setdefault("rewarded_skill_kits", set())
            rewarded_tools_kits = verified_state.setdefault("rewarded_tools_kits", set())

            if relevant_kits:
                for kit_name in sorted(interactions.get("skill_kits", set())):
                    if kit_name not in relevant_kits:
                        signal -= self._verified_wrong_observe_penalty
                        events.append(f"verified_skill:{kit_name}:wrong_observe")
                        continue
                    if kit_name in rewarded_skill_kits:
                        signal -= self._verified_repeat_observe_penalty
                        events.append(f"verified_skill:{kit_name}:repeat_invalid")
                        continue
                    if self._verified_plan_skill_bonus > 0.0:
                        signal += self._verified_plan_skill_bonus
                        events.append(f"verified_skill:{kit_name}:first_success")
                        positive_components.append(
                            {
                                "event_key": f"verified_skill:{kit_name}:first_success",
                                "value": float(self._verified_plan_skill_bonus),
                            }
                        )
                    rewarded_skill_kits.add(kit_name)

                for kit_name in sorted(interactions.get("tools_kits", set())):
                    if kit_name not in relevant_kits:
                        signal -= self._verified_wrong_observe_penalty
                        events.append(f"verified_tools:{kit_name}:wrong_observe")
                        continue
                    if kit_name in rewarded_tools_kits:
                        signal -= self._verified_repeat_observe_penalty
                        events.append(f"verified_tools:{kit_name}:repeat_invalid")
                        continue
                    if self._verified_plan_tools_bonus > 0.0:
                        signal += self._verified_plan_tools_bonus
                        events.append(f"verified_tools:{kit_name}:first_success")
                        positive_components.append(
                            {
                                "event_key": f"verified_tools:{kit_name}:first_success",
                                "value": float(self._verified_plan_tools_bonus),
                            }
                        )
                    rewarded_tools_kits.add(kit_name)

            for tool_name in sorted(interactions.get("doc_tools", set()) & plan_tools):
                if tool_name in rewarded_doc_tools:
                    signal -= self._verified_repeat_observe_penalty
                    events.append(f"verified_plan_doc:{tool_name}:repeat_invalid")
                    continue
                if self._verified_plan_doc_bonus > 0.0:
                    signal += self._verified_plan_doc_bonus
                    events.append(f"verified_plan_doc:{tool_name}:first_success")
                    positive_components.append(
                        {
                            "event_key": f"verified_plan_doc:{tool_name}:first_success",
                            "value": float(self._verified_plan_doc_bonus),
                        }
                    )
                skip_prm = True
                rewarded_doc_tools.add(tool_name)

            wrong_doc_tools = sorted(interactions.get("doc_tools", set()) - plan_tools)
            for tool_name in wrong_doc_tools:
                signal -= self._verified_wrong_observe_penalty
                events.append(f"verified_plan_doc:{tool_name}:wrong_observe")

        return {
            "value": float(signal),
            "events": events,
            "skip_prm": bool(skip_prm),
            "plan_step_bonus": float(plan_step_bonus),
            "positive_components": positive_components,
        }

    @staticmethod
    def _classify_truncated_episode_reason(session_meta: dict[str, Any]) -> str | None:
        answer_source = str(session_meta.get("answer_source", "") or "").strip().lower()
        terminal_feedback = str(session_meta.get("terminal_feedback", "") or "").strip().lower()

        if answer_source == "ordinary_failure" or answer_source.startswith("ordinary_failure_"):
            return None
        if answer_source == "max_turns_exhausted" or "maximum assistant turns reached" in terminal_feedback:
            return "max_turns_exhausted"
        if answer_source == "context_limit_exception" or "context limit exceeded" in terminal_feedback:
            return "context_limit_exception"
        if answer_source.startswith("forced_failure_"):
            return answer_source
        return None

    def _compute_truncation_max_step_penalty(
        self,
        *,
        session_meta: dict[str, Any],
        judge_corrected_final_reward: float,
    ) -> tuple[str | None, float]:
        truncation_reason = self._classify_truncated_episode_reason(session_meta)
        if truncation_reason is None:
            return None, 0.0
        if judge_corrected_final_reward <= 0.0:
            return truncation_reason, 0.0
        if self._truncation_max_step_penalty_per_step <= 0.0 or self._truncation_max_step_penalty_steps <= 0:
            return truncation_reason, 0.0
        return (
            truncation_reason,
            self._truncation_max_step_penalty_per_step * float(self._truncation_max_step_penalty_steps),
        )

    def _apply_success_episode_length_penalty(
        self,
        *,
        corrected_final_reward: float,
        pending: dict[int, dict[str, Any]],
    ) -> tuple[float, float, int]:
        length_penalty_turns = len(pending)
        corrected_reward = float(corrected_final_reward)
        if (
            corrected_reward <= 0.0
            or self._success_length_penalty_per_turn <= 0.0
            or length_penalty_turns <= 0
        ):
            return corrected_reward, 0.0, length_penalty_turns

        requested_penalty = self._success_length_penalty_per_turn * float(length_penalty_turns)
        positive_floor = min(corrected_reward, self._success_length_penalty_min_reward)
        adjusted_reward = max(positive_floor, corrected_reward - requested_penalty)
        applied_penalty = max(0.0, corrected_reward - adjusted_reward)
        return float(adjusted_reward), float(applied_penalty), length_penalty_turns

    @staticmethod
    def _count_episode_error_turns(
        pending: dict[int, dict[str, Any]],
        *,
        session_meta: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        counts = {
            "execution_error_count": 0,
            "retry_format_error_count": 0,
            "final_format_error_count": 0,
            "premature_final_answer_retry_count": 0,
            "premature_final_answer_episode_count": 0,
        }
        for td in pending.values():
            next_state_text = str(td.get("_next_state_text", "") or "")
            if _detect_execution_error(next_state_text):
                counts["execution_error_count"] += 1
            if _detect_retry_format_error(next_state_text):
                counts["retry_format_error_count"] += 1
            if _detect_premature_final_answer_retry(next_state_text):
                counts["premature_final_answer_retry_count"] += 1
            if _detect_final_format_error(next_state_text):
                counts["final_format_error_count"] += 1
        if _detect_premature_final_answer_episode(session_meta):
            counts["premature_final_answer_episode_count"] += 1
        return counts

    def _compute_group_normalization_reward(
        self,
        *,
        pre_length_corrected_final_reward: float,
        corrected_final_reward: float,
        pending: dict[int, dict[str, Any]],
        session_meta: dict[str, Any] | None = None,
        apply_quality_penalty: bool = True,
        quality_penalty_group_accuracy: float | None = None,
        quality_penalty_group_accuracy_threshold: float | None = None,
        quality_penalty_group_gate_reason: str | None = None,
    ) -> tuple[float, dict[str, Any]]:
        error_counts = self._count_episode_error_turns(pending, session_meta=session_meta)
        pre_length_source = float(pre_length_corrected_final_reward)
        post_length_source = float(corrected_final_reward)
        premature_final_count = (
            error_counts["premature_final_answer_retry_count"]
            + error_counts["premature_final_answer_episode_count"]
        )
        raw_quality_penalty = (
            error_counts["execution_error_count"] * self._group_normalization_exec_error_penalty
            + error_counts["retry_format_error_count"] * self._group_normalization_retry_format_error_penalty
            + error_counts["final_format_error_count"] * self._group_normalization_final_format_error_penalty
            + premature_final_count * self._group_normalization_premature_final_penalty
        )
        effective_quality_penalty = raw_quality_penalty if apply_quality_penalty else 0.0
        if quality_penalty_group_accuracy_threshold is None:
            quality_penalty_group_accuracy_threshold = (
                self._group_normalization_quality_penalty_group_accuracy_threshold
            )
        if quality_penalty_group_gate_reason is None:
            quality_penalty_group_gate_reason = (
                "group_accuracy_met_threshold"
                if apply_quality_penalty
                else "pending_or_below_group_accuracy_threshold"
            )

        if self._group_normalization_source_mode == "pre_length":
            source = pre_length_source
        elif self._group_normalization_source_mode == "post_length":
            source = post_length_source
        else:
            source = post_length_source - effective_quality_penalty

        return float(source), {
            "mode": self._group_normalization_source_mode,
            "pre_length_source": pre_length_source,
            "post_length_source": post_length_source,
            "quality_adjusted_source": float(post_length_source - effective_quality_penalty),
            "quality_penalty": float(effective_quality_penalty),
            "quality_penalty_raw": float(raw_quality_penalty),
            "quality_penalty_candidate": float(raw_quality_penalty),
            "quality_penalty_applied": bool(
                apply_quality_penalty and raw_quality_penalty > 0.0
            ),
            "quality_penalty_skipped_by_group_accuracy": bool(
                (not apply_quality_penalty)
                and raw_quality_penalty > 0.0
                and "group_accuracy" in str(quality_penalty_group_gate_reason)
            ),
            "quality_penalty_skipped_by_non_success": bool(
                (not apply_quality_penalty)
                and raw_quality_penalty > 0.0
                and "non_success" in str(quality_penalty_group_gate_reason)
            ),
            "quality_penalty_group_accuracy": (
                float(quality_penalty_group_accuracy)
                if quality_penalty_group_accuracy is not None
                else None
            ),
            "quality_penalty_group_accuracy_threshold": float(
                quality_penalty_group_accuracy_threshold
            ),
            "quality_penalty_group_gate_applied": bool(apply_quality_penalty),
            "quality_penalty_group_gate_reason": str(quality_penalty_group_gate_reason),
            "execution_error_count": int(error_counts["execution_error_count"]),
            "retry_format_error_count": int(error_counts["retry_format_error_count"]),
            "final_format_error_count": int(error_counts["final_format_error_count"]),
            "premature_final_answer_retry_count": int(
                error_counts["premature_final_answer_retry_count"]
            ),
            "premature_final_answer_episode_count": int(
                error_counts["premature_final_answer_episode_count"]
            ),
            "premature_final_answer_count": int(premature_final_count),
            "execution_error_penalty_per_turn": float(self._group_normalization_exec_error_penalty),
            "retry_format_error_penalty_per_turn": float(
                self._group_normalization_retry_format_error_penalty
            ),
            "final_format_error_penalty_per_turn": float(
                self._group_normalization_final_format_error_penalty
            ),
            "premature_final_penalty_per_occurrence": float(
                self._group_normalization_premature_final_penalty
            ),
        }

    def _apply_success_length_penalty_group_gate(
        self,
        prepared_sessions: list[dict[str, Any]],
        *,
        group_correct_count: int | None = None,
        group_size: int | None = None,
    ) -> None:
        if not prepared_sessions:
            return
        observed = (
            max(1, int(group_size))
            if group_size is not None
            else len(prepared_sessions)
        )
        correct_count = (
            max(0, int(group_correct_count))
            if group_correct_count is not None
            else sum(
                1
                for prepared in prepared_sessions
                if float(prepared.get("pre_length_corrected_final_reward", 0.0) or 0.0) > 0.0
            )
        )
        correct_count = min(correct_count, observed)
        group_accuracy = float(correct_count) / float(observed) if observed > 0 else 0.0
        threshold = float(self._success_length_penalty_group_accuracy_threshold)
        quality_threshold = float(
            self._group_normalization_quality_penalty_group_accuracy_threshold
        )

        for prepared in prepared_sessions:
            session_id = str(prepared.get("session_id", ""))
            pending = prepared.get("pending") or {}
            session_meta = self._session_metadata.get(session_id)
            if session_meta is None:
                session_meta = prepared.get("session_meta_snapshot")
            if not isinstance(session_meta, dict):
                session_meta = {}
            pre_length_corrected_final_reward = float(
                prepared.get("pre_length_corrected_final_reward", 0.0) or 0.0
            )
            (
                candidate_corrected_final_reward,
                candidate_penalty,
                success_length_penalty_turns,
            ) = self._apply_success_episode_length_penalty(
                corrected_final_reward=pre_length_corrected_final_reward,
                pending=pending,
            )
            corrected_final_reward = float(candidate_corrected_final_reward)
            success_length_penalty = float(candidate_penalty)
            if candidate_penalty > 0.0:
                item_gate_reason = "correct_episode_no_group_accuracy_gate"
            elif pre_length_corrected_final_reward <= 0.0:
                item_gate_reason = "non_success_episode"
            else:
                item_gate_reason = "disabled_or_zero_length_penalty"
            quality_penalty_success_eligible = pre_length_corrected_final_reward > 0.0
            quality_gate_reason = (
                "correct_episode_no_group_accuracy_gate"
                if quality_penalty_success_eligible
                else "non_success_episode"
            )

            (
                group_normalization_reward,
                group_normalization_source_details,
            ) = self._compute_group_normalization_reward(
                pre_length_corrected_final_reward=pre_length_corrected_final_reward,
                corrected_final_reward=corrected_final_reward,
                pending=pending,
                session_meta=session_meta,
                apply_quality_penalty=quality_penalty_success_eligible,
                quality_penalty_group_accuracy=group_accuracy,
                quality_penalty_group_accuracy_threshold=quality_threshold,
                quality_penalty_group_gate_reason=quality_gate_reason,
            )

            prepared["corrected_final_reward"] = float(corrected_final_reward)
            prepared["success_length_penalty"] = float(success_length_penalty)
            prepared["success_length_penalty_turns"] = int(success_length_penalty_turns)
            prepared["success_length_penalty_per_turn"] = float(self._success_length_penalty_per_turn)
            prepared["success_length_penalty_candidate"] = float(candidate_penalty)
            prepared["success_length_penalty_candidate_corrected_final_reward"] = float(
                candidate_corrected_final_reward
            )
            prepared["success_length_penalty_group_accuracy"] = float(group_accuracy)
            prepared["success_length_penalty_group_accuracy_threshold"] = float(threshold)
            prepared["success_length_penalty_group_correct_count"] = int(correct_count)
            prepared["success_length_penalty_group_size"] = int(observed)
            prepared["success_length_penalty_group_gate_applied"] = bool(
                candidate_penalty > 0.0
            )
            prepared["success_length_penalty_group_gate_reason"] = item_gate_reason
            prepared["group_normalization_reward"] = float(group_normalization_reward)
            prepared["group_normalization_source_details"] = copy.deepcopy(
                group_normalization_source_details
            )
            prepared["group_normalization_quality_penalty_group_accuracy"] = float(
                group_accuracy
            )
            prepared["group_normalization_quality_penalty_group_accuracy_threshold"] = float(
                quality_threshold
            )
            prepared["group_normalization_quality_penalty_group_gate_applied"] = bool(
                quality_penalty_success_eligible
            )
            prepared["group_normalization_quality_penalty_group_gate_reason"] = (
                quality_gate_reason
            )
            prepared["group_normalization_quality_penalty_success_eligible"] = bool(
                quality_penalty_success_eligible
            )

            session_meta["final_reward_corrected"] = float(corrected_final_reward)
            session_meta["final_reward_group_normalization_source"] = float(
                group_normalization_reward
            )
            session_meta["final_reward_group_normalization_source_details"] = copy.deepcopy(
                group_normalization_source_details
            )
            session_meta["final_reward_group_normalization_source_mode"] = str(
                group_normalization_source_details.get("mode")
            )
            session_meta["final_reward_group_normalization_pre_length_source"] = float(
                group_normalization_source_details.get(
                    "pre_length_source",
                    pre_length_corrected_final_reward,
                )
            )
            session_meta["final_reward_group_normalization_post_length_source"] = float(
                group_normalization_source_details.get(
                    "post_length_source",
                    corrected_final_reward,
                )
            )
            session_meta["final_reward_group_normalization_quality_penalty"] = float(
                group_normalization_source_details.get("quality_penalty", 0.0)
            )
            session_meta["final_reward_group_normalization_quality_penalty_raw"] = float(
                group_normalization_source_details.get("quality_penalty_raw", 0.0)
            )
            session_meta["final_reward_group_normalization_quality_penalty_applied"] = bool(
                group_normalization_source_details.get("quality_penalty_applied", False)
            )
            session_meta[
                "final_reward_group_normalization_quality_penalty_skipped_by_group_accuracy"
            ] = bool(
                group_normalization_source_details.get(
                    "quality_penalty_skipped_by_group_accuracy",
                    False,
                )
            )
            session_meta[
                "final_reward_group_normalization_quality_penalty_group_accuracy"
            ] = group_normalization_source_details.get("quality_penalty_group_accuracy")
            session_meta[
                "final_reward_group_normalization_quality_penalty_group_accuracy_threshold"
            ] = group_normalization_source_details.get(
                "quality_penalty_group_accuracy_threshold"
            )
            session_meta[
                "final_reward_group_normalization_quality_penalty_group_gate_applied"
            ] = bool(
                group_normalization_source_details.get(
                    "quality_penalty_group_gate_applied",
                    False,
                )
            )
            session_meta[
                "final_reward_group_normalization_quality_penalty_group_gate_reason"
            ] = group_normalization_source_details.get("quality_penalty_group_gate_reason")
            session_meta["final_reward_group_normalization_execution_error_count"] = int(
                group_normalization_source_details.get("execution_error_count", 0)
            )
            session_meta["final_reward_group_normalization_retry_format_error_count"] = int(
                group_normalization_source_details.get("retry_format_error_count", 0)
            )
            session_meta["final_reward_group_normalization_final_format_error_count"] = int(
                group_normalization_source_details.get("final_format_error_count", 0)
            )
            session_meta[
                "final_reward_group_normalization_premature_final_answer_retry_count"
            ] = int(group_normalization_source_details.get("premature_final_answer_retry_count", 0))
            session_meta[
                "final_reward_group_normalization_premature_final_answer_episode_count"
            ] = int(group_normalization_source_details.get("premature_final_answer_episode_count", 0))
            session_meta["final_reward_group_normalization_premature_final_answer_count"] = int(
                group_normalization_source_details.get("premature_final_answer_count", 0)
            )
            session_meta["success_length_penalty"] = float(success_length_penalty)
            session_meta["success_length_penalty_turns"] = int(success_length_penalty_turns)
            session_meta["success_length_penalty_per_turn"] = float(
                self._success_length_penalty_per_turn
            )
            session_meta["success_length_penalty_candidate"] = float(candidate_penalty)
            session_meta["success_length_penalty_candidate_corrected_final_reward"] = float(
                candidate_corrected_final_reward
            )
            session_meta["success_length_penalty_group_accuracy"] = float(group_accuracy)
            session_meta["success_length_penalty_group_accuracy_threshold"] = float(threshold)
            session_meta["success_length_penalty_group_correct_count"] = int(correct_count)
            session_meta["success_length_penalty_group_size"] = int(observed)
            session_meta["success_length_penalty_group_gate_applied"] = bool(
                candidate_penalty > 0.0
            )
            session_meta["success_length_penalty_group_gate_reason"] = item_gate_reason
            session_meta["final_reward_group_normalization_quality_penalty_success_eligible"] = bool(
                quality_penalty_success_eligible
            )

            if candidate_penalty > 0.0:
                logger.info(
                    "[GRPO] session=%s successful episode length penalty applied without group-accuracy gate: "
                    "group_accuracy=%.4f configured_threshold=%.4f turns=%d per_turn=%.4f "
                    "penalty=%.4f pre_length_corrected=%.4f final_corrected=%.4f",
                    session_id,
                    group_accuracy,
                    threshold,
                    success_length_penalty_turns,
                    self._success_length_penalty_per_turn,
                    success_length_penalty,
                    pre_length_corrected_final_reward,
                    corrected_final_reward,
                )

    def _get_final_reward_group_key(self, session_meta: dict[str, Any]) -> tuple[Any, Any]:
        epoch_id = session_meta.get("epoch_id")
        group_id = session_meta.get("group_id")
        question_id = self._normalize_question_id(session_meta.get("question_id"), group_id)
        return (epoch_id, question_id)

    def _get_zero_accuracy_baseline_groups(
        self,
        group_key: tuple[Any, Any],
    ) -> list[list[dict[str, Any]]]:
        if not self._zero_accuracy_resample_enabled:
            return []
        return copy.deepcopy(self._zero_accuracy_baseline_history.get(group_key, []))

    @staticmethod
    def _flatten_zero_accuracy_baseline_groups(
        groups: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        flattened: list[dict[str, Any]] = []
        for group in groups:
            flattened.extend(copy.deepcopy(item) for item in group)
        return flattened

    def _update_zero_accuracy_baseline_history(
        self,
        *,
        group_key: tuple[Any, Any],
        prepared_sessions: list[dict[str, Any]],
        original_correct_count: int,
        is_partial_flush: bool,
    ) -> None:
        if not self._zero_accuracy_resample_enabled or is_partial_flush:
            return
        if original_correct_count >= self._zero_accuracy_min_correct:
            if self._zero_accuracy_baseline_history.pop(group_key, None) is not None:
                logger.info(
                    "[GRPO] zero-accuracy baseline cleared after non-zero group key=%s",
                    group_key,
                )
            return

        existing = self._zero_accuracy_baseline_history.setdefault(group_key, [])
        if len(existing) + 1 >= self._zero_accuracy_max_attempts:
            self._zero_accuracy_baseline_history.pop(group_key, None)
            logger.info(
                "[GRPO] zero-accuracy baseline cleared after max attempts key=%s attempts=%d",
                group_key,
                self._zero_accuracy_max_attempts,
            )
            return

        baseline_group: list[dict[str, Any]] = []
        for item in prepared_sessions:
            baseline_item = copy.deepcopy(item)
            baseline_item["zero_accuracy_resample_baseline_only"] = True
            baseline_group.append(baseline_item)
        existing.append(baseline_group)
        logger.info(
            "[GRPO] zero-accuracy baseline stored key=%s attempts=%d/%d baseline_sessions=%d",
            group_key,
            len(existing),
            self._zero_accuracy_max_attempts,
            sum(len(group) for group in existing),
        )

    def _enqueue_grouped_session_eval(self, session_id: str, final_reward: float, pending: dict[int, dict[str, Any]]) -> None:
        session_meta = self._session_metadata.get(session_id)
        if session_meta is None:
            session_meta = copy.deepcopy(prepared.get("session_meta_snapshot") or {})
        if not isinstance(session_meta, dict):
            session_meta = {}
        group_key = self._get_final_reward_group_key(session_meta)
        ready_batches: list[list[dict[str, Any]]] = []
        buffered_count = 0

        with self._epoch_state_lock:
            bucket = self._pending_grouped_session_evals.setdefault(group_key, [])
            bucket.append(
                {
                    "session_id": session_id,
                    "final_reward": float(final_reward),
                    "pending": pending,
                }
            )
            buffered_count = len(bucket)
            while len(bucket) >= self._final_reward_group_size:
                ready_batch = bucket[: self._final_reward_group_size]
                del bucket[: self._final_reward_group_size]
                ready_batches.append(ready_batch)
                if not bucket:
                    self._pending_grouped_session_evals.pop(group_key, None)
                    break
            if self._defer_reward_evaluation and ready_batches:
                for ready_batch in ready_batches:
                    self._deferred_grouped_session_eval_batches.append(
                        (group_key, ready_batch, False)
                    )
                ready_batches = []

        logger.info(
            "[GRPO] buffered grouped final-reward session=%s key=%s size=%d/%d",
            session_id,
            group_key,
            buffered_count,
            self._final_reward_group_size,
        )

        for ready_batch in ready_batches:
            if self._group_sync_enabled and self.submission_enabled.is_set():
                self.submission_enabled.clear()
                logger.info(
                    "[GRPO] group-sync paused submission after ready group key=%s size=%d",
                    group_key,
                    len(ready_batch),
                )
            self._track_session_eval_task(
                self._evaluate_session_group(
                    group_key=group_key,
                    grouped_sessions=ready_batch,
                    is_partial_flush=False,
                )
            )

    def _flush_pending_grouped_session_evals(self) -> bool:
        batches_to_flush: list[tuple[tuple[Any, Any], list[dict[str, Any]], bool]] = []
        with self._epoch_state_lock:
            if self._deferred_grouped_session_eval_batches:
                batches_to_flush.extend(self._deferred_grouped_session_eval_batches)
                self._deferred_grouped_session_eval_batches = []
            if not self._pending_grouped_session_evals and not batches_to_flush:
                return False
            for group_key, grouped_sessions in list(self._pending_grouped_session_evals.items()):
                if grouped_sessions:
                    is_partial = len(grouped_sessions) < self._final_reward_group_size
                    batches_to_flush.append((group_key, grouped_sessions[:], is_partial))
            self._pending_grouped_session_evals.clear()

        for group_key, grouped_sessions, is_partial in batches_to_flush:
            logger.info(
                "[GRPO] flushing %s final-reward group key=%s with %d session(s)",
                "partial" if is_partial else "full",
                group_key,
                len(grouped_sessions),
            )
            self._track_session_eval_task(
                self._evaluate_session_group(
                    group_key=group_key,
                    grouped_sessions=grouped_sessions,
                    is_partial_flush=is_partial,
                )
            )
        return bool(batches_to_flush)

    def _get_teacher_context_limit(self) -> int | None:
        """Best-effort resolution of the max context budget for distillation teacher prompts.

        Different SLIME backends expose different argument names.  GRPO runs on
        the rollout stack, so `rollout_max_context_len` is the primary source.
        """
        for env_name in ("OPENCLAW_TEACHER_CONTEXT_LIMIT", "OPENCLAW_PRM_CONTEXT_LENGTH", "OPENCLAW_PRM_CONTEXT_LIMIT"):
            raw = os.getenv(env_name, "").strip()
            if not raw:
                continue
            try:
                value = int(raw)
            except ValueError:
                logger.warning("[GRPO] invalid %s=%r ignored", env_name, raw)
                continue
            if value > 0:
                return value
        prm_limit = getattr(self, "_prm_context_limit", None)
        if prm_limit is not None:
            try:
                value = int(prm_limit)
            except (TypeError, ValueError):
                value = 0
            if value > 0:
                return value
        for attr in (
            "prm_context_length",
            "rollout_max_context_len",
            "eval_max_context_len",
            "sglang_context_length",
            "context_length",
            "max_seq_len",
            "seq_length",
            "max_position_embeddings",
        ):
            value = getattr(self.args, attr, None)
            if value is None:
                continue
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                continue
            if ivalue > 0:
                return ivalue
        return None

    def _get_train_sample_max_total_tokens(self) -> int | None:
        """Resolve a hard safety cap for prompt+response tokens submitted to training."""
        raw = os.getenv("GRPO_MAX_TRAIN_SAMPLE_TOKENS", "").strip()
        if raw:
            try:
                value = int(raw)
            except ValueError:
                logger.warning("[GRPO] invalid GRPO_MAX_TRAIN_SAMPLE_TOKENS=%r ignored", raw)
            else:
                if value > 0:
                    return value
        for attr in (
            "rollout_max_context_len",
            "sglang_context_length",
            "eval_max_context_len",
            "context_length",
            "max_seq_len",
            "seq_length",
            "max_position_embeddings",
        ):
            value = getattr(self.args, attr, None)
            if value is None:
                continue
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                continue
            if ivalue > 0:
                return ivalue
        return None

    def _allow_training_sample_submission(
        self,
        *,
        session_id: str,
        group_id: int,
        prompt_ids: list[int],
        response_ids: list[int],
        mode: str,
    ) -> bool:
        max_total_tokens = self._get_train_sample_max_total_tokens()
        if max_total_tokens is None:
            return True
        prompt_len = len(prompt_ids)
        response_len = len(response_ids)
        total_len = prompt_len + response_len
        if total_len <= max_total_tokens:
            return True
        logger.warning(
            "[GRPO] dropping oversize %s sample: session=%s group_id=%s prompt_tokens=%d "
            "response_tokens=%d total_tokens=%d > max_total_tokens=%d",
            mode,
            session_id,
            group_id,
            prompt_len,
            response_len,
            total_len,
            max_total_tokens,
        )
        return False

    def _init_audit_file(self, path: str, label: str):
        if not path:
            return
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        open(path, "w", encoding="utf-8").close()
        logger.info("[GRPO] %s file initialized (cleared): %s", label, path)

    def _append_jsonl(self, path: str, payload: dict[str, Any]):
        if not self._audit_enabled or not path:
            return
        with self._audit_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _normalize_question_id(self, question_id: Any, group_id: Any) -> Any:
        if question_id not in (None, ""):
            return question_id
        if group_id not in (None, ""):
            return group_id
        return None

    def _get_success_replay_key_for_prepared(
        self,
        prepared: dict[str, Any],
    ) -> tuple[str, str] | None:
        stage = _normalize_curriculum_stage(prepared.get("curriculum_stage"))
        if not stage:
            return None

        session_id = str(prepared.get("session_id") or "")
        session_meta = self._session_metadata.get(session_id)
        if session_meta is None:
            session_meta = prepared.get("session_meta_snapshot")
        if not isinstance(session_meta, dict):
            session_meta = {}

        question_id = self._normalize_question_id(
            session_meta.get("question_id"),
            session_meta.get("group_id", prepared.get("group_id")),
        )
        if question_id in (None, ""):
            return None
        return str(stage), str(question_id)

    def _remember_success_replay_candidate(self, prepared: dict[str, Any]) -> None:
        if not self._success_replay_enabled:
            return
        if bool(prepared.get("experience_replay_anchor")):
            return
        corrected_reward = float(
            prepared.get(
                "pre_length_corrected_final_reward",
                prepared.get("corrected_final_reward", 0.0),
            )
            or 0.0
        )
        if corrected_reward <= float(self._success_replay_min_corrected_reward):
            return

        replay_key = self._get_success_replay_key_for_prepared(prepared)
        if replay_key is None:
            return

        session_id = str(prepared.get("session_id") or "")
        session_meta = copy.deepcopy(self._session_metadata.get(session_id, {}))
        self._success_replay_counter += 1
        cached_prepared = copy.deepcopy(prepared)
        cached_prepared["session_meta_snapshot"] = session_meta
        cached_prepared["experience_replay_cached_sequence"] = int(
            self._success_replay_counter
        )
        cached_prepared["experience_replay_cached_at"] = time.time()
        self._success_replay_cache[replay_key] = {
            "replay_key": list(replay_key),
            "stage": replay_key[0],
            "question_id": replay_key[1],
            "source_session_id": session_id,
            "source_group_id": prepared.get("group_id"),
            "source_epoch_id": session_meta.get("epoch_id"),
            "cached_sequence": int(self._success_replay_counter),
            "cached_at": time.time(),
            "prepared": cached_prepared,
        }
        logger.info(
            "[GRPO] cached success replay candidate stage=%s question_id=%s "
            "source_session=%s corrected=%.4f cache_size=%d",
            replay_key[0],
            replay_key[1],
            session_id,
            corrected_reward,
            len(self._success_replay_cache),
        )

    def _build_success_replay_entry(
        self,
        *,
        prepared_sessions: list[dict[str, Any]],
        original_correct_count: int,
        original_group_size: int,
        group_key: tuple[Any, Any],
    ) -> dict[str, Any] | None:
        if not self._success_replay_enabled or self._success_replay_mode not in {
            "anchor",
            "replace_one",
        }:
            return None
        if not prepared_sessions or original_group_size <= 0:
            return None
        if self._success_replay_only_all_wrong and original_correct_count != 0:
            return None

        replay_key = self._get_success_replay_key_for_prepared(prepared_sessions[0])
        if replay_key is None:
            return None
        for prepared in prepared_sessions[1:]:
            item_key = self._get_success_replay_key_for_prepared(prepared)
            if item_key != replay_key:
                logger.warning(
                    "[GRPO] success replay anchor skipped because group has mixed "
                    "stage/question keys: first=%s current=%s group_key=%s",
                    replay_key,
                    item_key,
                    group_key,
                )
                return None
        cached = self._success_replay_cache.get(replay_key)
        if not cached:
            return None

        anchor = copy.deepcopy(cached.get("prepared") or {})
        if not anchor:
            return None

        replay_mode = str(self._success_replay_mode)
        is_anchor = replay_mode == "anchor"
        is_replacement = replay_mode == "replace_one"
        source_session_id = str(cached.get("source_session_id") or anchor.get("session_id") or "")
        anchor_session_id = (
            f"success_replay_{replay_mode}::{replay_key[0]}::{replay_key[1]}::"
            f"{int(cached.get('cached_sequence') or 0)}"
        )
        current_group_id = prepared_sessions[0].get("group_id")
        original_group_accuracy = (
            float(original_correct_count) / float(original_group_size)
            if original_group_size > 0
            else 0.0
        )
        anchor.update(
            {
                "session_id": anchor_session_id,
                "group_id": current_group_id,
                "experience_replay_used": True,
                "experience_replay_anchor": bool(is_anchor),
                "experience_replay_replacement": bool(is_replacement),
                "experience_replay_mode": replay_mode,
                "experience_replay_metrics_excluded": True,
                "experience_replay_submits_samples": bool(is_replacement),
                "experience_replay_force_recompute_log_probs": bool(is_replacement),
                "experience_replay_source_session_id": source_session_id,
                "experience_replay_source_group_id": cached.get("source_group_id"),
                "experience_replay_source_epoch_id": cached.get("source_epoch_id"),
                "experience_replay_cached_sequence": cached.get("cached_sequence"),
                "experience_replay_cached_at": cached.get("cached_at"),
                "experience_replay_stage": replay_key[0],
                "experience_replay_question_id": replay_key[1],
                "experience_replay_original_group_correct_count": int(original_correct_count),
                "experience_replay_original_group_size": int(original_group_size),
                "experience_replay_original_group_accuracy": float(original_group_accuracy),
                "experience_replay_group_key": list(group_key),
            }
        )
        session_meta_snapshot = copy.deepcopy(anchor.get("session_meta_snapshot") or {})
        session_meta_snapshot.update(
            {
                "session_id": anchor_session_id,
                "group_id": current_group_id,
                "question_id": replay_key[1],
                "curriculum_stage": replay_key[0],
                "experience_replay_used": True,
                "experience_replay_anchor": bool(is_anchor),
                "experience_replay_replacement": bool(is_replacement),
                "experience_replay_mode": replay_mode,
                "experience_replay_metrics_excluded": True,
                "experience_replay_submits_samples": bool(is_replacement),
                "experience_replay_force_recompute_log_probs": bool(is_replacement),
                "experience_replay_source_session_id": source_session_id,
                "experience_replay_original_group_correct_count": int(original_correct_count),
                "experience_replay_original_group_size": int(original_group_size),
                "experience_replay_original_group_accuracy": float(original_group_accuracy),
            }
        )
        anchor["session_meta_snapshot"] = session_meta_snapshot
        logger.info(
            "[GRPO] using success replay %s for all-wrong group key=%s "
            "stage=%s question_id=%s source_session=%s original_accuracy=%.4f",
            replay_mode,
            group_key,
            replay_key[0],
            replay_key[1],
            source_session_id,
            original_group_accuracy,
        )
        return anchor

    def _select_success_replay_replacement_index(
        self,
        prepared_sessions: list[dict[str, Any]],
    ) -> int | None:
        if not prepared_sessions:
            return None
        candidates: list[tuple[float, float, int, int]] = []
        for idx, prepared in enumerate(prepared_sessions):
            corrected = float(
                prepared.get(
                    "pre_length_corrected_final_reward",
                    prepared.get("corrected_final_reward", 0.0),
                )
                or 0.0
            )
            if corrected > 0.0:
                continue
            group_source = float(
                prepared.get(
                    "group_normalization_reward",
                    prepared.get("corrected_final_reward", corrected),
                )
                or 0.0
            )
            candidates.append((group_source, corrected, -len(prepared.get("pending") or {}), idx))
        if not candidates:
            return None
        candidates.sort()
        return int(candidates[0][3])

    def _attach_success_replay_metadata(
        self,
        prepared_sessions: list[dict[str, Any]],
        *,
        replay_anchor: dict[str, Any] | None,
        original_correct_count: int,
        original_group_size: int,
        normalization_group_size: int,
    ) -> None:
        original_group_accuracy = (
            float(original_correct_count) / float(original_group_size)
            if original_group_size > 0
            else 0.0
        )
        for prepared in prepared_sessions:
            is_replay_entry = bool(
                prepared.get("experience_replay_anchor")
                or prepared.get("experience_replay_replacement")
            )
            prepared["experience_replay_used"] = replay_anchor is not None
            prepared["experience_replay_mode"] = (
                str(replay_anchor.get("experience_replay_mode") or "anchor")
                if replay_anchor is not None
                else "none"
            )
            prepared["experience_replay_metrics_excluded"] = bool(
                prepared.get("experience_replay_metrics_excluded", False)
            )
            prepared["experience_replay_submits_samples"] = bool(
                is_replay_entry and prepared.get("experience_replay_submits_samples", False)
            )
            prepared["experience_replay_force_recompute_log_probs"] = bool(
                is_replay_entry
                and prepared.get("experience_replay_force_recompute_log_probs", False)
            )
            prepared["experience_replay_original_group_correct_count"] = int(
                original_correct_count
            )
            prepared["experience_replay_original_group_size"] = int(original_group_size)
            prepared["experience_replay_original_group_accuracy"] = float(
                original_group_accuracy
            )
            prepared["experience_replay_normalization_group_size"] = int(
                normalization_group_size
            )
            if replay_anchor is not None:
                prepared["experience_replay_source_session_id"] = replay_anchor.get(
                    "experience_replay_source_session_id"
                )
                prepared["experience_replay_stage"] = replay_anchor.get(
                    "experience_replay_stage"
                )
                prepared["experience_replay_question_id"] = replay_anchor.get(
                    "experience_replay_question_id"
                )
                prepared["experience_replay_cached_sequence"] = replay_anchor.get(
                    "experience_replay_cached_sequence"
                )

    def _build_turn_audit_record(
        self,
        *,
        session_id: str,
        session_meta: dict[str, Any],
        turn_num: int,
        turn_data: dict[str, Any],
        next_state_text: str,
        next_state_role: str,
        final_reward_training: float,
        prm_local_step_score_raw: float,
        local_step_score: float,
        verified_signal: float,
        verified_signal_raw_before_group_decay: float,
        verified_signal_group_decay: float,
        verified_signal_group_decay_details: list[dict[str, Any]],
        verified_events: list[str],
        prm_skipped_for_verified: bool,
        turn_total_reward_unscaled: float,
        turn_total_reward: float,
        prm_votes: list[int | None] | None,
        distill_result: dict[str, Any],
        is_exec_error: bool,
        is_retry_format_error: bool,
        is_missing_action_retry: bool,
        is_premature_final_answer_retry: bool,
        is_premature_final_answer_episode: bool,
        is_final_format_error: bool,
        forbidden_codeblock_output_reason: str | None,
        plan_step_bonus: float,
        plan_bonus_events: list[str],
        progress_info: dict[str, Any],
        train_sample_drop_reason: str | None,
        reward_mode: str,
        turn_action_category: str,
        turn_reward_scale: float,
        stage_reward_counterfactuals: dict[str, Any],
        confirmed_error_turn_reward_ceiling_applied: bool,
        wrong_final_answer_turn_min_penalty_applied: bool,
        premature_final_terminal_min_reward_applied: bool,
        is_recovery_turn_after_last_error: bool,
        last_confirmed_error_turn: int | None,
        recovery_advantage_floor_applied: bool,
        recovery_advantage_floor_original_reward: float | None,
    ) -> dict[str, Any]:
        group_id = session_meta.get("group_id", self._session_group_ids.get(session_id))
        question_id = self._normalize_question_id(session_meta.get("question_id"), group_id)
        reward_source = "custom_prm"
        if reward_mode == "pure_grpo_episode_reward_broadcast":
            reward_source = "pure_grpo_episode_reward_broadcast"
        elif is_final_format_error:
            reward_source = "final_format_error"
        elif is_premature_final_answer_retry:
            reward_source = "premature_final_answer_retry"
        elif is_retry_format_error:
            reward_source = "retry_format_error"
        elif forbidden_codeblock_output_reason:
            reward_source = forbidden_codeblock_output_reason
        elif is_exec_error:
            reward_source = "execution_error"
        elif bool(turn_data.get("_next_state_is_terminal_feedback", False)) and is_premature_final_answer_episode:
            reward_source = "premature_final_answer_terminal"
        elif bool(turn_data.get("_next_state_is_terminal_feedback", False)):
            reward_source = "terminal_final_reward_only"
        elif prm_skipped_for_verified:
            reward_source = "verified_signal_direct"

        return {
            "record_type": "turn_audit",
            "timestamp": time.time(),
            "session_id": session_id,
            "group_id": group_id,
            "question_id": question_id,
            "is_eval": bool(session_meta.get("is_eval", False)),
            "turn": turn_num,
            "messages": copy.deepcopy(turn_data.get("messages", [])),
            "tools": copy.deepcopy(turn_data.get("tools")),
            "runtime_call_audit": copy.deepcopy(turn_data.get("_runtime_call_audit", [])),
            "code_exec_index": turn_data.get("_code_exec_index"),
            "prompt_text": turn_data.get("prompt_text", ""),
            "response_text": turn_data.get("response_text", ""),
            "response_finish_reason": turn_data.get("response_finish_reason"),
            "prompt_truncation": copy.deepcopy(turn_data.get("prompt_truncation")),
            "prompt_token_count": len(turn_data.get("prompt_ids", [])),
            "response_token_count": len(turn_data.get("response_ids", [])),
            "response_logprob_count": len(turn_data.get("response_logprobs", [])),
            "next_state_text": next_state_text,
            "next_state_role": next_state_role,
            "next_state_is_synthetic_terminal": bool(turn_data.get("_next_state_is_terminal_feedback", False)),
            "terminal_feedback": turn_data.get("_terminal_feedback", ""),
            "final_answer": session_meta.get("final_answer"),
            "answer_format_ok": session_meta.get("answer_format_ok"),
            "answer_source": session_meta.get("answer_source"),
            "gt_answer_letter": session_meta.get("gt_answer_letter"),
            "original_final_reward": session_meta.get("original_final_reward"),
            "final_reward_judge_corrected": session_meta.get("final_reward_judge_corrected"),
            "final_reward_progress_corrected": session_meta.get("final_reward_progress_corrected"),
            "final_reward_pre_length_penalty": session_meta.get("final_reward_pre_length_penalty"),
            "final_reward": final_reward_training,
            "final_reward_corrected": session_meta.get("final_reward_corrected"),
            "final_reward_group_normalized": session_meta.get("final_reward_group_normalized"),
            "final_reward_group_normalization_source": session_meta.get("final_reward_group_normalization_source"),
            "final_reward_group_normalization_source_mode": session_meta.get(
                "final_reward_group_normalization_source_mode"
            ),
            "final_reward_group_normalization_source_details": copy.deepcopy(
                session_meta.get("final_reward_group_normalization_source_details")
            ),
            "final_reward_group_normalization_pre_length_source": session_meta.get(
                "final_reward_group_normalization_pre_length_source"
            ),
            "final_reward_group_normalization_post_length_source": session_meta.get(
                "final_reward_group_normalization_post_length_source"
            ),
            "final_reward_group_normalization_quality_penalty": session_meta.get(
                "final_reward_group_normalization_quality_penalty"
            ),
            "final_reward_group_normalization_quality_penalty_raw": session_meta.get(
                "final_reward_group_normalization_quality_penalty_raw"
            ),
            "final_reward_group_normalization_quality_penalty_applied": session_meta.get(
                "final_reward_group_normalization_quality_penalty_applied"
            ),
            "final_reward_group_normalization_quality_penalty_skipped_by_group_accuracy": session_meta.get(
                "final_reward_group_normalization_quality_penalty_skipped_by_group_accuracy"
            ),
            "final_reward_group_normalization_quality_penalty_group_accuracy": session_meta.get(
                "final_reward_group_normalization_quality_penalty_group_accuracy"
            ),
            "final_reward_group_normalization_quality_penalty_group_accuracy_threshold": session_meta.get(
                "final_reward_group_normalization_quality_penalty_group_accuracy_threshold"
            ),
            "final_reward_group_normalization_quality_penalty_group_gate_applied": session_meta.get(
                "final_reward_group_normalization_quality_penalty_group_gate_applied"
            ),
            "final_reward_group_normalization_quality_penalty_group_gate_reason": session_meta.get(
                "final_reward_group_normalization_quality_penalty_group_gate_reason"
            ),
            "final_reward_group_normalization_execution_error_count": session_meta.get(
                "final_reward_group_normalization_execution_error_count"
            ),
            "final_reward_group_normalization_retry_format_error_count": session_meta.get(
                "final_reward_group_normalization_retry_format_error_count"
            ),
            "final_reward_group_normalization_final_format_error_count": session_meta.get(
                "final_reward_group_normalization_final_format_error_count"
            ),
            "final_reward_group_normalization_premature_final_answer_retry_count": session_meta.get(
                "final_reward_group_normalization_premature_final_answer_retry_count"
            ),
            "final_reward_group_normalization_premature_final_answer_episode_count": session_meta.get(
                "final_reward_group_normalization_premature_final_answer_episode_count"
            ),
            "final_reward_group_normalization_premature_final_answer_count": session_meta.get(
                "final_reward_group_normalization_premature_final_answer_count"
            ),
            "final_reward_training": session_meta.get("final_reward_training"),
            "final_reward_raw_group_decay": copy.deepcopy(
                session_meta.get("final_reward_raw_group_decay", {})
            ),
            "final_reward_raw_group_decay_enabled": session_meta.get(
                "final_reward_raw_group_decay_enabled"
            ),
            "final_reward_raw_group_decay_applied": session_meta.get(
                "final_reward_raw_group_decay_applied"
            ),
            "final_reward_raw_group_decay_kind": session_meta.get(
                "final_reward_raw_group_decay_kind"
            ),
            "final_reward_raw_group_decay_scale": session_meta.get(
                "final_reward_raw_group_decay_scale"
            ),
            "final_reward_raw_group_decay_count": session_meta.get(
                "final_reward_raw_group_decay_count"
            ),
            "final_reward_raw_group_decay_group_size": session_meta.get(
                "final_reward_raw_group_decay_group_size"
            ),
            "final_reward_raw_component_before_decay": session_meta.get(
                "final_reward_raw_component_before_decay"
            ),
            "final_reward_raw_component_after_decay": session_meta.get(
                "final_reward_raw_component_after_decay"
            ),
            "final_reward_group_bonus_component": session_meta.get(
                "final_reward_group_bonus_component"
            ),
            "final_reward_sign_clamp_applied": session_meta.get(
                "final_reward_sign_clamp_applied"
            ),
            "final_reward_group_size_realized": session_meta.get(
                "final_reward_group_size_realized"
            ),
            "final_reward_normalization_group_size": session_meta.get(
                "final_reward_normalization_group_size"
            ),
            "experience_replay": {
                "used": bool(session_meta.get("experience_replay_used", False)),
                "anchor": bool(session_meta.get("experience_replay_anchor", False)),
                "replacement": bool(
                    session_meta.get("experience_replay_replacement", False)
                ),
                "mode": session_meta.get("experience_replay_mode"),
                "metrics_excluded": bool(
                    session_meta.get("experience_replay_metrics_excluded", False)
                ),
                "submits_samples": bool(
                    session_meta.get("experience_replay_submits_samples", False)
                ),
                "force_recompute_log_probs": bool(
                    session_meta.get("experience_replay_force_recompute_log_probs", False)
                ),
                "replaced_by_success": bool(
                    session_meta.get("experience_replay_replaced_by_success", False)
                ),
                "replaced_session_id": session_meta.get(
                    "experience_replay_replaced_session_id"
                ),
                "source_session_id": session_meta.get(
                    "experience_replay_source_session_id"
                ),
                "source_group_id": session_meta.get("experience_replay_source_group_id"),
                "source_epoch_id": session_meta.get("experience_replay_source_epoch_id"),
                "cached_sequence": session_meta.get(
                    "experience_replay_cached_sequence"
                ),
                "stage": session_meta.get("experience_replay_stage"),
                "question_id": session_meta.get("experience_replay_question_id"),
                "original_group_correct_count": session_meta.get(
                    "experience_replay_original_group_correct_count"
                ),
                "original_group_size": session_meta.get(
                    "experience_replay_original_group_size"
                ),
                "original_group_accuracy": session_meta.get(
                    "experience_replay_original_group_accuracy"
                ),
                "normalization_group_size": session_meta.get(
                    "experience_replay_normalization_group_size"
                ),
            },
            "pure_grpo_episode_reward_only": bool(
                session_meta.get("pure_grpo_episode_reward_only", False)
            ),
            "curriculum_stage": session_meta.get("curriculum_stage"),
            "curriculum_reward_profile": copy.deepcopy(session_meta.get("curriculum_reward_profile")),
            "final_reward_raw_scale_effective": session_meta.get("final_reward_raw_scale_effective"),
            "final_reward_group_bonus_scale_effective": session_meta.get("final_reward_group_bonus_scale_effective"),
            "episode_truncation_reason": session_meta.get("episode_truncation_reason"),
            "truncation_max_step_penalty": session_meta.get("truncation_max_step_penalty"),
            "success_length_penalty": session_meta.get("success_length_penalty"),
            "success_length_penalty_turns": session_meta.get("success_length_penalty_turns"),
            "success_length_penalty_per_turn": session_meta.get("success_length_penalty_per_turn"),
            "success_length_penalty_candidate": session_meta.get("success_length_penalty_candidate"),
            "success_length_penalty_candidate_corrected_final_reward": session_meta.get(
                "success_length_penalty_candidate_corrected_final_reward"
            ),
            "success_length_penalty_group_accuracy": session_meta.get(
                "success_length_penalty_group_accuracy"
            ),
            "success_length_penalty_group_accuracy_threshold": session_meta.get(
                "success_length_penalty_group_accuracy_threshold"
            ),
            "success_length_penalty_group_correct_count": session_meta.get(
                "success_length_penalty_group_correct_count"
            ),
            "success_length_penalty_group_size": session_meta.get(
                "success_length_penalty_group_size"
            ),
            "success_length_penalty_group_gate_applied": session_meta.get(
                "success_length_penalty_group_gate_applied"
            ),
            "success_length_penalty_group_gate_reason": session_meta.get(
                "success_length_penalty_group_gate_reason"
            ),
            "episode_groundedness_score": session_meta.get("episode_groundedness_score"),
            "episode_groundedness_votes": session_meta.get("episode_groundedness_votes"),
            "episode_groundedness_raw_texts": session_meta.get("episode_groundedness_raw_texts"),
            "prm_local_step_score_raw": prm_local_step_score_raw,
            "local_step_score": local_step_score,
            "execution_error_turn_penalty": (
                float(self._execution_error_turn_penalty)
                if is_exec_error
                and not is_retry_format_error
                and not is_final_format_error
                and not bool(turn_data.get("_next_state_is_terminal_feedback", False))
                else 0.0
            ),
            "wrong_final_answer_turn_min_penalty": float(
                self._wrong_final_answer_turn_min_penalty
            ),
            "wrong_final_answer_turn_min_penalty_applied": bool(
                wrong_final_answer_turn_min_penalty_applied
            ),
            "premature_final_answer_retry": bool(is_premature_final_answer_retry),
            "premature_final_answer_episode": bool(is_premature_final_answer_episode),
            "premature_final_retry_reward": float(self._premature_final_retry_reward),
            "premature_final_terminal_min_reward": float(
                self._premature_final_terminal_min_reward
            ),
            "premature_final_terminal_min_reward_applied": bool(
                premature_final_terminal_min_reward_applied
            ),
            "confirmed_error_turn": bool(
                is_exec_error
                or is_retry_format_error
                or is_final_format_error
                or forbidden_codeblock_output_reason
            ),
            "confirmed_error_turn_reward_ceiling": float(
                self._confirmed_error_turn_reward_ceiling
            ),
            "confirmed_error_turn_reward_ceiling_applied": bool(
                confirmed_error_turn_reward_ceiling_applied
            ),
            "recovery_turn_after_last_error": bool(is_recovery_turn_after_last_error),
            "last_confirmed_error_turn": last_confirmed_error_turn,
            "recovery_advantage_floor_enabled": bool(
                self._recovery_advantage_floor_enabled
            ),
            "recovery_advantage_floor": float(self._recovery_advantage_floor),
            "recovery_advantage_final_correct_only": bool(
                self._recovery_advantage_final_correct_only
            ),
            "recovery_advantage_floor_applied": bool(
                recovery_advantage_floor_applied
            ),
            "recovery_advantage_floor_original_reward": (
                float(recovery_advantage_floor_original_reward)
                if recovery_advantage_floor_original_reward is not None
                else None
            ),
            "verified_signal": verified_signal,
            "verified_signal_raw_before_group_decay": verified_signal_raw_before_group_decay,
            "verified_signal_group_decay": verified_signal_group_decay,
            "verified_signal_group_decay_details": copy.deepcopy(verified_signal_group_decay_details),
            "verified_events": list(verified_events),
            "prm_skipped_for_verified": bool(prm_skipped_for_verified),
            "plan_step_bonus": plan_step_bonus,
            "plan_bonus_events": list(plan_bonus_events),
            "plan_progress": {
                "progress_mode": session_meta.get("progress_mode", "ordered_plan_tools"),
                "ordered_plan_tools": copy.deepcopy(session_meta.get("ordered_plan_tools", [])),
                "ordered_dataflow_steps": copy.deepcopy(session_meta.get("ordered_dataflow_steps", [])),
                "progress_ratio_before": float(progress_info.get("progress_ratio_before", 0.0) or 0.0),
                "progress_ratio_after": float(progress_info.get("progress_ratio_after", 0.0) or 0.0),
                "completed_plan_tools_after": list(progress_info.get("completed_plan_tools_after", [])),
                "remaining_plan_tools_after": list(progress_info.get("remaining_plan_tools_after", [])),
                "out_of_order_calls": list(progress_info.get("out_of_order_calls", [])),
            },
            "train_sample_drop_reason": train_sample_drop_reason,
            "pure_grpo_original_train_sample_drop_reason": turn_data.get(
                "_pure_grpo_original_train_sample_drop_reason"
            ),
            "train_sample_eligible": train_sample_drop_reason is None,
            "reward_mode": reward_mode,
            "turn_action_category": turn_action_category,
            "turn_reward_scale": float(turn_reward_scale),
            "total_reward_unscaled": turn_total_reward_unscaled,
            "total_reward": turn_total_reward,
            "stage_reward_counterfactuals": copy.deepcopy(stage_reward_counterfactuals),
            "reward_source": reward_source,
            "prm_votes": prm_votes,
            "hint_accepted": bool(distill_result.get("accepted")),
            "hint_text": distill_result.get("hint", ""),
            "hint_votes": distill_result.get("votes"),
            "hint_reference_plan_used": bool(distill_result.get("hint_reference_plan_used", False)),
            "teacher_reference_plan_used": bool(distill_result.get("teacher_reference_plan_used", False)),
            "teacher_logprob_len": len(distill_result.get("teacher_log_probs") or []),
            "teacher_topk_len": len(distill_result.get("teacher_topk_log_probs") or []),
            "error_flags": {
                "exec_error": is_exec_error,
                "retry_format_error": is_retry_format_error,
                "missing_action_retry": is_missing_action_retry,
                "premature_final_answer_retry": is_premature_final_answer_retry,
                "premature_final_answer_episode": is_premature_final_answer_episode,
                "final_format_error": is_final_format_error,
                "forbidden_codeblock_output": bool(forbidden_codeblock_output_reason),
            },
            "forbidden_codeblock_output_reason": forbidden_codeblock_output_reason,
            "session_stats": {
                "total_turns": session_meta.get("total_turns"),
                "code_exec_count": session_meta.get("code_exec_count"),
                "elapsed_seconds": session_meta.get("elapsed_seconds"),
                "prompt_tokens": session_meta.get("prompt_tokens"),
                "completion_tokens": session_meta.get("completion_tokens"),
                "total_tokens": session_meta.get("total_tokens"),
            },
            "plan": copy.deepcopy(session_meta.get("plan")),
            "plan_tools": copy.deepcopy(session_meta.get("plan_tools", [])),
            "submission_mode": "distill" if distill_result.get("accepted") else "rl_only",
        }

    def _append_turn_audit_record(self, payload: dict[str, Any]):
        self._append_jsonl(self._audit_file, payload)

    def _append_session_audit_record(self, payload: dict[str, Any]):
        self._append_jsonl(self._session_audit_file, payload)

    def _append_negative_judge_audit_record(self, payload: dict[str, Any]):
        self._append_jsonl(self._negative_judge_audit_file, payload)

    def _apply_prm_chat_template(self, messages: list[dict[str, str]]) -> str:
        if not self._prm_tokenizer:
            return "\n".join(m["content"] for m in messages)
        if self._episode_groundedness_disable_thinking:
            try:
                return self._prm_tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                pass
        return self._prm_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _mark_session_finalized(self, session_id: str) -> None:
        if not session_id:
            return
        with self._epoch_state_lock:
            self._finalizing_session_ids.discard(session_id)
            self._finalized_session_ids.add(session_id)

    def _get_train_sample_drop_reason(
        self,
        turn_data: dict[str, Any],
        *,
        is_last_turn: bool,
    ) -> str | None:
        preset_drop_reason = turn_data.get("_train_sample_drop_reason")
        if preset_drop_reason:
            return str(preset_drop_reason)
        next_state_text = str(turn_data.get("_next_state_text", "") or "")
        if _detect_missing_action_retry(next_state_text):
            return "missing_action_retry"
        if _detect_response_length_truncation(turn_data):
            return "response_length_truncated"
        if is_last_turn and _detect_prompt_truncation(turn_data):
            return "prompt_context_truncated_last_turn"
        return None

    def _compute_ordered_plan_progress_annotations(
        self,
        *,
        pending: dict[int, dict[str, Any]],
        ordered_plan_tools: list[str],
    ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
        sorted_turns = sorted(pending.keys())
        annotations: dict[int, dict[str, Any]] = {
            turn_num: {
                "bonus": 0.0,
                "events": [],
                "progress_ratio_before": 0.0,
                "progress_ratio_after": 0.0,
                "completed_plan_tools_after": [],
                "remaining_plan_tools_after": list(ordered_plan_tools),
                "out_of_order_calls": [],
            }
            for turn_num in sorted_turns
        }

        total_tools = len(ordered_plan_tools)
        if total_tools == 0:
            return annotations, {
                "ordered_plan_tools": list(ordered_plan_tools),
                "completed_plan_tools": [],
                "remaining_plan_tools": list(ordered_plan_tools),
                "progress_ratio": 0.0,
                "completed_count": 0,
                "total_count": total_tools,
                "progress_budget": float(self._plan_progress_budget),
                "out_of_order_calls": [],
                "pending_candidates": [],
            }

        per_tool_bonus = self._plan_progress_budget / total_tools if self._plan_progress_budget > 0.0 else 0.0
        cursor = 0
        completed_tools: list[str] = []
        pending_candidates: list[dict[str, Any]] = []
        out_of_order_calls: list[dict[str, Any]] = []

        for turn_num in sorted_turns:
            ann = annotations[turn_num]
            ann["progress_ratio_before"] = len(completed_tools) / total_tools
            td = pending[turn_num]
            response_text = str(td.get("response_text", "") or "")
            next_state_text = str(td.get("_next_state_text", "") or "")
            call_events = _extract_earth_agent_call_events(response_text)
            turn_eligible = not (
                _detect_execution_error(next_state_text)
                or _detect_retry_format_error(next_state_text)
                or _detect_final_format_error(next_state_text)
                or _detect_response_length_truncation(td)
                or bool(td.get("_next_state_is_terminal_feedback", False))
                or _detect_forbidden_codeblock_output(response_text) is not None
            )

            if turn_eligible and cursor < total_tools and call_events:
                observed_output_success = _looks_like_nonempty_success_output(next_state_text)
                observed_output_paths = (
                    set(_extract_observed_output_paths(next_state_text))
                    if len(call_events) == 1
                    else set()
                )

                for event in call_events:
                    if cursor < total_tools and pending_candidates:
                        match_idx = _find_matching_progress_candidate_index(event, pending_candidates)
                        if match_idx is not None:
                            candidate = pending_candidates.pop(match_idx)
                            expected_candidate_tool = ordered_plan_tools[cursor]
                            if candidate["tool_name"] == expected_candidate_tool:
                                annotations[candidate["turn_num"]]["bonus"] += per_tool_bonus
                                annotations[candidate["turn_num"]]["events"].append(
                                    f"ordered_progress_reward:{candidate['tool_name']}:confirmed_by_turn_{turn_num}"
                                )
                                ann["events"].append(
                                    f"ordered_progress_confirmed_prior:{candidate['tool_name']}"
                                )
                                completed_tools.append(candidate["tool_name"])
                                cursor += 1
                                pending_candidates.clear()

                    if cursor >= total_tools:
                        break

                    expected_tool = ordered_plan_tools[cursor]
                    tool_name = str(event.get("tool_name") or "")
                    if tool_name == expected_tool:
                        if cursor == total_tools - 1:
                            if observed_output_success:
                                ann["bonus"] += per_tool_bonus
                                ann["events"].append(
                                    f"ordered_progress_reward:{tool_name}:final_tool"
                                )
                                completed_tools.append(tool_name)
                                cursor += 1
                                pending_candidates.clear()
                            else:
                                ann["events"].append(
                                    f"ordered_progress_skipped:{tool_name}:empty_or_invalid_output"
                                )
                        else:
                            assigned_names = set(event.get("assigned_names") or [])
                            if assigned_names or observed_output_paths:
                                pending_candidates.append(
                                    {
                                        "tool_name": tool_name,
                                        "turn_num": turn_num,
                                        "assigned_names": assigned_names,
                                        "output_paths": set(observed_output_paths),
                                    }
                                )
                                ann["events"].append(
                                    f"ordered_progress_pending:{tool_name}"
                                )
                            else:
                                ann["events"].append(
                                    f"ordered_progress_skipped:{tool_name}:missing_assign_or_observed_paths"
                                )
                    elif tool_name in ordered_plan_tools[cursor + 1 :]:
                        ann["out_of_order_calls"].append(tool_name)
                        ann["events"].append(
                            f"ordered_progress_out_of_order:{tool_name}:expected:{expected_tool}"
                        )
                        out_of_order_calls.append(
                            {
                                "turn_num": turn_num,
                                "tool_name": tool_name,
                                "expected_tool": expected_tool,
                            }
                        )

            ann["progress_ratio_after"] = len(completed_tools) / total_tools
            ann["completed_plan_tools_after"] = list(completed_tools)
            ann["remaining_plan_tools_after"] = list(ordered_plan_tools[cursor:])

        return annotations, {
            "ordered_plan_tools": list(ordered_plan_tools),
            "completed_plan_tools": list(completed_tools),
            "remaining_plan_tools": list(ordered_plan_tools[cursor:]),
            "progress_ratio": (len(completed_tools) / total_tools) if total_tools > 0 else 0.0,
            "completed_count": len(completed_tools),
            "total_count": total_tools,
            "progress_budget": float(self._plan_progress_budget),
            "out_of_order_calls": out_of_order_calls,
            "pending_candidates": [
                {
                    "tool_name": candidate["tool_name"],
                    "turn_num": candidate["turn_num"],
                }
                for candidate in pending_candidates
            ],
        }

    def _compute_gt_dataflow_progress_annotations(
        self,
        *,
        pending: dict[int, dict[str, Any]],
        dataflow_steps: list[dict[str, Any]],
        terminal_task_success: bool,
    ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
        eligible_turn_runtime_records: dict[int, list[dict[str, Any]]] = {}
        execution_error_turns: set[int] = set()
        for turn_num in sorted(pending.keys()):
            td = pending[turn_num]
            response_text = str(td.get("response_text", "") or "")
            next_state_text = str(td.get("_next_state_text", "") or "")
            has_execution_error = _detect_execution_error(next_state_text)
            if has_execution_error:
                execution_error_turns.add(int(turn_num))
            turn_eligible = not (
                _detect_retry_format_error(next_state_text)
                or _detect_final_format_error(next_state_text)
                or _detect_response_length_truncation(td)
                or bool(td.get("_next_state_is_terminal_feedback", False))
                or _detect_forbidden_codeblock_output(response_text) is not None
            )
            if not turn_eligible:
                eligible_turn_runtime_records[int(turn_num)] = []
                continue
            eligible_turn_runtime_records[int(turn_num)] = [
                dict(record)
                for record in (td.get("_runtime_call_audit") or [])
                if isinstance(record, dict)
            ]

        annotations, summary = _shared_compute_gt_dataflow_progress_annotations_by_turn(
            copy.deepcopy(dataflow_steps),
            eligible_turn_runtime_records,
            terminal_task_success=terminal_task_success,
            progress_budget=float(self._plan_progress_budget),
        )
        discount_multiplier = float(self._dataflow_exec_error_progress_bonus_multiplier)
        if execution_error_turns and discount_multiplier < 1.0:
            for turn_num in sorted(execution_error_turns):
                ann = annotations.get(turn_num)
                if not isinstance(ann, dict):
                    continue
                events = [str(event) for event in (ann.get("events") or [])]
                if not any(event.startswith("dataflow_reward:") for event in events):
                    continue
                original_bonus = float(ann.get("bonus", 0.0) or 0.0)
                if original_bonus <= 0.0:
                    continue
                discounted_bonus = original_bonus * discount_multiplier
                ann["bonus"] = discounted_bonus
                ann["events"] = events + [
                    (
                        "dataflow_exec_error_bonus_discount:"
                        f"{discount_multiplier:.4g}:{original_bonus:.6g}->{discounted_bonus:.6g}"
                    )
                ]
        return annotations, summary

    def _append_terminal_feedback_patch_record(
        self,
        *,
        session_id: str,
        turn_num: int,
        terminal_feedback: str,
        terminal_feedback_role: str,
        final_reward: float,
    ):
        if not self._record_file:
            return
        session_meta = self._session_metadata.get(session_id)
        if session_meta is None:
            session_meta = copy.deepcopy(prepared.get("session_meta_snapshot") or {})
        if not isinstance(session_meta, dict):
            session_meta = {}
        payload = {
            "record_type": "terminal_feedback_patch",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": session_id,
            "group_id": session_meta.get("group_id", self._session_group_ids.get(session_id)),
            "question_id": self._normalize_question_id(
                session_meta.get("question_id"),
                session_meta.get("group_id", self._session_group_ids.get(session_id)),
            ),
            "turn": turn_num,
            "final_reward": final_reward,
            "next_state": {
                "role": terminal_feedback_role,
                "content": terminal_feedback,
            },
        }
        with self._record_lock:
            with open(self._record_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _track_session_eval_task(self, coro: Any):
        with self._epoch_state_lock:
            self._active_session_eval_count += 1

        async def runner():
            try:
                await coro
            finally:
                with self._epoch_state_lock:
                    self._active_session_eval_count -= 1

        self._safe_create_task(runner())

    def is_epoch_idle(self) -> bool:
        with self._epoch_state_lock:
            active_requests = self._active_request_count
            active_session_evals = self._active_session_eval_count
            has_grouped_sessions = bool(self._pending_grouped_session_evals)
            has_deferred_batches = bool(self._deferred_grouped_session_eval_batches)
        if self._defer_reward_evaluation and (
            has_grouped_sessions or has_deferred_batches
        ):
            return active_requests == 0 and active_session_evals == 0 and not self._pending_turn_data
        if active_requests == 0 and active_session_evals == 0 and not self._pending_turn_data and has_grouped_sessions:
            self._flush_pending_grouped_session_evals()
            return False
        return (
            active_requests == 0
            and active_session_evals == 0
            and not self._pending_turn_data
            and not has_grouped_sessions
            and not has_deferred_batches
        )

    def is_group_sync_flush_ready(self) -> bool:
        """Return whether the current ready group can be handed to training.

        In group-sync mode we intentionally pause submissions after one reward
        group becomes ready.  Paused in-flight sessions may leave partial
        entries in _pending_turn_data until submissions resume after the weight
        update, so requiring full epoch idleness here can deadlock.
        """
        with self._epoch_state_lock:
            return self._active_request_count == 0 and self._active_session_eval_count == 0

    def get_reward_eval_status(self) -> dict[str, Any]:
        with self._epoch_state_lock:
            pending_group_count = len(self._pending_grouped_session_evals)
            pending_session_count = sum(
                len(grouped_sessions)
                for grouped_sessions in self._pending_grouped_session_evals.values()
            )
            deferred_batch_count = len(self._deferred_grouped_session_eval_batches)
            deferred_session_count = sum(
                len(grouped_sessions)
                for _, grouped_sessions, _ in self._deferred_grouped_session_eval_batches
            )
            active_requests = self._active_request_count
            active_session_evals = self._active_session_eval_count
        return {
            "defer_reward_evaluation": bool(self._defer_reward_evaluation),
            "active_requests": int(active_requests),
            "active_session_evals": int(active_session_evals),
            "pending_turn_sessions": int(len(self._pending_turn_data)),
            "pending_group_count": int(pending_group_count),
            "pending_session_count": int(pending_session_count),
            "deferred_batch_count": int(deferred_batch_count),
            "deferred_session_count": int(deferred_session_count),
        }

    async def _handle_request(
        self,
        body: dict[str, Any],
        session_id: str,
        turn_type: str,
        session_done: bool,
    ) -> dict[str, Any]:
        """Override handler to intercept group_id and override parent behavior."""
        with self._epoch_state_lock:
            self._active_request_count += 1
        try:
            # Grab custom fields injected by run_agent.py extra_body
            group_id_val = body.get("group_id")
            question_id_val = body.get("question_id")
            epoch_id_val = body.get("epoch_id")
            choices_val = body.get("choices")
            choice_shuffle_val = body.get("choice_shuffle")
            if body.get("session_done"):
                session_done = True
            if session_done:
                with self._epoch_state_lock:
                    if session_id in self._finalized_session_ids or session_id in self._finalizing_session_ids:
                        logger.warning(
                            "[GRPO] duplicate session_done ignored for session=%s "
                            "(finalizing=%s finalized=%s)",
                            session_id,
                            session_id in self._finalizing_session_ids,
                            session_id in self._finalized_session_ids,
                        )
                        return {
                            "status": "duplicate_session_done_ignored",
                            "session_id": session_id,
                        }
                    self._finalizing_session_ids.add(session_id)
            if group_id_val is not None:
                try:
                    self._session_group_ids[session_id] = int(group_id_val)
                except ValueError:
                    import hashlib

                    self._session_group_ids[session_id] = int(hashlib.md5(str(group_id_val).encode()).hexdigest()[:8], 16)

            session_meta = self._session_metadata.setdefault(session_id, {"session_id": session_id})
            if group_id_val is not None:
                session_meta["group_id"] = group_id_val
            if question_id_val is not None:
                session_meta["question_id"] = question_id_val
            if epoch_id_val is not None:
                session_meta["epoch_id"] = epoch_id_val
            if isinstance(choices_val, list):
                session_meta["choices"] = copy.deepcopy(choices_val)
            if isinstance(choice_shuffle_val, dict):
                session_meta["choice_shuffle"] = copy.deepcopy(choice_shuffle_val)
            plan_val = body.get("plan")
            if plan_val is not None:
                normalized_plan = _normalize_reference_plan_payload(plan_val)
                if normalized_plan is not None:
                    session_meta["plan"] = normalized_plan
            plan_tools_val = body.get("plan_tools")
            if plan_tools_val is not None:
                session_meta["plan_tools"] = _normalize_plan_tools(plan_tools_val)
            toolkit_val = body.get("toolkit")
            if toolkit_val is not None:
                session_meta["toolkit"] = _normalize_toolkit_mapping(toolkit_val)
            gt_code_val = body.get("gt_code")
            if gt_code_val is not None:
                session_meta["gt_code"] = str(gt_code_val)
                session_meta["gt_dataflow_steps"] = _extract_gt_dataflow_steps(
                    session_meta["gt_code"],
                    plan_tools=session_meta.get("plan_tools"),
                    toolkit=session_meta.get("toolkit"),
                    pre_computed_steps=body.get("gt_dataflow_steps"),
                )
            curriculum_stage_val = _normalize_curriculum_stage(body.get("curriculum_stage"))
            if curriculum_stage_val is not None:
                session_meta["curriculum_stage"] = curriculum_stage_val
            curriculum_reward_profile = _normalize_curriculum_reward_profile(
                body.get("curriculum_reward_profile")
            )
            if curriculum_reward_profile is not None:
                session_meta["curriculum_reward_profile"] = curriculum_reward_profile
            session_meta["is_eval"] = bool(body.get("is_eval", session_meta.get("is_eval", False)))
            previous_code_execution = body.get("previous_code_execution")
            if turn_type == "main" and previous_code_execution:
                prev_turn_num = self._turn_counts.get(session_id, 0)
                prev_turn_data = self._pending_turn_data.get(session_id, {}).get(prev_turn_num)
                if prev_turn_data is not None:
                    prev_turn_data["_runtime_call_audit"] = copy.deepcopy(
                        previous_code_execution.get("earth_agent_runtime_calls", [])
                    )
                    prev_turn_data["_code_exec_index"] = previous_code_execution.get("code_exec_index")

            final_reward = float(body.get("final_reward", 0.0))
            terminal_feedback = str(body.get("terminal_feedback", "") or "")
            terminal_feedback_role = str(body.get("terminal_feedback_role", "user") or "user")
            if session_done:
                session_meta.update(
                    {
                        "final_reward": final_reward,
                        "terminal_feedback": terminal_feedback,
                        "terminal_feedback_role": terminal_feedback_role,
                        "answer_format_ok": body.get("answer_format_ok"),
                        "final_answer": body.get("final_answer"),
                        "gt_answer_letter": body.get("gt_answer_letter"),
                        "total_turns": body.get("total_turns"),
                        "code_exec_count": body.get("code_exec_count"),
                        "elapsed_seconds": body.get("elapsed_seconds"),
                        "prompt_tokens": body.get("prompt_tokens"),
                        "completion_tokens": body.get("completion_tokens"),
                        "total_tokens": body.get("total_tokens"),
                        "answer_source": body.get("answer_source"),
                    }
                )

            # Call parent mapping logic
            result = await super()._handle_request(body, session_id, turn_type, session_done)

            if session_done:
                logger.info("[GRPO] session_done triggered for session=%s with final_reward=%s", session_id, final_reward)
                # Pop pending turns synchronously to avoid race conditions with cleanup
                pending = self._pending_turn_data.pop(session_id, {})
                if pending and terminal_feedback:
                    last_turn_num = max(pending.keys())
                    last_turn = pending[last_turn_num]
                    if not last_turn.get("_next_state_text"):
                        last_turn["_next_state_text"] = terminal_feedback
                        last_turn["_next_state_role"] = terminal_feedback_role
                        last_turn["_next_state_is_terminal_feedback"] = True
                        last_turn["_terminal_feedback"] = terminal_feedback
                        self._append_terminal_feedback_patch_record(
                            session_id=session_id,
                            turn_num=last_turn_num,
                            terminal_feedback=terminal_feedback,
                            terminal_feedback_role=terminal_feedback_role,
                            final_reward=final_reward,
                        )
                        logger.info(
                            "[GRPO] injected synthetic terminal feedback for session=%s turn=%d",
                            session_id,
                            last_turn_num,
                        )
                if (
                    pending
                    and str(session_meta.get("answer_source") or "").strip().lower()
                    == "ordinary_failure_missing_action"
                ):
                    last_turn_num = max(pending.keys())
                    last_turn = pending[last_turn_num]
                    last_turn["_train_sample_drop_reason"] = "missing_action_terminal"
                    logger.info(
                        "[GRPO] session=%s turn=%d marked drop_from_training "
                        "because episode terminated on missing_action",
                        session_id,
                        last_turn_num,
                    )
                # If this is an eval run, do NOT evaluate PRM/distillation or push to training batch.
                if not body.get("is_eval", False):
                    if self._final_reward_group_size > 1:
                        self._enqueue_grouped_session_eval(session_id, final_reward, pending)
                    else:
                        self._track_session_eval_task(self._evaluate_entire_session(session_id, final_reward, pending))
                else:
                    logger.info("[GRPO] Evaluation session=%s completed. Bypassing training buffers.", session_id)
                    _eval_meta = copy.deepcopy(session_meta)
                    for _key in (
                        "plan", "plan_tools", "toolkit", "gt_code", "gt_dataflow_steps",
                        "curriculum_stage", "curriculum_reward_profile",
                    ):
                        _eval_meta.pop(_key, None)
                    self._append_session_audit_record(
                        {
                            "record_type": "session_audit",
                            "timestamp": time.time(),
                            **_eval_meta,
                            "session_id": session_id,
                            "group_id": session_meta.get("group_id", group_id_val),
                            "question_id": self._normalize_question_id(session_meta.get("question_id"), session_meta.get("group_id", group_id_val)),
                            "turn_count_collected": len(pending),
                            "mode": "eval_only",
                        }
                    )
                    self._mark_session_finalized(session_id)
                    self._session_metadata.pop(session_id, None)
                    self._session_group_ids.pop(session_id, None)

            return result
        finally:
            with self._epoch_state_lock:
                self._active_request_count -= 1

    def _fire_distill_task(
        self,
        session_id: str,
        turn_num: int,
        turn_data: dict[str, Any],
        next_state: dict[str, Any],
    ):
        """Override parent method to DISABLE immediate evaluation.
        We simply store the next_state to be processed at session_done.
        """
        if next_state:
            turn_data["_next_state_text"] = _flatten_message_content(next_state.get("content"))
            turn_data["_next_state_role"] = next_state.get("role", "user")
            turn_data["_next_state_is_terminal_feedback"] = False
        else:
            turn_data["_next_state_text"] = ""
            turn_data["_next_state_role"] = "user"
            turn_data["_next_state_is_terminal_feedback"] = False
            
        logger.info("[GRPO] Buffered turn=%d session=%s for deferred evaluation.", turn_num, session_id)
        # We DELIBERATELY DO NOT call super()._fire_distill_task and DO NOT create self._prm_tasks entries.

    def _maybe_submit_ready_samples(
        self,
        session_id: str,
        force_drop_without_next_state: bool = False,
    ):
        """Override to NO-OP.
        Because we defer all processing to `_evaluate_entire_session`, we don't 
        want the parent class auto-submitting un-evaluated turns prematurely.
        """
        # We explicitly do NOTHING here so _evaluate_entire_session can process the data.
        pass

    async def _query_custom_prm(
        self,
        messages: list[dict[str, Any]],
        response_text: str,
        next_state_text: str,
        final_reward: float,
        future_context_text: str,
        reference_plan: object = None,
    ) -> tuple[float | None, list[int | None]]:
        """Run the custom PRM with majority voting."""
        if not getattr(self, "_prm_enabled", False):
            return None, []

        prm_msgs = _build_custom_prm_prompt(
            messages,
            response_text,
            next_state_text,
            final_reward,
            future_context_text,
            reference_plan=reference_plan,
        )
        if self._prm_tokenizer:
            prm_prompt = self._prm_tokenizer.apply_chat_template(prm_msgs, tokenize=False, add_generation_prompt=True)
        else:
            prm_prompt = "\n".join(m["content"] for m in prm_msgs)

        async with self._teacher_lp_semaphore:
            votes = await asyncio.gather(
                *[self._query_prm_eval_once(prm_prompt, i) for i in range(self._prm_m)]
            )
        score = _majority_vote(votes, tie_value=0.0)
        return score, votes

    async def _judge_episode_groundedness(
        self,
        session_id: str,
        pending: dict[int, dict[str, Any]],
        session_meta: dict[str, Any],
        original_final_reward: float,
    ) -> tuple[float, float | None, list[int | None] | None, list[str]]:
        if not self._episode_groundedness_check_enabled:
            return original_final_reward, None, None, []
        if not getattr(self, "_prm_enabled", False):
            return original_final_reward, None, None, []
        if original_final_reward <= 0.0:
            return original_final_reward, None, None, []
        if not pending:
            return original_final_reward, None, None, []
        if not bool(session_meta.get("answer_format_ok", False)):
            return original_final_reward, None, None, []

        last_turn_num = max(pending.keys())
        last_turn = pending[last_turn_num]
        final_answer = str(session_meta.get("final_answer", "") or last_turn.get("response_text", ""))
        terminal_feedback = str(session_meta.get("terminal_feedback", "") or last_turn.get("_terminal_feedback", ""))
        judge_msgs = _build_episode_groundedness_prompt(
            last_turn["messages"],
            last_turn.get("response_text", ""),
            final_answer,
            terminal_feedback,
            choices=session_meta.get("choices"),
        )
        judge_prompt = self._apply_prm_chat_template(judge_msgs)

        async with self._teacher_lp_semaphore:
            raw_results = await asyncio.gather(
                *[self._query_prm_eval_once(judge_prompt, i, return_raw=True) for i in range(self._prm_m)]
            )
        votes: list[int | None] = []
        raw_texts: list[str] = []
        for score, raw_text in raw_results:
            votes.append(score)
            raw_texts.append(raw_text)
        groundedness_score = _majority_vote(votes, tie_value=0.0)
        corrected_final_reward = original_final_reward
        if groundedness_score is not None and groundedness_score < 0:
            corrected_final_reward = self._episode_guess_penalty_reward
            self._append_negative_judge_audit_record(
                {
                    "record_type": "negative_episode_groundedness_judge",
                    "timestamp": time.time(),
                    "session_id": session_id,
                    "group_id": session_meta.get("group_id"),
                    "question_id": self._normalize_question_id(
                        session_meta.get("question_id"),
                        session_meta.get("group_id"),
                    ),
                    "epoch_id": session_meta.get("epoch_id"),
                    "final_answer": final_answer,
                    "choices": copy.deepcopy(session_meta.get("choices")),
                    "choice_shuffle": copy.deepcopy(session_meta.get("choice_shuffle")),
                    "gt_answer_letter": session_meta.get("gt_answer_letter"),
                    "answer_format_ok": session_meta.get("answer_format_ok"),
                    "original_final_reward": float(original_final_reward),
                    "corrected_final_reward": float(corrected_final_reward),
                    "episode_groundedness_score": groundedness_score,
                    "episode_groundedness_votes": [
                        vote if vote is not None else "fail" for vote in votes
                    ],
                    "episode_groundedness_raw_texts": raw_texts,
                    "judge_messages": judge_msgs,
                    "judge_prompt": judge_prompt,
                    "terminal_feedback": terminal_feedback,
                    "final_step_response": last_turn.get("response_text", ""),
                    "turn_count_collected": len(pending),
                    "prm_m": self._prm_m,
                    "prm_temperature": self._prm_temperature,
                    "disable_thinking_requested": self._episode_groundedness_disable_thinking,
                }
            )

        logger.info(
            "[GRPO] session=%s episode groundedness votes=%s -> score=%s, final_reward %.1f -> %.1f",
            session_id,
            [vote if vote is not None else "fail" for vote in votes],
            groundedness_score,
            original_final_reward,
            corrected_final_reward,
        )
        return corrected_final_reward, groundedness_score, votes, raw_texts

    async def _run_distill_hint_judge(self, session_id: str, turn_num: int, turn_data: dict, next_state_text: str, next_state_role: str) -> dict:
        """Run the Hint Judge and fetch Teacher logprobs (standard OpenClaw distillation behavior)."""
        if not getattr(self, "_prm_enabled", False):
            return {
                "accepted": False,
                "votes": [],
                "hint": "",
                "skipped_reason": "prm_disabled",
            }

        session_meta = self._session_metadata.get(session_id, {})
        reference_plan = session_meta.get("plan")
        judge_msgs = _build_hint_judge_messages_with_history(
            turn_data["messages"],
            turn_data["response_text"],
            next_state_text,
            next_state_role,
            reference_plan=reference_plan,
        )
        if self._prm_tokenizer:
            judge_prompt = self._prm_tokenizer.apply_chat_template(judge_msgs, tokenize=False, add_generation_prompt=True)
        else:
            judge_prompt = "\n".join(m["content"] for m in judge_msgs)

        votes = await asyncio.gather(*[self._query_judge_once(judge_prompt, i) for i in range(self._prm_m)])
        selected = _select_best_hint(votes)
        
        if selected is None:
            logger.info(
                "%s[GRPO] session=%s turn=%d no valid hint (votes=%s)%s",
                _CYAN,
                session_id,
                turn_num,
                [v.get("score", "fail") for v in votes],
                _RESET,
            )
            self._append_prm_record(
                {
                    "session_id": session_id,
                    "turn": turn_num,
                    "accepted": False,
                    "hint": "",
                    "hint_reference_plan_used": bool(reference_plan),
                    "votes": votes,
                }
            )
            return {"accepted": False, "votes": votes, "hint": "", "hint_reference_plan_used": bool(reference_plan)}

        try:
            messages = turn_data["messages"]
            tools = turn_data["tools"]
            hint_text = selected["hint"]
            teacher_hint_text = _augment_hint_with_reference_plan(hint_text, reference_plan)

            enhanced_messages = _append_hint_to_messages(messages, teacher_hint_text)
            norm_msgs = _normalize_messages_for_template(enhanced_messages)
            prompt_text = self.tokenizer.apply_chat_template(
                norm_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
            )
            enhanced_full_text = prompt_text + turn_data["response_text"]
            enhanced_ids = self.tokenizer(enhanced_full_text, add_special_tokens=False)["input_ids"]
            response_len = len(turn_data["response_ids"])

            teacher_context_limit = self._get_teacher_context_limit()
            if teacher_context_limit is not None and len(enhanced_ids) > teacher_context_limit:
                logger.info(
                    "[GRPO] session=%s turn=%d hint prompt too long (%d > %d), dropping distillation sample",
                    session_id,
                    turn_num,
                    len(enhanced_ids),
                    teacher_context_limit,
                )
                return {"accepted": False, "votes": votes, "hint": hint_text}

            teacher_lps = await self._compute_teacher_log_probs(enhanced_ids, response_len)
            result = {
                "accepted": True,
                "hint": hint_text,
                "hint_reference_plan_used": bool(reference_plan),
                "teacher_reference_plan_used": bool(reference_plan),
                "teacher_log_probs": teacher_lps,
                "votes": votes,
            }
            if self._use_topk_distillation:
                teacher_topk_lps, teacher_topk_idx = await self._compute_teacher_topk_logprobs(
                    enhanced_ids,
                    response_len,
                )
                result["teacher_topk_log_probs"] = teacher_topk_lps
                result["teacher_topk_indices"] = teacher_topk_idx
            self._append_prm_record(
                {
                    "session_id": session_id,
                    "turn": turn_num,
                    "accepted": True,
                    "hint": hint_text,
                    "hint_len": len(hint_text),
                    "hint_reference_plan_used": bool(reference_plan),
                    "teacher_reference_plan_used": bool(reference_plan),
                    "votes": votes,
                    "teacher_logprob_len": len(teacher_lps),
                }
            )
            return result
        except Exception as e:
            logger.warning(
                "[GRPO] session=%s turn=%d distillation hint distillation failed, fallback to RL-only: %s",
                session_id,
                turn_num,
                e,
            )
            return {"accepted": False, "votes": votes, "hint": hint_text}

    async def _build_fixed_hint_distill_result(
        self,
        *,
        session_id: str,
        turn_num: int,
        turn_data: dict[str, Any],
        hint_text: str,
        skipped_reason: str,
        reference_plan: object = None,
    ) -> dict[str, Any]:
        if not getattr(self, "_prm_enabled", False):
            return {
                "accepted": False,
                "votes": [],
                "hint": hint_text,
                "skipped_reason": f"{skipped_reason}_prm_disabled",
            }

        try:
            messages = turn_data["messages"]
            tools = turn_data["tools"]
            teacher_hint_text = _augment_hint_with_reference_plan(hint_text, reference_plan)

            enhanced_messages = _append_hint_to_messages(messages, teacher_hint_text)
            norm_msgs = _normalize_messages_for_template(enhanced_messages)
            prompt_text = self.tokenizer.apply_chat_template(
                norm_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
            )
            enhanced_full_text = prompt_text + turn_data["response_text"]
            enhanced_ids = self.tokenizer(enhanced_full_text, add_special_tokens=False)["input_ids"]
            response_len = len(turn_data["response_ids"])

            teacher_context_limit = self._get_teacher_context_limit()
            if teacher_context_limit is not None and len(enhanced_ids) > teacher_context_limit:
                logger.info(
                    "[GRPO] session=%s turn=%d fixed hint prompt too long (%d > %d), dropping distillation sample",
                    session_id,
                    turn_num,
                    len(enhanced_ids),
                    teacher_context_limit,
                )
                return {
                    "accepted": False,
                    "votes": [],
                    "hint": hint_text,
                    "skipped_reason": f"{skipped_reason}_context_too_long",
                }

            teacher_lps = await self._compute_teacher_log_probs(enhanced_ids, response_len)
            result = {
                "accepted": True,
                "hint": hint_text,
                "teacher_reference_plan_used": bool(reference_plan),
                "teacher_log_probs": teacher_lps,
                "votes": [],
                "skipped_reason": skipped_reason,
            }
            if self._use_topk_distillation:
                teacher_topk_lps, teacher_topk_idx = await self._compute_teacher_topk_logprobs(
                    enhanced_ids,
                    response_len,
                )
                result["teacher_topk_log_probs"] = teacher_topk_lps
                result["teacher_topk_indices"] = teacher_topk_idx

            self._append_prm_record(
                {
                    "session_id": session_id,
                    "turn": turn_num,
                    "accepted": True,
                    "hint": hint_text,
                    "hint_len": len(hint_text),
                    "teacher_reference_plan_used": bool(reference_plan),
                    "votes": [],
                    "teacher_logprob_len": len(teacher_lps),
                    "skipped_reason": skipped_reason,
                }
            )
            logger.info(
                "[GRPO] session=%s turn=%d used fixed hint (reason=%s)",
                session_id,
                turn_num,
                skipped_reason,
            )
            return result
        except Exception as e:
            logger.warning(
                "[GRPO] session=%s turn=%d fixed-hint distillation failed, fallback to RL-only: %s",
                session_id,
                turn_num,
                e,
            )
            return {"accepted": False, "votes": [], "hint": hint_text, "skipped_reason": skipped_reason}

    async def _prepare_session_final_reward(self, session_id: str, final_reward: float, pending: dict[int, dict[str, Any]]) -> dict[str, Any]:
        group_id = self._session_group_ids.get(session_id, 0)
        session_meta = self._session_metadata.get(session_id, {})
        answer_source = str(session_meta.get("answer_source") or "").strip().lower()
        missing_action_terminal_episode = answer_source == "ordinary_failure_missing_action"
        gt_dataflow_steps = copy.deepcopy(session_meta.get("gt_dataflow_steps") or [])
        if gt_dataflow_steps:
            progress_annotations, progress_summary = self._compute_gt_dataflow_progress_annotations(
                pending=pending,
                dataflow_steps=gt_dataflow_steps,
                terminal_task_success=float(final_reward) > 0.0,
            )
        else:
            ordered_plan_tools = _normalize_progress_plan_tools(session_meta.get("plan_tools"))
            progress_annotations, progress_summary = self._compute_ordered_plan_progress_annotations(
                pending=pending,
                ordered_plan_tools=ordered_plan_tools,
            )
        progress_ratio = float(progress_summary.get("progress_ratio", 0.0) or 0.0)
        progress_total_count = int(progress_summary.get("total_count", 0) or 0)
        progress_completed_count = int(progress_summary.get("completed_count", 0) or 0)
        dataflow_complete = (
            progress_total_count <= 0
            or progress_completed_count >= progress_total_count
        )
        # Dataflow does NOT gate the judge — it only contributes progress rewards.
        # The judge always runs for positive-reward episodes regardless of dataflow completeness.
        dataflow_gate_applied = False
        judge_corrected_final_reward, groundedness_score, groundedness_votes, groundedness_raw_texts = await self._judge_episode_groundedness(
            session_id,
            pending,
            session_meta,
            final_reward,
        )
        if gt_dataflow_steps:
            progress_annotations, progress_summary = self._compute_gt_dataflow_progress_annotations(
                pending=pending,
                dataflow_steps=gt_dataflow_steps,
                terminal_task_success=float(judge_corrected_final_reward) > 0.0,
            )
            progress_ratio = float(progress_summary.get("progress_ratio", 0.0) or 0.0)
            progress_total_count = int(progress_summary.get("total_count", 0) or 0)
            progress_completed_count = int(progress_summary.get("completed_count", 0) or 0)
            dataflow_complete = (
                progress_total_count <= 0
                or progress_completed_count >= progress_total_count
            )
        failed_base_corrected_final_reward, failed_episode_base_equalization_info = (
            self._maybe_equalize_failed_episode_base_reward(
                judge_corrected_final_reward=float(judge_corrected_final_reward),
            )
        )
        if missing_action_terminal_episode:
            progress_corrected_final_reward = float(failed_base_corrected_final_reward)
            failed_episode_progress_reward_uplift = 0.0
        else:
            progress_corrected_final_reward, failed_episode_progress_reward_uplift = self._apply_failed_episode_progress_reward(
                judge_corrected_final_reward=float(failed_base_corrected_final_reward),
                progress_ratio=progress_ratio,
            )
        (
            failed_episode_reference_reward_candidate_uplift,
            failed_episode_reference_reward_details,
        ) = self._compute_failed_episode_reference_reward(
            pending=pending,
            session_meta=session_meta,
        )
        if missing_action_terminal_episode:
            failed_episode_reference_reward_details["suppressed_due_to_missing_action"] = True
            failed_episode_reference_reward_details["suppressed_candidate_uplift"] = float(
                failed_episode_reference_reward_candidate_uplift
            )
            reference_uplift_to_apply = 0.0
        else:
            failed_episode_reference_reward_details["suppressed_due_to_missing_action"] = False
            reference_uplift_to_apply = float(failed_episode_reference_reward_candidate_uplift)
        (
            progress_corrected_final_reward,
            failed_episode_reference_reward_uplift,
        ) = self._apply_failed_episode_reference_reward(
            corrected_final_reward=float(progress_corrected_final_reward),
            reference_uplift=reference_uplift_to_apply,
        )
        episode_truncation_reason, truncation_max_step_penalty = self._compute_truncation_max_step_penalty(
            session_meta=session_meta,
            judge_corrected_final_reward=float(judge_corrected_final_reward),
        )
        truncation_max_step_penalty_candidate = float(truncation_max_step_penalty)
        truncation_max_step_penalty_skipped_by_failed_equalization = 0.0
        if (
            self._equalize_failed_episode_skip_negative_shaping
            and bool(failed_episode_base_equalization_info.get("eligible", False))
            and truncation_max_step_penalty > 0.0
        ):
            truncation_max_step_penalty_skipped_by_failed_equalization = float(
                truncation_max_step_penalty
            )
            truncation_max_step_penalty = 0.0
        pre_length_corrected_final_reward = progress_corrected_final_reward - truncation_max_step_penalty
        (
            success_length_candidate_corrected_final_reward,
            success_length_candidate_penalty,
            success_length_penalty_turns,
        ) = self._apply_success_episode_length_penalty(
            corrected_final_reward=float(pre_length_corrected_final_reward),
            pending=pending,
        )
        corrected_final_reward = float(pre_length_corrected_final_reward)
        success_length_penalty = 0.0
        (
            group_normalization_reward,
            group_normalization_source_details,
        ) = self._compute_group_normalization_reward(
            pre_length_corrected_final_reward=float(pre_length_corrected_final_reward),
            corrected_final_reward=float(corrected_final_reward),
            pending=pending,
            session_meta=session_meta,
            apply_quality_penalty=False,
            quality_penalty_group_accuracy=None,
            quality_penalty_group_accuracy_threshold=(
                self._group_normalization_quality_penalty_group_accuracy_threshold
            ),
            quality_penalty_group_gate_reason="pending_group_accuracy",
        )
        session_meta["original_final_reward"] = float(final_reward)
        session_meta["episode_groundedness_score"] = groundedness_score
        session_meta["episode_groundedness_votes"] = (
            [vote if vote is not None else "fail" for vote in groundedness_votes]
            if groundedness_votes is not None
            else None
        )
        session_meta["episode_groundedness_raw_texts"] = groundedness_raw_texts
        session_meta["progress_mode"] = str(progress_summary.get("progress_mode") or "ordered_plan_tools")
        session_meta["final_reward_judge_corrected"] = float(judge_corrected_final_reward)
        session_meta["failed_episode_base_equalization_enabled"] = bool(
            failed_episode_base_equalization_info.get("enabled", False)
        )
        session_meta["failed_episode_base_equalization_eligible"] = bool(
            failed_episode_base_equalization_info.get("eligible", False)
        )
        session_meta["failed_episode_base_equalization_applied"] = bool(
            failed_episode_base_equalization_info.get("applied", False)
        )
        session_meta["failed_episode_base_reward"] = float(
            failed_episode_base_equalization_info.get(
                "base_reward",
                self._failed_episode_base_reward,
            )
        )
        session_meta["failed_episode_base_original_reward"] = float(
            failed_episode_base_equalization_info.get(
                "original_reward",
                judge_corrected_final_reward,
            )
        )
        session_meta["failed_episode_base_equalized_reward"] = float(
            failed_episode_base_equalization_info.get(
                "equalized_reward",
                failed_base_corrected_final_reward,
            )
        )
        session_meta["failed_episode_negative_shaping_skip_enabled"] = bool(
            self._equalize_failed_episode_skip_negative_shaping
        )
        session_meta["final_reward_progress_corrected"] = float(progress_corrected_final_reward)
        session_meta["final_reward_pre_length_penalty"] = float(pre_length_corrected_final_reward)
        session_meta["final_reward_corrected"] = float(corrected_final_reward)
        session_meta["final_reward_group_normalization_source"] = float(group_normalization_reward)
        session_meta["final_reward_group_normalization_source_details"] = copy.deepcopy(
            group_normalization_source_details
        )
        session_meta["final_reward_group_normalization_source_mode"] = str(
            group_normalization_source_details.get("mode")
        )
        session_meta["final_reward_group_normalization_pre_length_source"] = float(
            group_normalization_source_details.get("pre_length_source", pre_length_corrected_final_reward)
        )
        session_meta["final_reward_group_normalization_post_length_source"] = float(
            group_normalization_source_details.get("post_length_source", corrected_final_reward)
        )
        session_meta["final_reward_group_normalization_quality_penalty"] = float(
            group_normalization_source_details.get("quality_penalty", 0.0)
        )
        session_meta["final_reward_group_normalization_quality_penalty_raw"] = float(
            group_normalization_source_details.get("quality_penalty_raw", 0.0)
        )
        session_meta["final_reward_group_normalization_quality_penalty_applied"] = bool(
            group_normalization_source_details.get("quality_penalty_applied", False)
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_skipped_by_group_accuracy"
        ] = bool(
            group_normalization_source_details.get(
                "quality_penalty_skipped_by_group_accuracy",
                False,
            )
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_accuracy"
        ] = group_normalization_source_details.get("quality_penalty_group_accuracy")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_accuracy_threshold"
        ] = group_normalization_source_details.get(
            "quality_penalty_group_accuracy_threshold"
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_gate_applied"
        ] = bool(
            group_normalization_source_details.get(
                "quality_penalty_group_gate_applied",
                False,
            )
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_gate_reason"
        ] = group_normalization_source_details.get("quality_penalty_group_gate_reason")
        session_meta["final_reward_group_normalization_execution_error_count"] = int(
            group_normalization_source_details.get("execution_error_count", 0)
        )
        session_meta["final_reward_group_normalization_retry_format_error_count"] = int(
            group_normalization_source_details.get("retry_format_error_count", 0)
        )
        session_meta["final_reward_group_normalization_final_format_error_count"] = int(
            group_normalization_source_details.get("final_format_error_count", 0)
        )
        session_meta[
            "final_reward_group_normalization_premature_final_answer_retry_count"
        ] = int(group_normalization_source_details.get("premature_final_answer_retry_count", 0))
        session_meta[
            "final_reward_group_normalization_premature_final_answer_episode_count"
        ] = int(group_normalization_source_details.get("premature_final_answer_episode_count", 0))
        session_meta["final_reward_group_normalization_premature_final_answer_count"] = int(
            group_normalization_source_details.get("premature_final_answer_count", 0)
        )
        session_meta["success_length_penalty"] = float(success_length_penalty)
        session_meta["success_length_penalty_turns"] = int(success_length_penalty_turns)
        session_meta["success_length_penalty_per_turn"] = float(self._success_length_penalty_per_turn)
        session_meta["success_length_penalty_candidate"] = float(success_length_candidate_penalty)
        session_meta["success_length_penalty_candidate_corrected_final_reward"] = float(
            success_length_candidate_corrected_final_reward
        )
        session_meta["success_length_penalty_group_accuracy"] = None
        session_meta["success_length_penalty_group_accuracy_threshold"] = float(
            self._success_length_penalty_group_accuracy_threshold
        )
        session_meta["success_length_penalty_group_gate_applied"] = False
        session_meta["success_length_penalty_group_gate_reason"] = "pending_group_accuracy"
        session_meta["wrong_final_answer_turn_min_penalty"] = float(
            self._wrong_final_answer_turn_min_penalty
        )
        session_meta["confirmed_error_turn_reward_ceiling"] = float(
            self._confirmed_error_turn_reward_ceiling
        )
        session_meta["ordered_plan_tools"] = list(progress_summary.get("ordered_plan_tools", []))
        session_meta["ordered_dataflow_steps"] = copy.deepcopy(
            progress_summary.get("ordered_dataflow_steps", [])
        )
        session_meta["completed_plan_tools"] = list(progress_summary.get("completed_plan_tools", []))
        session_meta["plan_progress_remaining_tools"] = list(progress_summary.get("remaining_plan_tools", []))
        session_meta["plan_progress_ratio"] = progress_ratio
        session_meta["plan_progress_completed_count"] = int(progress_summary.get("completed_count", 0) or 0)
        session_meta["plan_progress_total_count"] = int(progress_summary.get("total_count", 0) or 0)
        session_meta["gt_dataflow_complete"] = bool(dataflow_complete)
        session_meta["gt_dataflow_gate_applied"] = bool(dataflow_gate_applied)
        session_meta["judge_skipped_due_to_incomplete_dataflow"] = bool(dataflow_gate_applied)
        session_meta["plan_progress_budget"] = float(progress_summary.get("progress_budget", 0.0) or 0.0)
        session_meta["plan_progress_out_of_order_calls"] = copy.deepcopy(
            progress_summary.get("out_of_order_calls", [])
        )
        session_meta["plan_progress_pending_candidates"] = copy.deepcopy(
            progress_summary.get("pending_candidates", [])
        )
        session_meta["failed_episode_progress_reward_uplift"] = float(
            failed_episode_progress_reward_uplift
        )
        session_meta["failed_episode_reference_reward_uplift"] = float(
            failed_episode_reference_reward_uplift
        )
        session_meta["failed_episode_reference_reward_candidate_uplift"] = float(
            failed_episode_reference_reward_candidate_uplift
        )
        session_meta["failed_episode_reference_reward_details"] = copy.deepcopy(
            failed_episode_reference_reward_details
        )
        session_meta["missing_action_terminal_no_failed_episode_uplift"] = bool(
            missing_action_terminal_episode
        )
        session_meta["episode_truncation_reason"] = episode_truncation_reason
        session_meta["truncation_max_step_penalty_candidate"] = float(
            truncation_max_step_penalty_candidate
        )
        session_meta["truncation_max_step_penalty"] = float(truncation_max_step_penalty)
        session_meta["truncation_max_step_penalty_skipped_by_failed_equalization"] = float(
            truncation_max_step_penalty_skipped_by_failed_equalization
        )
        ordered_progress_items = list(progress_summary.get("ordered_plan_tools", []))
        if ordered_progress_items:
            logger.info(
                "[GRPO] session=%s progress_mode=%s plan=%s completed=%s ratio=%.4f pending=%s",
                session_id,
                session_meta.get("progress_mode"),
                ordered_progress_items,
                progress_summary.get("completed_plan_tools", []),
                progress_ratio,
                progress_summary.get("pending_candidates", []),
            )
        if (
            bool(failed_episode_base_equalization_info.get("enabled", False))
            and bool(failed_episode_base_equalization_info.get("eligible", False))
            and (
                bool(failed_episode_base_equalization_info.get("applied", False))
                or truncation_max_step_penalty_skipped_by_failed_equalization > 0.0
            )
        ):
            logger.info(
                "[GRPO] session=%s failed episode base equalized: "
                "judge_corrected=%.4f base=%.4f applied=%s "
                "skip_negative_shaping=%s skipped_truncation_penalty=%.4f",
                session_id,
                float(failed_episode_base_equalization_info.get("original_reward", 0.0) or 0.0),
                failed_base_corrected_final_reward,
                bool(failed_episode_base_equalization_info.get("applied", False)),
                bool(self._equalize_failed_episode_skip_negative_shaping),
                truncation_max_step_penalty_skipped_by_failed_equalization,
            )
        if float(judge_corrected_final_reward) <= 0.0 and failed_episode_progress_reward_uplift > 0.0:
            logger.info(
                "[GRPO] session=%s judge-failed episode got progress-based final reward uplift: "
                "judge_corrected=%.4f base_corrected=%.4f progress_ratio=%.4f uplift=%.4f final_corrected=%.4f",
                session_id,
                float(judge_corrected_final_reward),
                failed_base_corrected_final_reward,
                progress_ratio,
                failed_episode_progress_reward_uplift,
                corrected_final_reward,
            )
        if float(judge_corrected_final_reward) <= 0.0 and failed_episode_reference_reward_uplift > 0.0:
            logger.info(
                "[GRPO] session=%s judge-failed episode got reference-based final reward uplift: "
                "doc_ratio=%.4f tool_ratio=%.4f candidate_uplift=%.4f applied_uplift=%.4f "
                "doc_hits=%s tool_hits=%s progress_corrected=%.4f final_corrected=%.4f",
                session_id,
                float(failed_episode_reference_reward_details.get("doc_reference_ratio", 0.0) or 0.0),
                float(failed_episode_reference_reward_details.get("tool_reference_ratio", 0.0) or 0.0),
                failed_episode_reference_reward_candidate_uplift,
                failed_episode_reference_reward_uplift,
                failed_episode_reference_reward_details.get("correct_doc_tools", []),
                failed_episode_reference_reward_details.get("correct_call_tools", []),
                progress_corrected_final_reward,
                corrected_final_reward,
            )
        if missing_action_terminal_episode and float(judge_corrected_final_reward) <= 0.0:
            logger.info(
                "[GRPO] session=%s missing-action terminal episode: "
                "suppressed failed-episode progress/reference uplift "
                "(progress_ratio=%.4f reference_candidate_uplift=%.4f base_corrected=%.4f)",
                session_id,
                progress_ratio,
                failed_episode_reference_reward_candidate_uplift,
                failed_base_corrected_final_reward,
            )
        if episode_truncation_reason is not None and truncation_max_step_penalty > 0.0:
            logger.info(
                "[GRPO] session=%s truncated episode got max-step penalty: "
                "reason=%s penalty=%.4f progress_corrected=%.4f final_corrected=%.4f",
                session_id,
                episode_truncation_reason,
                truncation_max_step_penalty,
                progress_corrected_final_reward,
                corrected_final_reward,
            )
        if success_length_candidate_penalty > 0.0:
            logger.info(
                "[GRPO] session=%s successful episode has pending length-penalty candidate: "
                "turns=%d per_turn=%.4f candidate_penalty=%.4f pre_length_corrected=%.4f "
                "candidate_corrected=%.4f group_accuracy_threshold=%.4f",
                session_id,
                success_length_penalty_turns,
                self._success_length_penalty_per_turn,
                success_length_candidate_penalty,
                pre_length_corrected_final_reward,
                success_length_candidate_corrected_final_reward,
                self._success_length_penalty_group_accuracy_threshold,
            )
        if (
            float(group_normalization_source_details.get("quality_penalty", 0.0) or 0.0) > 0.0
            or float(group_normalization_source_details.get("quality_penalty_raw", 0.0) or 0.0) > 0.0
        ):
            logger.info(
                "[GRPO] session=%s group-normalization quality source adjusted: "
                "mode=%s pre_length=%.4f post_length=%.4f quality_penalty=%.4f "
                "raw_quality_penalty=%.4f quality_gate=%s reason=%s "
                "exec_errors=%d retry_format_errors=%d final_format_errors=%d "
                "premature_final=%d source=%.4f",
                session_id,
                group_normalization_source_details.get("mode"),
                float(group_normalization_source_details.get("pre_length_source", 0.0) or 0.0),
                float(group_normalization_source_details.get("post_length_source", 0.0) or 0.0),
                float(group_normalization_source_details.get("quality_penalty", 0.0) or 0.0),
                float(group_normalization_source_details.get("quality_penalty_raw", 0.0) or 0.0),
                bool(group_normalization_source_details.get("quality_penalty_group_gate_applied", False)),
                group_normalization_source_details.get("quality_penalty_group_gate_reason"),
                int(group_normalization_source_details.get("execution_error_count", 0) or 0),
                int(group_normalization_source_details.get("retry_format_error_count", 0) or 0),
                int(group_normalization_source_details.get("final_format_error_count", 0) or 0),
                int(group_normalization_source_details.get("premature_final_answer_count", 0) or 0),
                group_normalization_reward,
            )

        return {
            "session_id": session_id,
            "group_id": group_id,
            "curriculum_stage": session_meta.get("curriculum_stage"),
            "curriculum_reward_profile": copy.deepcopy(
                _normalize_curriculum_reward_profile(session_meta.get("curriculum_reward_profile"))
            ),
            "pending": pending,
            "original_final_reward": float(final_reward),
            "judge_corrected_final_reward": float(judge_corrected_final_reward),
            "failed_base_corrected_final_reward": float(failed_base_corrected_final_reward),
            "failed_episode_base_equalization_info": copy.deepcopy(
                failed_episode_base_equalization_info
            ),
            "progress_corrected_final_reward": float(progress_corrected_final_reward),
            "pre_length_corrected_final_reward": float(pre_length_corrected_final_reward),
            "corrected_final_reward": float(corrected_final_reward),
            "group_normalization_reward": float(group_normalization_reward),
            "group_normalization_source_details": copy.deepcopy(group_normalization_source_details),
            "groundedness_score": groundedness_score,
            "groundedness_votes": groundedness_votes,
            "groundedness_raw_texts": groundedness_raw_texts,
            "progress_annotations": progress_annotations,
            "progress_summary": progress_summary,
            "gt_dataflow_complete": bool(dataflow_complete),
            "gt_dataflow_gate_applied": bool(dataflow_gate_applied),
            "judge_skipped_due_to_incomplete_dataflow": bool(dataflow_gate_applied),
            "failed_episode_progress_reward_uplift": float(failed_episode_progress_reward_uplift),
            "failed_episode_reference_reward_uplift": float(failed_episode_reference_reward_uplift),
            "failed_episode_reference_reward_candidate_uplift": float(
                failed_episode_reference_reward_candidate_uplift
            ),
            "failed_episode_reference_reward_details": copy.deepcopy(
                failed_episode_reference_reward_details
            ),
            "missing_action_terminal_no_failed_episode_uplift": bool(
                missing_action_terminal_episode
            ),
            "episode_truncation_reason": episode_truncation_reason,
            "truncation_max_step_penalty_candidate": float(
                truncation_max_step_penalty_candidate
            ),
            "truncation_max_step_penalty": float(truncation_max_step_penalty),
            "truncation_max_step_penalty_skipped_by_failed_equalization": float(
                truncation_max_step_penalty_skipped_by_failed_equalization
            ),
            "success_length_penalty": float(success_length_penalty),
            "success_length_penalty_turns": int(success_length_penalty_turns),
            "success_length_penalty_per_turn": float(self._success_length_penalty_per_turn),
            "success_length_penalty_candidate": float(success_length_candidate_penalty),
            "success_length_penalty_candidate_corrected_final_reward": float(
                success_length_candidate_corrected_final_reward
            ),
            "success_length_penalty_group_accuracy": None,
            "success_length_penalty_group_accuracy_threshold": float(
                self._success_length_penalty_group_accuracy_threshold
            ),
            "success_length_penalty_group_gate_applied": False,
            "success_length_penalty_group_gate_reason": "pending_group_accuracy",
            "session_meta_snapshot": copy.deepcopy(session_meta),
        }

    def _compute_group_verified_success_hit_counts(
        self,
        prepared_sessions: list[dict[str, Any]],
    ) -> dict[str, int]:
        if not self._verified_group_rarity_decay_enabled or len(prepared_sessions) <= 1:
            return {}

        hit_counts: collections.Counter[str] = collections.Counter()
        for prepared in prepared_sessions:
            session_id = str(prepared.get("session_id") or "")
            pending = prepared.get("pending") or {}
            if not session_id or not isinstance(pending, dict) or not pending:
                continue

            session_meta = self._session_metadata.get(session_id, {})
            progress_annotations = copy.deepcopy(prepared.get("progress_annotations") or {})
            progress_summary = copy.deepcopy(prepared.get("progress_summary") or {})
            ordered_plan_tools = list(progress_summary.get("ordered_plan_tools", []))
            verified_state: dict[str, Any] = {
                "filelist_rewarded": False,
                "rewarded_doc_tools": set(),
            }
            session_event_keys: set[str] = set()

            for turn_num in sorted(pending.keys()):
                td = pending[turn_num]
                progress_info = progress_annotations.get(
                    turn_num,
                    {
                        "bonus": 0.0,
                        "events": [],
                        "progress_ratio_before": 0.0,
                        "progress_ratio_after": 0.0,
                        "completed_plan_tools_after": [],
                        "remaining_plan_tools_after": list(ordered_plan_tools),
                        "out_of_order_calls": [],
                    },
                )
                turn_action_category, _ = self._get_turn_reward_scale(
                    response_text=str(td.get("response_text", "") or ""),
                    is_terminal_feedback_turn=bool(td.get("_next_state_is_terminal_feedback", False)),
                )
                verified_signal_info = self._compute_verified_turn_signal(
                    session_meta=session_meta,
                    response_text=str(td.get("response_text", "") or ""),
                    turn_action_category=turn_action_category,
                    progress_info=progress_info,
                    verified_state=verified_state,
                )
                for component in verified_signal_info.get("positive_components") or []:
                    event_key = str(component.get("event_key") or "").strip()
                    if event_key:
                        session_event_keys.add(event_key)

            for event_key in session_event_keys:
                hit_counts[event_key] += 1

        return dict(hit_counts)

    def _apply_group_verified_success_decay(
        self,
        *,
        verified_signal: float,
        positive_components: list[dict[str, Any]],
        hit_counts: dict[str, int] | None,
        group_size: int,
    ) -> dict[str, Any]:
        if (
            not self._verified_group_rarity_decay_enabled
            or group_size <= 1
            or not positive_components
            or not hit_counts
        ):
            return {
                "verified_signal_raw": float(verified_signal),
                "verified_signal_adjusted": float(verified_signal),
                "decay_applied": False,
                "decay_amount": 0.0,
                "details": [],
            }

        adjusted_signal = float(verified_signal)
        details: list[dict[str, Any]] = []
        total_decay = 0.0

        for component in positive_components:
            event_key = str(component.get("event_key") or "").strip()
            raw_value = float(component.get("value", 0.0) or 0.0)
            if not event_key or raw_value <= 0.0:
                continue
            hit_count = max(1, int(hit_counts.get(event_key, 1)))
            scale = _compute_verified_group_rarity_scale(
                hit_count=hit_count,
                group_size=group_size,
                floor=self._verified_group_rarity_decay_floor,
                mode=self._verified_group_rarity_decay_mode,
                power=self._verified_group_rarity_decay_power,
            )
            adjusted_value = raw_value * scale
            decay = raw_value - adjusted_value
            if abs(decay) <= 1e-12:
                continue
            adjusted_signal -= decay
            total_decay += decay
            details.append(
                {
                    "event_key": event_key,
                    "raw_value": float(raw_value),
                    "adjusted_value": float(adjusted_value),
                    "scale": float(scale),
                    "hit_count": int(hit_count),
                    "group_size": int(group_size),
                }
            )

        return {
            "verified_signal_raw": float(verified_signal),
            "verified_signal_adjusted": float(adjusted_signal),
            "decay_applied": bool(details),
            "decay_amount": float(total_decay),
            "details": details,
        }

    def _build_sample_train_metadata(
        self,
        *,
        session_id: str,
        session_meta: dict[str, Any],
        turn_num: int,
        submission_mode: str,
    ) -> dict[str, Any]:
        is_replay = bool(session_meta.get("experience_replay_replacement", False))
        force_recompute = bool(
            session_meta.get("experience_replay_force_recompute_log_probs", False)
        )
        return {
            "session_id": session_id,
            "turn": int(turn_num),
            "submission_mode": str(submission_mode),
            "curriculum_stage": session_meta.get("curriculum_stage"),
            "question_id": self._normalize_question_id(
                session_meta.get("question_id"),
                session_meta.get("group_id"),
            ),
            "pure_grpo_episode_reward_only": bool(
                session_meta.get("pure_grpo_episode_reward_only", False)
            ),
            "experience_replay": bool(is_replay),
            "experience_replay_mode": session_meta.get("experience_replay_mode", "none"),
            "experience_replay_replacement": bool(is_replay),
            "experience_replay_force_recompute_log_probs": bool(force_recompute),
            "experience_replay_source_session_id": session_meta.get(
                "experience_replay_source_session_id"
            ),
            "experience_replay_zero_teacher_advantage": bool(
                is_replay and submission_mode == "rl_only"
            ),
        }

    async def _finalize_session_training_rewards(
        self,
        prepared: dict[str, Any],
        *,
        grouped_final_reward: float,
        training_final_reward: float,
        is_partial_flush: bool,
        group_key: tuple[Any, Any],
        group_verified_success_hit_counts: dict[str, int] | None = None,
    ) -> None:
        session_id = str(prepared["session_id"])
        pending = prepared["pending"]
        group_id = int(prepared["group_id"])
        judge_corrected_final_reward = float(
            prepared.get("judge_corrected_final_reward", prepared["corrected_final_reward"])
        )
        progress_corrected_final_reward = float(
            prepared.get("progress_corrected_final_reward", prepared["corrected_final_reward"])
        )
        pre_length_corrected_final_reward = float(
            prepared.get("pre_length_corrected_final_reward", prepared["corrected_final_reward"])
        )
        corrected_final_reward = float(prepared["corrected_final_reward"])
        original_final_reward = float(prepared["original_final_reward"])
        groundedness_score = prepared["groundedness_score"]
        groundedness_votes = prepared["groundedness_votes"]
        groundedness_raw_texts = prepared.get("groundedness_raw_texts", [])
        realized_group_size = int(prepared.get("realized_group_size", 1))
        session_meta = self._session_metadata.get(session_id, {})
        session_meta["original_final_reward"] = original_final_reward
        session_meta["final_reward_judge_corrected"] = judge_corrected_final_reward
        session_meta["final_reward_progress_corrected"] = progress_corrected_final_reward
        session_meta["final_reward_pre_length_penalty"] = pre_length_corrected_final_reward
        session_meta["final_reward_corrected"] = corrected_final_reward
        session_meta["final_reward_group_normalized"] = float(grouped_final_reward)
        session_meta["final_reward_group_normalization_source"] = float(
            prepared.get("group_normalization_reward", pre_length_corrected_final_reward)
        )
        group_normalization_source_details = copy.deepcopy(
            prepared.get("group_normalization_source_details") or {}
        )
        session_meta["final_reward_group_normalization_source_details"] = group_normalization_source_details
        session_meta["final_reward_group_normalization_source_mode"] = group_normalization_source_details.get(
            "mode"
        )
        session_meta["final_reward_group_normalization_pre_length_source"] = group_normalization_source_details.get(
            "pre_length_source"
        )
        session_meta["final_reward_group_normalization_post_length_source"] = group_normalization_source_details.get(
            "post_length_source"
        )
        session_meta["final_reward_group_normalization_quality_penalty"] = group_normalization_source_details.get(
            "quality_penalty"
        )
        session_meta["final_reward_group_normalization_quality_penalty_raw"] = group_normalization_source_details.get(
            "quality_penalty_raw"
        )
        session_meta["final_reward_group_normalization_quality_penalty_applied"] = group_normalization_source_details.get(
            "quality_penalty_applied"
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_skipped_by_group_accuracy"
        ] = group_normalization_source_details.get("quality_penalty_skipped_by_group_accuracy")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_accuracy"
        ] = group_normalization_source_details.get("quality_penalty_group_accuracy")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_accuracy_threshold"
        ] = group_normalization_source_details.get(
            "quality_penalty_group_accuracy_threshold"
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_gate_applied"
        ] = group_normalization_source_details.get("quality_penalty_group_gate_applied")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_gate_reason"
        ] = group_normalization_source_details.get("quality_penalty_group_gate_reason")
        session_meta["final_reward_group_normalization_execution_error_count"] = group_normalization_source_details.get(
            "execution_error_count"
        )
        session_meta[
            "final_reward_group_normalization_retry_format_error_count"
        ] = group_normalization_source_details.get("retry_format_error_count")
        session_meta[
            "final_reward_group_normalization_final_format_error_count"
        ] = group_normalization_source_details.get("final_format_error_count")
        session_meta[
            "final_reward_group_normalization_premature_final_answer_retry_count"
        ] = group_normalization_source_details.get("premature_final_answer_retry_count")
        session_meta[
            "final_reward_group_normalization_premature_final_answer_episode_count"
        ] = group_normalization_source_details.get("premature_final_answer_episode_count")
        session_meta[
            "final_reward_group_normalization_premature_final_answer_count"
        ] = group_normalization_source_details.get("premature_final_answer_count")
        session_meta["final_reward_training"] = float(training_final_reward)
        session_meta["pure_grpo_episode_reward_only"] = bool(
            self._pure_grpo_episode_reward_only
        )
        raw_group_decay_info = copy.deepcopy(prepared.get("final_reward_raw_group_decay") or {})
        if not raw_group_decay_info:
            raw_group_decay_info = {
                "enabled": False,
                "applied": False,
                "kind": "none",
                "scale": 1.0,
                "count": 0,
                "group_size": realized_group_size,
                "mode": "none",
                "power": 0.0,
                "floor": 0.0,
                "raw_scale": session_meta.get("final_reward_raw_scale_effective", self._final_reward_raw_scale),
                "group_bonus_scale": session_meta.get(
                    "final_reward_group_bonus_scale_effective",
                    self._final_reward_group_bonus_scale,
                ),
                "raw_component_before_decay": float(training_final_reward),
                "raw_component_after_decay": float(training_final_reward),
                "group_bonus_component": float(grouped_final_reward),
                "training_reward_before_clamp": float(training_final_reward),
                "sign_clamp_applied": False,
            }
        session_meta["final_reward_raw_group_decay"] = raw_group_decay_info
        session_meta["final_reward_raw_group_decay_enabled"] = bool(
            raw_group_decay_info.get("enabled", False)
        )
        session_meta["final_reward_raw_group_decay_applied"] = bool(
            raw_group_decay_info.get("applied", False)
        )
        session_meta["final_reward_raw_group_decay_kind"] = raw_group_decay_info.get("kind")
        session_meta["final_reward_raw_group_decay_scale"] = float(
            raw_group_decay_info.get("scale", 1.0)
        )
        session_meta["final_reward_raw_group_decay_count"] = int(
            raw_group_decay_info.get("count", 0) or 0
        )
        session_meta["final_reward_raw_group_decay_group_size"] = int(
            raw_group_decay_info.get("group_size", realized_group_size) or realized_group_size
        )
        session_meta["final_reward_raw_component_before_decay"] = float(
            raw_group_decay_info.get("raw_component_before_decay", training_final_reward) or 0.0
        )
        session_meta["final_reward_raw_component_after_decay"] = float(
            raw_group_decay_info.get("raw_component_after_decay", training_final_reward) or 0.0
        )
        session_meta["final_reward_group_bonus_component"] = float(
            raw_group_decay_info.get("group_bonus_component", grouped_final_reward) or 0.0
        )
        session_meta["final_reward_sign_clamp_applied"] = bool(
            raw_group_decay_info.get("sign_clamp_applied", False)
        )
        session_meta["stage_reward_counterfactuals"] = copy.deepcopy(
            prepared.get("stage_reward_counterfactuals") or {}
        )
        session_meta["final_reward_group_size_realized"] = realized_group_size
        session_meta["final_reward_normalization_group_size"] = int(
            prepared.get("normalization_group_size", realized_group_size) or realized_group_size
        )
        for replay_key in (
            "experience_replay_used",
            "experience_replay_anchor",
            "experience_replay_replacement",
            "experience_replay_mode",
            "experience_replay_metrics_excluded",
            "experience_replay_submits_samples",
            "experience_replay_force_recompute_log_probs",
            "experience_replay_replaced_by_success",
            "experience_replay_replaced_session_id",
            "experience_replay_source_session_id",
            "experience_replay_source_group_id",
            "experience_replay_source_epoch_id",
            "experience_replay_cached_sequence",
            "experience_replay_cached_at",
            "experience_replay_stage",
            "experience_replay_question_id",
            "experience_replay_original_group_correct_count",
            "experience_replay_original_group_size",
            "experience_replay_original_group_accuracy",
            "experience_replay_normalization_group_size",
        ):
            if replay_key in prepared:
                session_meta[replay_key] = copy.deepcopy(prepared.get(replay_key))
        session_meta["curriculum_stage"] = prepared.get("curriculum_stage")
        session_meta["curriculum_reward_profile"] = copy.deepcopy(
            _normalize_curriculum_reward_profile(prepared.get("curriculum_reward_profile"))
        )
        effective_reward_profile = _normalize_curriculum_reward_profile(
            prepared.get("effective_reward_profile")
        )
        effective_reward_override = (
            copy.deepcopy(prepared.get("effective_reward_profile_override"))
            if isinstance(prepared.get("effective_reward_profile_override"), dict)
            else {}
        )
        session_meta["effective_reward_profile_override"] = effective_reward_override
        if self._pure_grpo_episode_reward_only:
            (
                session_meta["final_reward_raw_scale_effective"],
                session_meta["final_reward_group_bonus_scale_effective"],
            ) = (0.0, 1.0)
        elif effective_reward_profile is not None:
            (
                session_meta["final_reward_raw_scale_effective"],
                session_meta["final_reward_group_bonus_scale_effective"],
            ) = (
                float(effective_reward_profile.get("final_reward_raw_scale", self._final_reward_raw_scale)),
                float(
                    effective_reward_profile.get(
                        "final_reward_group_bonus_scale",
                        self._final_reward_group_bonus_scale,
                    )
                ),
            )
        else:
            (
                session_meta["final_reward_raw_scale_effective"],
                session_meta["final_reward_group_bonus_scale_effective"],
            ) = self._get_effective_final_reward_scales(session_meta)
        session_meta["episode_groundedness_score"] = groundedness_score
        session_meta["episode_groundedness_votes"] = (
            [vote if vote is not None else "fail" for vote in groundedness_votes]
            if groundedness_votes is not None
            else None
        )
        session_meta["episode_groundedness_raw_texts"] = groundedness_raw_texts
        progress_annotations = copy.deepcopy(prepared.get("progress_annotations") or {})
        progress_summary = copy.deepcopy(prepared.get("progress_summary") or {})
        ordered_plan_tools = list(progress_summary.get("ordered_plan_tools", []))
        ordered_progress_items = list(ordered_plan_tools)
        session_meta["progress_mode"] = str(progress_summary.get("progress_mode") or "ordered_plan_tools")
        session_meta["ordered_plan_tools"] = list(progress_summary.get("ordered_plan_tools", []))
        session_meta["ordered_dataflow_steps"] = copy.deepcopy(
            progress_summary.get("ordered_dataflow_steps", [])
        )
        session_meta["completed_plan_tools"] = list(progress_summary.get("completed_plan_tools", []))
        session_meta["plan_progress_remaining_tools"] = list(progress_summary.get("remaining_plan_tools", []))
        session_meta["plan_progress_ratio"] = float(progress_summary.get("progress_ratio", 0.0) or 0.0)
        session_meta["plan_progress_completed_count"] = int(progress_summary.get("completed_count", 0) or 0)
        session_meta["plan_progress_total_count"] = int(progress_summary.get("total_count", 0) or 0)
        session_meta["plan_progress_budget"] = float(progress_summary.get("progress_budget", 0.0) or 0.0)
        session_meta["plan_progress_out_of_order_calls"] = copy.deepcopy(
            progress_summary.get("out_of_order_calls", [])
        )
        session_meta["plan_progress_pending_candidates"] = copy.deepcopy(
            progress_summary.get("pending_candidates", [])
        )
        session_meta["failed_episode_progress_reward_uplift"] = float(
            prepared.get("failed_episode_progress_reward_uplift", 0.0) or 0.0
        )
        session_meta["failed_episode_reference_reward_uplift"] = float(
            prepared.get("failed_episode_reference_reward_uplift", 0.0) or 0.0
        )
        session_meta["failed_episode_reference_reward_candidate_uplift"] = float(
            prepared.get("failed_episode_reference_reward_candidate_uplift", 0.0) or 0.0
        )
        session_meta["failed_episode_reference_reward_details"] = copy.deepcopy(
            prepared.get("failed_episode_reference_reward_details") or {}
        )
        session_meta["missing_action_terminal_no_failed_episode_uplift"] = bool(
            prepared.get("missing_action_terminal_no_failed_episode_uplift", False)
        )
        session_meta["episode_truncation_reason"] = prepared.get("episode_truncation_reason")
        session_meta["truncation_max_step_penalty"] = float(
            prepared.get("truncation_max_step_penalty", 0.0) or 0.0
        )
        session_meta["success_length_penalty"] = float(
            prepared.get("success_length_penalty", 0.0) or 0.0
        )
        session_meta["success_length_penalty_turns"] = int(
            prepared.get("success_length_penalty_turns", len(pending)) or 0
        )
        session_meta["success_length_penalty_per_turn"] = float(
            prepared.get("success_length_penalty_per_turn", self._success_length_penalty_per_turn) or 0.0
        )
        session_meta["success_length_penalty_candidate"] = float(
            prepared.get("success_length_penalty_candidate", 0.0) or 0.0
        )
        session_meta["success_length_penalty_candidate_corrected_final_reward"] = float(
            prepared.get(
                "success_length_penalty_candidate_corrected_final_reward",
                corrected_final_reward,
            )
            or 0.0
        )
        session_meta["success_length_penalty_group_accuracy"] = prepared.get(
            "success_length_penalty_group_accuracy"
        )
        session_meta["success_length_penalty_group_accuracy_threshold"] = float(
            prepared.get(
                "success_length_penalty_group_accuracy_threshold",
                self._success_length_penalty_group_accuracy_threshold,
            )
            or 0.0
        )
        session_meta["success_length_penalty_group_correct_count"] = prepared.get(
            "success_length_penalty_group_correct_count"
        )
        session_meta["success_length_penalty_group_size"] = prepared.get(
            "success_length_penalty_group_size"
        )
        session_meta["success_length_penalty_group_gate_applied"] = bool(
            prepared.get("success_length_penalty_group_gate_applied", False)
        )
        session_meta["success_length_penalty_group_gate_reason"] = prepared.get(
            "success_length_penalty_group_gate_reason"
        )
        session_meta["wrong_final_answer_turn_min_penalty"] = float(
            self._wrong_final_answer_turn_min_penalty
        )
        session_meta["premature_final_retry_reward"] = float(self._premature_final_retry_reward)
        session_meta["premature_final_terminal_min_reward"] = float(
            self._premature_final_terminal_min_reward
        )
        session_meta["confirmed_error_turn_reward_ceiling"] = float(
            self._confirmed_error_turn_reward_ceiling
        )
        for recovery_key in (
            "confirmed_error_turns",
            "last_confirmed_error_turn",
            "recovery_advantage_floor_enabled",
            "recovery_advantage_floor",
            "recovery_advantage_final_correct_only",
            "recovery_advantage_floor_session_eligible",
        ):
            if recovery_key in prepared:
                session_meta[recovery_key] = copy.deepcopy(prepared.get(recovery_key))
        if ordered_progress_items:
            logger.info(
                "[GRPO] session=%s progress_mode=%s cached plan=%s completed=%s ratio=%.4f pending=%s",
                session_id,
                session_meta.get("progress_mode"),
                ordered_progress_items,
                progress_summary.get("completed_plan_tools", []),
                float(progress_summary.get("progress_ratio", 0.0) or 0.0),
                progress_summary.get("pending_candidates", []),
            )

        logger.info(
            "[GRPO] Processing session %s (group_id=%d, group_key=%s, partial_flush=%s) with %d turns. "
            "Final reward raw=%.1f judge_corrected=%.4f progress_corrected=%.4f truncation_penalty=%.4f "
            "pre_length_corrected=%.4f success_length_penalty=%.4f final_corrected=%.4f "
            "grouped_bonus=%.4f training=%.4f raw_group_decay={kind:%s,count:%d,scale:%.4f,applied:%s} "
            "curriculum_stage=%s effective_scales={raw:%.3f,group_bonus:%.3f}",
            session_id,
            group_id,
            group_key,
            is_partial_flush,
            len(pending),
            original_final_reward,
            judge_corrected_final_reward,
            progress_corrected_final_reward,
            float(prepared.get("truncation_max_step_penalty", 0.0) or 0.0),
            pre_length_corrected_final_reward,
            float(prepared.get("success_length_penalty", 0.0) or 0.0),
            corrected_final_reward,
            grouped_final_reward,
            training_final_reward,
            session_meta.get("final_reward_raw_group_decay_kind"),
            int(session_meta.get("final_reward_raw_group_decay_count", 0) or 0),
            float(session_meta.get("final_reward_raw_group_decay_scale", 1.0)),
            bool(session_meta.get("final_reward_raw_group_decay_applied", False)),
            session_meta.get("curriculum_stage"),
            float(session_meta.get("final_reward_raw_scale_effective", self._final_reward_raw_scale)),
            float(
                session_meta.get(
                    "final_reward_group_bonus_scale_effective",
                    self._final_reward_group_bonus_scale,
                )
            ),
        )

        last_turn_num = max(pending.keys()) if pending else 0
        confirmed_error_turns: list[int] = []
        for candidate_turn_num in sorted(pending.keys()):
            candidate_td = pending[candidate_turn_num]
            candidate_next_state_text = str(candidate_td.get("_next_state_text", "") or "")
            if (
                _detect_execution_error(candidate_next_state_text)
                or _detect_retry_format_error(candidate_next_state_text)
                or _detect_final_format_error(candidate_next_state_text)
                or _detect_forbidden_codeblock_output(candidate_td.get("response_text", ""))
            ):
                confirmed_error_turns.append(int(candidate_turn_num))
        last_confirmed_error_turn = max(confirmed_error_turns) if confirmed_error_turns else None
        recovery_floor_session_eligible = (
            bool(self._recovery_advantage_floor_enabled)
            and last_confirmed_error_turn is not None
            and (
                not self._recovery_advantage_final_correct_only
                or float(corrected_final_reward) > 0.0
            )
        )
        session_meta["confirmed_error_turns"] = list(confirmed_error_turns)
        session_meta["last_confirmed_error_turn"] = last_confirmed_error_turn
        session_meta["recovery_advantage_floor_enabled"] = bool(
            self._recovery_advantage_floor_enabled
        )
        session_meta["recovery_advantage_floor"] = float(
            self._recovery_advantage_floor
        )
        session_meta["recovery_advantage_final_correct_only"] = bool(
            self._recovery_advantage_final_correct_only
        )
        session_meta["recovery_advantage_floor_session_eligible"] = bool(
            recovery_floor_session_eligible
        )
        verified_state: dict[str, Any] = {
            "filelist_rewarded": False,
            "rewarded_doc_tools": set(),
        }

        for turn_num in sorted(pending.keys()):
            td = pending[turn_num]
            next_state_text = td.get("_next_state_text", "")
            next_state_role = td.get("_next_state_role", "user")
            prm_votes = None
            forbidden_codeblock_output_reason = _detect_forbidden_codeblock_output(td.get("response_text", ""))

            is_final_format_error = _detect_final_format_error(next_state_text)
            is_retry_format_error = _detect_retry_format_error(next_state_text)
            is_missing_action_retry = _detect_missing_action_retry(next_state_text)
            is_premature_final_answer_retry = _detect_premature_final_answer_retry(next_state_text)
            is_premature_final_answer_episode = _detect_premature_final_answer_episode(session_meta)
            is_exec_error = _detect_execution_error(next_state_text)
            is_terminal_feedback_turn = bool(td.get("_next_state_is_terminal_feedback", False))
            is_confirmed_error_turn = bool(
                is_exec_error
                or is_retry_format_error
                or is_final_format_error
                or forbidden_codeblock_output_reason
            )
            is_recovery_turn_after_last_error = bool(
                recovery_floor_session_eligible
                and last_confirmed_error_turn is not None
                and int(turn_num) > int(last_confirmed_error_turn)
                and not is_confirmed_error_turn
            )
            confirmed_error_turn_reason = None
            if forbidden_codeblock_output_reason:
                confirmed_error_turn_reason = str(forbidden_codeblock_output_reason)
            elif is_exec_error:
                confirmed_error_turn_reason = "execution_error"
            elif is_retry_format_error:
                confirmed_error_turn_reason = "retry_format_error"
            elif is_final_format_error:
                confirmed_error_turn_reason = "final_format_error"
            is_response_length_truncated = _detect_response_length_truncation(td)
            train_sample_drop_reason = self._get_train_sample_drop_reason(
                td,
                is_last_turn=(turn_num == last_turn_num),
            )
            pure_grpo_original_drop_reason = None
            if (
                self._pure_grpo_episode_reward_only
                and train_sample_drop_reason is not None
                and train_sample_drop_reason not in {"missing_action_retry", "missing_action_terminal"}
            ):
                pure_grpo_original_drop_reason = train_sample_drop_reason
                train_sample_drop_reason = None
                td["_pure_grpo_original_train_sample_drop_reason"] = pure_grpo_original_drop_reason
            td["_train_sample_drop_reason"] = train_sample_drop_reason
            progress_info = progress_annotations.get(
                turn_num,
                {
                    "bonus": 0.0,
                    "events": [],
                    "progress_ratio_before": 0.0,
                    "progress_ratio_after": 0.0,
                    "completed_plan_tools_after": [],
                    "remaining_plan_tools_after": list(ordered_plan_tools),
                    "out_of_order_calls": [],
                },
            )
            turn_action_category, turn_reward_scale = self._get_turn_reward_scale(
                response_text=str(td.get("response_text", "") or ""),
                is_terminal_feedback_turn=is_terminal_feedback_turn,
            )
            if is_premature_final_answer_retry:
                turn_action_category = "premature_final_answer"
                turn_reward_scale = 1.0
            verified_signal_info = self._compute_verified_turn_signal(
                session_meta=session_meta,
                response_text=str(td.get("response_text", "") or ""),
                turn_action_category=turn_action_category,
                progress_info=progress_info,
                verified_state=verified_state,
            )
            verified_signal_raw_before_group_decay = float(verified_signal_info.get("value", 0.0) or 0.0)
            verified_positive_components = list(verified_signal_info.get("positive_components") or [])
            verified_signal_decay_info = self._apply_group_verified_success_decay(
                verified_signal=verified_signal_raw_before_group_decay,
                positive_components=verified_positive_components,
                hit_counts=group_verified_success_hit_counts,
                group_size=realized_group_size,
            )
            verified_signal = float(verified_signal_decay_info.get("verified_signal_adjusted", 0.0) or 0.0)
            verified_signal_group_decay = float(verified_signal_decay_info.get("decay_amount", 0.0) or 0.0)
            verified_signal_group_decay_details = list(
                verified_signal_decay_info.get("details") or []
            )
            verified_events = list(verified_signal_info.get("events") or [])
            prm_skipped_for_verified = bool(verified_signal_info.get("skip_prm", False))
            plan_step_bonus = float(verified_signal_info.get("plan_step_bonus", 0.0) or 0.0)
            plan_bonus_events = list(progress_info.get("events", []))
            if self._pure_grpo_episode_reward_only:
                turn_reward_scale = 1.0
                prm_skipped_for_verified = False
                verified_signal_raw_before_group_decay = 0.0
                verified_signal = 0.0
                verified_signal_group_decay = 0.0
                verified_signal_group_decay_details = []
                verified_events = []
                verified_positive_components = []
                plan_step_bonus = 0.0
                plan_bonus_events = []

            prm_local_step_score_raw = 0.0
            local_step_score = 0.0
            if self._pure_grpo_episode_reward_only:
                prm_votes = []
                logger.info(
                    "[GRPO] session=%s turn=%d pure GRPO baseline active; "
                    "skipped PRM/verified/process reward and will broadcast final_training=%.4f.",
                    session_id,
                    turn_num,
                    training_final_reward,
                )
            elif is_final_format_error:
                logger.info(
                    "[GRPO] session=%s turn=%d is a FINAL FORMAT ERROR turn. Skipped PRM.",
                    session_id,
                    turn_num,
                )
            elif is_premature_final_answer_retry:
                logger.info(
                    "[GRPO] session=%s turn=%d is a PREMATURE_FINAL retry turn. "
                    "Skipped PRM, fixed reward %.2f, reward scale forced to 1.0.",
                    session_id,
                    turn_num,
                    self._premature_final_retry_reward,
                )
            elif is_retry_format_error:
                if train_sample_drop_reason == "missing_action_retry":
                    logger.info(
                        "[GRPO] session=%s turn=%d is a MISSING_ACTION retry-format turn. "
                        "Skipped PRM, kept fixed reward %.1f, and this turn will not enter training.",
                        session_id,
                        turn_num,
                        self._format_error_retry_reward,
                    )
                else:
                    logger.info(
                        "[GRPO] session=%s turn=%d is a RETRY FORMAT ERROR turn. Skipped PRM and kept fixed reward %.1f.",
                        session_id,
                        turn_num,
                        self._format_error_retry_reward,
                    )
            elif forbidden_codeblock_output_reason:
                local_step_score = -1.0
                prm_votes = []
                logger.info(
                    "[GRPO] session=%s turn=%d hit hard rule %s. Skipped PRM and forced local_step_score=-1.0.",
                    session_id,
                    turn_num,
                    forbidden_codeblock_output_reason,
                )
            elif is_exec_error:
                local_step_score = -1.0
                prm_local_step_score_raw = -1.0
                prm_votes = []
                logger.info(
                    "[GRPO] session=%s turn=%d has obvious execution error feedback. "
                    "Skipped PRM and forced local_step_score=-1.0.",
                    session_id,
                    turn_num,
                )
            elif is_response_length_truncated:
                prm_votes = []
                logger.info(
                    "[GRPO] session=%s turn=%d response finish_reason=length. Skipped PRM and this turn will not enter training.",
                    session_id,
                    turn_num,
                )
            elif is_terminal_feedback_turn:
                logger.info(
                    "[GRPO] session=%s turn=%d is the terminal answer turn. Skipped PRM and distillation; keeping final reward only.",
                    session_id,
                    turn_num,
                )
            elif prm_skipped_for_verified:
                prm_votes = []
                logger.info(
                    "[GRPO] session=%s turn=%d hit deterministic verified signal. "
                    "Skipped PRM, verified_signal=%.2f, events=%s",
                    session_id,
                    turn_num,
                    verified_signal,
                    verified_events,
                )
            elif not getattr(self, "_prm_enabled", False):
                prm_votes = []
                logger.info(
                    "[GRPO] session=%s turn=%d PRM disabled; local_step_score remains %.2f.",
                    session_id,
                    turn_num,
                    local_step_score,
                )
            else:
                future_context_text = _build_future_trajectory_context(
                    pending,
                    current_turn_num=turn_num,
                )
                prm_val, prm_votes = await self._query_custom_prm(
                    td["messages"],
                    td["response_text"],
                    next_state_text,
                    corrected_final_reward,
                    future_context_text,
                    reference_plan=session_meta.get("plan"),
                )
                if prm_val is not None:
                    prm_local_step_score_raw = prm_val
                    local_step_score = self._prm_residual_scale * prm_local_step_score_raw
                logger.info(
                    "[GRPO] session=%s turn=%d PRM custom votes=%s -> prm_raw=%.1f scaled_local_step_score=%.2f",
                    session_id,
                    turn_num,
                    [vote if vote is not None else "fail" for vote in prm_votes],
                    prm_local_step_score_raw,
                    local_step_score,
                )

            if plan_step_bonus != 0.0:
                logger.info(
                    "[GRPO] session=%s turn=%d deterministic progress bonus +%.2f events=%s -> verified_signal=%.2f",
                    session_id,
                    turn_num,
                    plan_step_bonus,
                    plan_bonus_events,
                    verified_signal,
                )
            elif verified_events:
                logger.info(
                    "[GRPO] session=%s turn=%d deterministic verified events=%s -> verified_signal=%.2f",
                    session_id,
                    turn_num,
                    verified_events,
                    verified_signal,
                )

            if verified_signal_group_decay > 0.0:
                logger.info(
                    "[GRPO] session=%s turn=%d deterministic group-rarity decay applied: "
                    "verified_signal_raw=%.2f adjusted=%.2f decay=%.2f details=%s",
                    session_id,
                    turn_num,
                    verified_signal_raw_before_group_decay,
                    verified_signal,
                    verified_signal_group_decay,
                    verified_signal_group_decay_details,
                )

            if self._local_step_score_abs_clip > 0.0:
                clipped_local_step_score = max(
                    -self._local_step_score_abs_clip,
                    min(self._local_step_score_abs_clip, local_step_score),
                )
                if clipped_local_step_score != local_step_score:
                    logger.info(
                        "[GRPO] session=%s turn=%d local_step_score clipped %.2f -> %.2f (abs_clip=%.2f)",
                        session_id,
                        turn_num,
                        local_step_score,
                        clipped_local_step_score,
                        self._local_step_score_abs_clip,
                    )
                local_step_score = clipped_local_step_score

            if self._pure_grpo_episode_reward_only:
                distill_result = {
                    "accepted": False,
                    "votes": [],
                    "hint": "",
                    "skipped_reason": "pure_grpo_episode_reward_only",
                }
            elif self._disable_distill:
                skipped_reason = "disabled_by_env"
                if is_terminal_feedback_turn:
                    skipped_reason = "terminal_feedback_turn"
                elif forbidden_codeblock_output_reason:
                    skipped_reason = forbidden_codeblock_output_reason
                elif prm_skipped_for_verified:
                    skipped_reason = "verified_signal_turn"
                distill_result = {
                    "accepted": False,
                    "votes": [],
                    "hint": "",
                    "skipped_reason": skipped_reason,
                }
            elif prm_skipped_for_verified:
                distill_result = {
                    "accepted": False,
                    "votes": [],
                    "hint": "",
                    "skipped_reason": "verified_signal_turn",
                }
            elif is_terminal_feedback_turn:
                distill_result = {
                    "accepted": False,
                    "votes": [],
                    "hint": "",
                    "skipped_reason": "terminal_feedback_turn",
                }
            elif forbidden_codeblock_output_reason:
                distill_result = await self._build_fixed_hint_distill_result(
                    session_id=session_id,
                    turn_num=turn_num,
                    turn_data=td,
                    hint_text=_FORBIDDEN_CODEBLOCK_HINT,
                    skipped_reason=forbidden_codeblock_output_reason,
                    reference_plan=session_meta.get("plan"),
                )
            else:
                distill_result = await self._run_distill_hint_judge(session_id, turn_num, td, next_state_text, next_state_role)

            turn_total_reward_unscaled, applied_reward_mode = self._compose_turn_total_reward(
                training_final_reward=training_final_reward,
                corrected_final_reward=corrected_final_reward,
                local_step_score=local_step_score,
                verified_signal=verified_signal,
                prm_skipped_for_verified=prm_skipped_for_verified,
                is_exec_error=is_exec_error,
                is_retry_format_error=is_retry_format_error,
                is_premature_final_answer_retry=is_premature_final_answer_retry,
                is_final_format_error=is_final_format_error,
                is_terminal_feedback_turn=is_terminal_feedback_turn,
            )
            turn_total_reward = turn_total_reward_unscaled * turn_reward_scale
            (
                turn_total_reward,
                confirmed_error_turn_reward_ceiling_applied,
            ) = self._apply_confirmed_error_turn_reward_ceiling(
                turn_total_reward=turn_total_reward,
                is_confirmed_error_turn=is_confirmed_error_turn,
            )
            if confirmed_error_turn_reward_ceiling_applied:
                turn_total_reward_unscaled = (
                    turn_total_reward / turn_reward_scale
                    if turn_reward_scale > 0.0
                    else turn_total_reward
                )
                logger.info(
                    "[GRPO] session=%s turn=%d confirmed error reward capped at %.4f",
                    session_id,
                    turn_num,
                    turn_total_reward,
                )
            (
                turn_total_reward,
                premature_final_terminal_min_reward_applied,
            ) = self._apply_premature_final_terminal_min_reward(
                turn_total_reward=turn_total_reward,
                is_premature_final_answer_episode=is_premature_final_answer_episode,
                is_terminal_feedback_turn=is_terminal_feedback_turn,
            )
            if premature_final_terminal_min_reward_applied:
                turn_total_reward_unscaled = (
                    turn_total_reward / turn_reward_scale
                    if turn_reward_scale > 0.0
                    else turn_total_reward
                )
                logger.info(
                    "[GRPO] session=%s turn=%d premature-final terminal reward forced to %.4f",
                    session_id,
                    turn_num,
                    turn_total_reward,
                )
            (
                turn_total_reward,
                wrong_final_answer_turn_min_penalty_applied,
            ) = self._apply_wrong_final_answer_turn_min_penalty(
                turn_total_reward=turn_total_reward,
                corrected_final_reward=corrected_final_reward,
                is_retry_format_error=is_retry_format_error,
                is_final_format_error=is_final_format_error,
                is_terminal_feedback_turn=is_terminal_feedback_turn,
            )
            if wrong_final_answer_turn_min_penalty_applied:
                turn_total_reward_unscaled = (
                    turn_total_reward / turn_reward_scale
                    if turn_reward_scale > 0.0
                    else turn_total_reward
                )
                logger.info(
                    "[GRPO] session=%s turn=%d wrong final answer terminal reward capped at %.4f",
                    session_id,
                    turn_num,
                    turn_total_reward,
                )
            verified_process_floor_eligible = (
                bool(verified_positive_components)
                and verified_signal_raw_before_group_decay > 0.0
                and not _has_verified_negative_event(verified_events)
            )
            if (
                verified_process_floor_eligible
                and not is_exec_error
                and not is_retry_format_error
                and not is_final_format_error
                and not is_terminal_feedback_turn
                and self._verified_process_reward_floor > 0.0
                and turn_total_reward < self._verified_process_reward_floor
            ):
                logger.info(
                    "[GRPO] session=%s turn=%d verified process reward floored %.4f -> %.4f",
                    session_id,
                    turn_num,
                    turn_total_reward,
                    self._verified_process_reward_floor,
                )
                turn_total_reward = self._verified_process_reward_floor
                turn_total_reward_unscaled = (
                    turn_total_reward / turn_reward_scale
                    if turn_reward_scale > 0.0
                    else turn_total_reward
                )

            if self._pure_grpo_episode_reward_only:
                turn_total_reward_unscaled = float(training_final_reward)
                turn_total_reward = float(training_final_reward)
                applied_reward_mode = "pure_grpo_episode_reward_broadcast"
                confirmed_error_turn_reward_ceiling_applied = False
                premature_final_terminal_min_reward_applied = False
                wrong_final_answer_turn_min_penalty_applied = False

            recovery_advantage_floor_original_reward = None
            (
                recovery_floored_reward,
                recovery_advantage_floor_applied,
            ) = self._apply_recovery_advantage_floor(
                turn_total_reward=turn_total_reward,
                is_recovery_turn_after_last_error=is_recovery_turn_after_last_error,
                corrected_final_reward=corrected_final_reward,
            )
            if recovery_advantage_floor_applied:
                recovery_advantage_floor_original_reward = float(turn_total_reward)
                turn_total_reward = float(recovery_floored_reward)
                turn_total_reward_unscaled = (
                    turn_total_reward / turn_reward_scale
                    if turn_reward_scale > 0.0
                    else turn_total_reward
                )
                logger.info(
                    "[GRPO] session=%s turn=%d recovery advantage floored %.4f -> %.4f "
                    "(last_confirmed_error_turn=%s, final_corrected=%.4f, reward_mode=%s)",
                    session_id,
                    turn_num,
                    recovery_advantage_floor_original_reward,
                    turn_total_reward,
                    last_confirmed_error_turn,
                    corrected_final_reward,
                    applied_reward_mode,
                )

            # In the maintained RL launchers, Slime is run with
            # --disable-rewards-normalization, so the submitted per-turn reward
            # is the GRPO advantage consumed by training. In pure-GRPO mode this
            # value is already z-score normalized by the proxy within the
            # question group before being broadcast to every submitted turn.
            turn_training_advantage_for_drop = float(turn_total_reward)
            if (
                self._drop_positive_confirmed_error_turn_advantage_samples
                and is_confirmed_error_turn
                and confirmed_error_turn_reason
                and train_sample_drop_reason is None
                and turn_training_advantage_for_drop > 0.0
            ):
                train_sample_drop_reason = (
                    f"positive_advantage_confirmed_error_turn:{confirmed_error_turn_reason}"
                )
                td["_train_sample_drop_reason"] = train_sample_drop_reason
                logger.info(
                    "[GRPO] session=%s turn=%d confirmed error has positive training advantage %.4f; "
                    "dropping sample to avoid reinforcing the bad action (reason=%s, reward_mode=%s).",
                    session_id,
                    turn_num,
                    turn_training_advantage_for_drop,
                    confirmed_error_turn_reason,
                    applied_reward_mode,
                )

            turn_stage_reward_counterfactuals: dict[str, Any] = {}
            for stage, stage_signal in (
                session_meta.get("stage_reward_counterfactuals") or {}
            ).items():
                try:
                    stage_final_reward = float(stage_signal.get("final_reward_training", training_final_reward))
                except (TypeError, ValueError):
                    stage_final_reward = float(training_final_reward)
                cf_unscaled, cf_mode = self._compose_turn_total_reward(
                    training_final_reward=stage_final_reward,
                    corrected_final_reward=corrected_final_reward,
                    local_step_score=local_step_score,
                    verified_signal=verified_signal,
                    prm_skipped_for_verified=prm_skipped_for_verified,
                    is_exec_error=is_exec_error,
                    is_retry_format_error=is_retry_format_error,
                    is_premature_final_answer_retry=is_premature_final_answer_retry,
                    is_final_format_error=is_final_format_error,
                    is_terminal_feedback_turn=is_terminal_feedback_turn,
                )
                cf_total = cf_unscaled * turn_reward_scale
                (
                    cf_total,
                    cf_confirmed_error_turn_reward_ceiling_applied,
                ) = self._apply_confirmed_error_turn_reward_ceiling(
                    turn_total_reward=cf_total,
                    is_confirmed_error_turn=is_confirmed_error_turn,
                )
                if cf_confirmed_error_turn_reward_ceiling_applied:
                    cf_unscaled = cf_total / turn_reward_scale if turn_reward_scale > 0.0 else cf_total
                (
                    cf_total,
                    cf_premature_final_terminal_min_reward_applied,
                ) = self._apply_premature_final_terminal_min_reward(
                    turn_total_reward=cf_total,
                    is_premature_final_answer_episode=is_premature_final_answer_episode,
                    is_terminal_feedback_turn=is_terminal_feedback_turn,
                )
                if cf_premature_final_terminal_min_reward_applied:
                    cf_unscaled = cf_total / turn_reward_scale if turn_reward_scale > 0.0 else cf_total
                (
                    cf_total,
                    cf_wrong_final_answer_turn_min_penalty_applied,
                ) = self._apply_wrong_final_answer_turn_min_penalty(
                    turn_total_reward=cf_total,
                    corrected_final_reward=corrected_final_reward,
                    is_retry_format_error=is_retry_format_error,
                    is_final_format_error=is_final_format_error,
                    is_terminal_feedback_turn=is_terminal_feedback_turn,
                )
                if cf_wrong_final_answer_turn_min_penalty_applied:
                    cf_unscaled = cf_total / turn_reward_scale if turn_reward_scale > 0.0 else cf_total
                cf_verified_floor_applied = False
                if (
                    verified_process_floor_eligible
                    and not is_exec_error
                    and not is_retry_format_error
                    and not is_final_format_error
                    and not is_terminal_feedback_turn
                    and self._verified_process_reward_floor > 0.0
                    and cf_total < self._verified_process_reward_floor
                ):
                    cf_total = self._verified_process_reward_floor
                    cf_unscaled = cf_total / turn_reward_scale if turn_reward_scale > 0.0 else cf_total
                    cf_verified_floor_applied = True
                cf_recovery_floor_original_reward = None
                (
                    cf_recovery_floored_reward,
                    cf_recovery_advantage_floor_applied,
                ) = self._apply_recovery_advantage_floor(
                    turn_total_reward=cf_total,
                    is_recovery_turn_after_last_error=is_recovery_turn_after_last_error,
                    corrected_final_reward=corrected_final_reward,
                )
                if cf_recovery_advantage_floor_applied:
                    cf_recovery_floor_original_reward = float(cf_total)
                    cf_total = float(cf_recovery_floored_reward)
                    cf_unscaled = cf_total / turn_reward_scale if turn_reward_scale > 0.0 else cf_total
                turn_stage_reward_counterfactuals[str(stage)] = {
                    "stage": str(stage),
                    "reward_profile": copy.deepcopy(stage_signal.get("reward_profile") or {}),
                    "final_reward_group_normalized": stage_signal.get("final_reward_group_normalized"),
                    "final_reward_training": stage_final_reward,
                    "final_reward_raw_group_decay": copy.deepcopy(
                        stage_signal.get("final_reward_raw_group_decay") or {}
                    ),
                    "total_reward_unscaled": float(cf_unscaled),
                    "total_reward": float(cf_total),
                    "advantage_pre_normalization": float(cf_total),
                    "advantage_note": (
                        "Counterfactual GRPO pre-normalization advantage for this turn under this "
                        "curriculum stage equals the counterfactual per-turn reward."
                    ),
                    "reward_mode": cf_mode,
                    "turn_reward_scale": float(turn_reward_scale),
                    "execution_error_turn_penalty": (
                        float(self._execution_error_turn_penalty)
                        if is_exec_error
                        and not is_retry_format_error
                        and not is_final_format_error
                        and not is_terminal_feedback_turn
                        else 0.0
                    ),
                    "wrong_final_answer_turn_min_penalty": float(
                        self._wrong_final_answer_turn_min_penalty
                    ),
                    "wrong_final_answer_turn_min_penalty_applied": bool(
                        cf_wrong_final_answer_turn_min_penalty_applied
                    ),
                    "premature_final_answer_retry": bool(is_premature_final_answer_retry),
                    "premature_final_answer_episode": bool(is_premature_final_answer_episode),
                    "premature_final_retry_reward": float(self._premature_final_retry_reward),
                    "premature_final_terminal_min_reward": float(
                        self._premature_final_terminal_min_reward
                    ),
                    "premature_final_terminal_min_reward_applied": bool(
                        cf_premature_final_terminal_min_reward_applied
                    ),
                    "confirmed_error_turn": bool(is_confirmed_error_turn),
                    "confirmed_error_turn_reward_ceiling": float(
                        self._confirmed_error_turn_reward_ceiling
                    ),
                    "confirmed_error_turn_reward_ceiling_applied": bool(
                        cf_confirmed_error_turn_reward_ceiling_applied
                    ),
                    "verified_process_floor_applied": bool(cf_verified_floor_applied),
                    "recovery_turn_after_last_error": bool(
                        is_recovery_turn_after_last_error
                    ),
                    "last_confirmed_error_turn": last_confirmed_error_turn,
                    "recovery_advantage_floor_applied": bool(
                        cf_recovery_advantage_floor_applied
                    ),
                    "recovery_advantage_floor": float(self._recovery_advantage_floor),
                    "recovery_advantage_floor_original_reward": (
                        float(cf_recovery_floor_original_reward)
                        if cf_recovery_floor_original_reward is not None
                        else None
                    ),
                }

            self._append_turn_audit_record(
                self._build_turn_audit_record(
                    session_id=session_id,
                    session_meta=session_meta,
                    turn_num=turn_num,
                    turn_data=td,
                    next_state_text=next_state_text,
                    next_state_role=next_state_role,
                    final_reward_training=training_final_reward,
                    prm_local_step_score_raw=prm_local_step_score_raw,
                    local_step_score=local_step_score,
                    verified_signal=verified_signal,
                    verified_signal_raw_before_group_decay=verified_signal_raw_before_group_decay,
                    verified_signal_group_decay=verified_signal_group_decay,
                    verified_signal_group_decay_details=verified_signal_group_decay_details,
                    verified_events=verified_events,
                    prm_skipped_for_verified=prm_skipped_for_verified,
                    turn_total_reward_unscaled=turn_total_reward_unscaled,
                    turn_total_reward=turn_total_reward,
                    prm_votes=prm_votes,
                    distill_result=distill_result,
                    is_exec_error=is_exec_error,
                    is_retry_format_error=is_retry_format_error,
                    is_missing_action_retry=is_missing_action_retry,
                    is_premature_final_answer_retry=is_premature_final_answer_retry,
                    is_premature_final_answer_episode=is_premature_final_answer_episode,
                    is_final_format_error=is_final_format_error,
                    forbidden_codeblock_output_reason=forbidden_codeblock_output_reason,
                    plan_step_bonus=plan_step_bonus,
                    plan_bonus_events=plan_bonus_events,
                    progress_info=progress_info,
                    train_sample_drop_reason=train_sample_drop_reason,
                    reward_mode=applied_reward_mode,
                    turn_action_category=turn_action_category,
                    turn_reward_scale=turn_reward_scale,
                    stage_reward_counterfactuals=turn_stage_reward_counterfactuals,
                    confirmed_error_turn_reward_ceiling_applied=(
                        confirmed_error_turn_reward_ceiling_applied
                    ),
                    wrong_final_answer_turn_min_penalty_applied=(
                        wrong_final_answer_turn_min_penalty_applied
                    ),
                    premature_final_terminal_min_reward_applied=(
                        premature_final_terminal_min_reward_applied
                    ),
                    is_recovery_turn_after_last_error=is_recovery_turn_after_last_error,
                    last_confirmed_error_turn=last_confirmed_error_turn,
                    recovery_advantage_floor_applied=recovery_advantage_floor_applied,
                    recovery_advantage_floor_original_reward=(
                        recovery_advantage_floor_original_reward
                    ),
                )
            )

            logger.info(
                "[GRPO] session=%s turn=%d -> total_reward = %.2f "
                "(reward_mode=%s, action_category=%s, reward_scale=%.2f, total_reward_unscaled=%.2f, "
                "final_training=%.4f, final_corrected=%.1f, prm_local_step_score_raw=%.1f, "
                "local_step_score=%.2f, verified_signal=%.2f, prm_skipped_for_verified=%s, "
                "retry_format_error=%s, premature_final_retry=%s, final_format_error=%s, "
                "terminal_turn=%s), distill_acc=%s",
                session_id,
                turn_num,
                turn_total_reward,
                applied_reward_mode,
                turn_action_category,
                turn_reward_scale,
                turn_total_reward_unscaled,
                training_final_reward,
                corrected_final_reward,
                prm_local_step_score_raw,
                local_step_score,
                verified_signal,
                prm_skipped_for_verified,
                is_retry_format_error,
                is_premature_final_answer_retry,
                is_final_format_error,
                is_terminal_feedback_turn,
                distill_result.get("accepted"),
            )

            if (
                not self._pure_grpo_episode_reward_only
                and self._should_drop_zero_reward_rl_only_sample(turn_total_reward, distill_result)
            ):
                logger.info(
                    "[GRPO] session=%s turn=%d dropped before submit: RL-only sample with zero reward "
                    "(total_reward=%.2f, final_training=%.4f, prm_local_step_score_raw=%.1f, "
                    "local_step_score=%.2f, verified_signal=%.2f, terminal_turn=%s, reason=no_hint_and_zero_reward)",
                    session_id,
                    turn_num,
                    turn_total_reward,
                    training_final_reward,
                    prm_local_step_score_raw,
                    local_step_score,
                    verified_signal,
                    is_terminal_feedback_turn,
                )
                continue

            if distill_result.get("accepted"):
                train_metadata = self._build_sample_train_metadata(
                    session_id=session_id,
                    session_meta=session_meta,
                    turn_num=turn_num,
                    submission_mode="distill",
                )
                await self._submit_turn_sample(
                    td,
                    session_id,
                    distill_result,
                    turn_total_reward,
                    group_id,
                    reward_scale=turn_reward_scale,
                    train_metadata=train_metadata,
                )
            else:
                train_metadata = self._build_sample_train_metadata(
                    session_id=session_id,
                    session_meta=session_meta,
                    turn_num=turn_num,
                    submission_mode="rl_only",
                )
                await self._submit_rl_turn_sample(
                    td,
                    session_id,
                    turn_total_reward,
                    group_id,
                    reward_scale=turn_reward_scale,
                    train_metadata=train_metadata,
                )

        if session_id in self._session_metadata:
            session_meta = copy.deepcopy(self._session_metadata.pop(session_id, {}))
        else:
            session_meta = copy.deepcopy(prepared.get("session_meta_snapshot") or session_meta)
        session_meta["original_final_reward"] = original_final_reward
        session_meta["final_reward_pre_length_penalty"] = pre_length_corrected_final_reward
        session_meta["final_reward_corrected"] = corrected_final_reward
        session_meta["final_reward_group_normalized"] = float(grouped_final_reward)
        session_meta["final_reward_group_normalization_source"] = float(
            prepared.get("group_normalization_reward", pre_length_corrected_final_reward)
        )
        group_normalization_source_details = copy.deepcopy(
            prepared.get("group_normalization_source_details") or {}
        )
        session_meta["final_reward_group_normalization_source_details"] = group_normalization_source_details
        session_meta["final_reward_group_normalization_source_mode"] = group_normalization_source_details.get(
            "mode"
        )
        session_meta["final_reward_group_normalization_pre_length_source"] = group_normalization_source_details.get(
            "pre_length_source"
        )
        session_meta["final_reward_group_normalization_post_length_source"] = group_normalization_source_details.get(
            "post_length_source"
        )
        session_meta["final_reward_group_normalization_quality_penalty"] = group_normalization_source_details.get(
            "quality_penalty"
        )
        session_meta["final_reward_group_normalization_quality_penalty_raw"] = group_normalization_source_details.get(
            "quality_penalty_raw"
        )
        session_meta["final_reward_group_normalization_quality_penalty_applied"] = group_normalization_source_details.get(
            "quality_penalty_applied"
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_skipped_by_group_accuracy"
        ] = group_normalization_source_details.get("quality_penalty_skipped_by_group_accuracy")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_accuracy"
        ] = group_normalization_source_details.get("quality_penalty_group_accuracy")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_accuracy_threshold"
        ] = group_normalization_source_details.get(
            "quality_penalty_group_accuracy_threshold"
        )
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_gate_applied"
        ] = group_normalization_source_details.get("quality_penalty_group_gate_applied")
        session_meta[
            "final_reward_group_normalization_quality_penalty_group_gate_reason"
        ] = group_normalization_source_details.get("quality_penalty_group_gate_reason")
        session_meta["final_reward_group_normalization_execution_error_count"] = group_normalization_source_details.get(
            "execution_error_count"
        )
        session_meta[
            "final_reward_group_normalization_retry_format_error_count"
        ] = group_normalization_source_details.get("retry_format_error_count")
        session_meta[
            "final_reward_group_normalization_final_format_error_count"
        ] = group_normalization_source_details.get("final_format_error_count")
        session_meta[
            "final_reward_group_normalization_premature_final_answer_retry_count"
        ] = group_normalization_source_details.get("premature_final_answer_retry_count")
        session_meta[
            "final_reward_group_normalization_premature_final_answer_episode_count"
        ] = group_normalization_source_details.get("premature_final_answer_episode_count")
        session_meta[
            "final_reward_group_normalization_premature_final_answer_count"
        ] = group_normalization_source_details.get("premature_final_answer_count")
        session_meta["final_reward_training"] = float(training_final_reward)
        session_meta["zero_accuracy_resample_attempt"] = prepared.get(
            "zero_accuracy_resample_attempt"
        )
        session_meta["zero_accuracy_resample_attempts_total"] = prepared.get(
            "zero_accuracy_resample_attempts_total"
        )
        session_meta["zero_accuracy_resample_baseline_group_count"] = prepared.get(
            "zero_accuracy_resample_baseline_group_count"
        )
        session_meta["zero_accuracy_resample_baseline_session_count"] = prepared.get(
            "zero_accuracy_resample_baseline_session_count"
        )
        session_meta["zero_accuracy_resample_normalization_group_size"] = prepared.get(
            "zero_accuracy_resample_normalization_group_size",
            prepared.get("normalization_group_size"),
        )
        session_meta["success_length_penalty"] = float(
            prepared.get("success_length_penalty", 0.0) or 0.0
        )
        session_meta["success_length_penalty_turns"] = int(
            prepared.get("success_length_penalty_turns", len(pending)) or 0
        )
        session_meta["success_length_penalty_per_turn"] = float(
            prepared.get("success_length_penalty_per_turn", self._success_length_penalty_per_turn) or 0.0
        )
        session_meta["success_length_penalty_candidate"] = float(
            prepared.get("success_length_penalty_candidate", 0.0) or 0.0
        )
        session_meta["success_length_penalty_candidate_corrected_final_reward"] = float(
            prepared.get(
                "success_length_penalty_candidate_corrected_final_reward",
                corrected_final_reward,
            )
            or 0.0
        )
        session_meta["success_length_penalty_group_accuracy"] = prepared.get(
            "success_length_penalty_group_accuracy"
        )
        session_meta["success_length_penalty_group_accuracy_threshold"] = float(
            prepared.get(
                "success_length_penalty_group_accuracy_threshold",
                self._success_length_penalty_group_accuracy_threshold,
            )
            or 0.0
        )
        session_meta["success_length_penalty_group_correct_count"] = prepared.get(
            "success_length_penalty_group_correct_count"
        )
        session_meta["success_length_penalty_group_size"] = prepared.get(
            "success_length_penalty_group_size"
        )
        session_meta["success_length_penalty_group_gate_applied"] = bool(
            prepared.get("success_length_penalty_group_gate_applied", False)
        )
        session_meta["success_length_penalty_group_gate_reason"] = prepared.get(
            "success_length_penalty_group_gate_reason"
        )
        session_meta["wrong_final_answer_turn_min_penalty"] = float(
            self._wrong_final_answer_turn_min_penalty
        )
        session_meta["premature_final_retry_reward"] = float(self._premature_final_retry_reward)
        session_meta["premature_final_terminal_min_reward"] = float(
            self._premature_final_terminal_min_reward
        )
        session_meta["confirmed_error_turn_reward_ceiling"] = float(
            self._confirmed_error_turn_reward_ceiling
        )
        session_meta["episode_groundedness_score"] = groundedness_score
        session_meta["episode_groundedness_votes"] = (
            [vote if vote is not None else "fail" for vote in groundedness_votes]
            if groundedness_votes is not None
            else None
        )
        session_meta["episode_groundedness_raw_texts"] = groundedness_raw_texts
        # Strip plan/curriculum fields — they are large and not needed in the audit log.
        for _key in (
            "plan", "plan_tools", "toolkit", "gt_code", "gt_dataflow_steps",
            "curriculum_stage", "curriculum_reward_profile",
        ):
            session_meta.pop(_key, None)
        self._append_session_audit_record(
            {
                "record_type": "session_audit",
                "timestamp": time.time(),
                **session_meta,
                "session_id": session_id,
                "group_id": session_meta.get("group_id", group_id),
                "question_id": self._normalize_question_id(
                    session_meta.get("question_id"),
                    session_meta.get("group_id", group_id),
                ),
                "turn_count_collected": len(pending),
                "mode": "train",
                "final_reward_group_key": list(group_key),
                "final_reward_group_size_target": int(self._final_reward_group_size),
                "final_reward_group_size_realized": realized_group_size,
                "final_reward_group_partial_flush": bool(is_partial_flush),
            }
        )
        self._mark_session_finalized(session_id)
        self._session_group_ids.pop(session_id, None)

    def _append_success_replay_replaced_session_audit(
        self,
        prepared: dict[str, Any],
        *,
        group_key: tuple[Any, Any],
        original_group_size: int,
        original_correct_count: int,
        replay_entry: dict[str, Any],
        is_partial_flush: bool,
    ) -> None:
        session_id = str(prepared.get("session_id") or "")
        pending = prepared.get("pending") or {}
        group_id = prepared.get("group_id")
        if session_id in self._session_metadata:
            session_meta = copy.deepcopy(self._session_metadata.pop(session_id, {}))
        else:
            session_meta = copy.deepcopy(prepared.get("session_meta_snapshot") or {})
        session_meta.update(
            {
                "experience_replay_used": True,
                "experience_replay_mode": "replace_one",
                "experience_replay_replaced_by_success": True,
                "experience_replay_replaced_session_id": session_id,
                "experience_replay_source_session_id": replay_entry.get(
                    "experience_replay_source_session_id"
                ),
                "experience_replay_stage": replay_entry.get("experience_replay_stage"),
                "experience_replay_question_id": replay_entry.get(
                    "experience_replay_question_id"
                ),
                "experience_replay_original_group_correct_count": int(
                    original_correct_count
                ),
                "experience_replay_original_group_size": int(original_group_size),
                "experience_replay_original_group_accuracy": (
                    float(original_correct_count) / float(original_group_size)
                    if original_group_size > 0
                    else 0.0
                ),
                "final_reward_corrected": prepared.get("corrected_final_reward"),
                "final_reward_pre_length_penalty": prepared.get(
                    "pre_length_corrected_final_reward"
                ),
                "final_reward_group_normalization_source": prepared.get(
                    "group_normalization_reward"
                ),
                "final_reward_group_normalization_source_details": copy.deepcopy(
                    prepared.get("group_normalization_source_details") or {}
                ),
            }
        )
        for _key in (
            "plan", "plan_tools", "toolkit", "gt_code", "gt_dataflow_steps",
            "curriculum_stage", "curriculum_reward_profile",
        ):
            session_meta.pop(_key, None)
        self._append_session_audit_record(
            {
                "record_type": "session_audit",
                "timestamp": time.time(),
                **session_meta,
                "session_id": session_id,
                "group_id": session_meta.get("group_id", group_id),
                "question_id": self._normalize_question_id(
                    session_meta.get("question_id"),
                    session_meta.get("group_id", group_id),
                ),
                "turn_count_collected": len(pending),
                "mode": "train_replaced_by_success_replay",
                "final_reward_group_key": list(group_key),
                "final_reward_group_size_target": int(self._final_reward_group_size),
                "final_reward_group_size_realized": int(original_group_size),
                "final_reward_group_partial_flush": bool(is_partial_flush),
            }
        )
        self._mark_session_finalized(session_id)
        self._session_group_ids.pop(session_id, None)

    async def _evaluate_session_group(
        self,
        *,
        group_key: tuple[Any, Any],
        grouped_sessions: list[dict[str, Any]],
        is_partial_flush: bool,
    ) -> None:
        prepared_sessions = [
            await self._prepare_session_final_reward(
                entry["session_id"],
                float(entry["final_reward"]),
                entry["pending"],
            )
            for entry in grouped_sessions
        ]
        original_group_size = len(prepared_sessions)
        original_correct_count = sum(
            1
            for item in prepared_sessions
            if float(item.get("pre_length_corrected_final_reward", 0.0) or 0.0) > 0.0
        )
        replay_entry = self._build_success_replay_entry(
            prepared_sessions=prepared_sessions,
            original_correct_count=original_correct_count,
            original_group_size=original_group_size,
            group_key=group_key,
        )
        replaced_session: dict[str, Any] | None = None
        training_sessions = list(prepared_sessions)
        if (
            replay_entry is not None
            and replay_entry.get("experience_replay_mode") == "replace_one"
        ):
            replacement_idx = self._select_success_replay_replacement_index(prepared_sessions)
            if replacement_idx is not None:
                replaced_session = prepared_sessions[replacement_idx]
                replay_entry["experience_replay_replaced_session_id"] = replaced_session.get(
                    "session_id"
                )
                replay_entry["experience_replay_normalization_group_size"] = int(
                    original_group_size
                )
                training_sessions[replacement_idx] = replay_entry
                logger.info(
                    "[GRPO] success replay replace_one selected session=%s at index=%d "
                    "for group_key=%s source_session=%s",
                    replaced_session.get("session_id"),
                    replacement_idx,
                    group_key,
                    replay_entry.get("experience_replay_source_session_id"),
                )
            else:
                replay_entry = None

        if replay_entry is not None and replay_entry.get("experience_replay_mode") == "anchor":
            current_normalization_sessions = prepared_sessions + [replay_entry]
            finalization_sessions = prepared_sessions
        else:
            current_normalization_sessions = training_sessions
            finalization_sessions = training_sessions

        zero_baseline_groups = self._get_zero_accuracy_baseline_groups(group_key)
        zero_baseline_sessions = self._flatten_zero_accuracy_baseline_groups(zero_baseline_groups)
        zero_baseline_prefix_count = len(zero_baseline_sessions)
        normalization_sessions = zero_baseline_sessions + current_normalization_sessions
        finalization_indices = [
            zero_baseline_prefix_count + idx
            for idx in range(len(finalization_sessions))
        ]
        zero_attempt_index = len(zero_baseline_groups) + 1
        zero_attempts_total = (
            zero_attempt_index
            if original_correct_count >= self._zero_accuracy_min_correct
            else min(self._zero_accuracy_max_attempts, zero_attempt_index)
        )

        self._apply_success_length_penalty_group_gate(
            normalization_sessions,
            group_correct_count=original_correct_count,
            group_size=original_group_size,
        )
        for prepared in prepared_sessions:
            self._remember_success_replay_candidate(prepared)
        normalization_group_size = len(normalization_sessions)
        self._attach_success_replay_metadata(
            finalization_sessions,
            replay_anchor=replay_entry,
            original_correct_count=original_correct_count,
            original_group_size=original_group_size,
            normalization_group_size=normalization_group_size,
        )
        if replay_entry is not None:
            replay_entry["experience_replay_normalization_group_size"] = int(
                normalization_group_size
            )
        for prepared in finalization_sessions:
            prepared["zero_accuracy_resample_attempt"] = int(zero_attempt_index)
            prepared["zero_accuracy_resample_attempts_total"] = int(zero_attempts_total)
            prepared["zero_accuracy_resample_baseline_group_count"] = int(len(zero_baseline_groups))
            prepared["zero_accuracy_resample_baseline_session_count"] = int(zero_baseline_prefix_count)
            prepared["zero_accuracy_resample_normalization_group_size"] = int(normalization_group_size)
        if replaced_session is not None and replay_entry is not None:
            replaced_session["experience_replay_replaced_by_success"] = True
            replaced_session["experience_replay_replaced_session_id"] = replaced_session.get(
                "session_id"
            )
            self._append_success_replay_replaced_session_audit(
                replaced_session,
                group_key=group_key,
                original_group_size=original_group_size,
                original_correct_count=original_correct_count,
                replay_entry=replay_entry,
                is_partial_flush=is_partial_flush,
            )

        corrected_rewards = [float(item["corrected_final_reward"]) for item in normalization_sessions]
        group_bonus_source_rewards = [
            float(
                item.get(
                    "group_normalization_reward",
                    item.get("pre_length_corrected_final_reward", item["corrected_final_reward"]),
                )
            )
            for item in normalization_sessions
        ]
        reward_profiles = [
            _normalize_curriculum_reward_profile(item.get("curriculum_reward_profile"))
            for item in normalization_sessions
        ]
        reward_profile_override, reward_override_metadata = self._get_single_group_reward_profile_override(
            finalization_sessions
        )
        effective_reward_profiles = (
            [copy.deepcopy(reward_profile_override) for _ in normalization_sessions]
            if reward_profile_override is not None
            else reward_profiles
        )
        if self._pure_grpo_episode_reward_only:
            effective_reward_profiles = [
                {"final_reward_raw_scale": 0.0, "final_reward_group_bonus_scale": 1.0}
                for _ in normalization_sessions
            ]
        if self._pure_grpo_episode_reward_only:
            grouped_final_rewards, training_final_rewards, raw_group_decay_infos = (
                self._compose_pure_grpo_training_final_rewards(group_bonus_source_rewards)
            )
        else:
            grouped_final_rewards, training_final_rewards, raw_group_decay_infos = self._compose_training_final_rewards(
                corrected_rewards,
                reward_profiles=effective_reward_profiles,
                group_normalization_rewards=group_bonus_source_rewards,
            )
        stage_counterfactual_results: dict[str, dict[str, Any]] = {}
        if self._record_stage_reward_counterfactuals and not self._pure_grpo_episode_reward_only:
            for stage, profile in self._stage_reward_counterfactual_profiles.items():
                (
                    cf_grouped_rewards,
                    cf_training_rewards,
                    cf_raw_group_decay_infos,
                ) = self._compose_training_final_rewards(
                    corrected_rewards,
                    reward_profiles=[copy.deepcopy(profile) for _ in normalization_sessions],
                    group_normalization_rewards=group_bonus_source_rewards,
                )
                stage_counterfactual_results[stage] = {
                    "stage": stage,
                    "reward_profile": copy.deepcopy(profile),
                    "grouped_final_rewards": cf_grouped_rewards,
                    "training_final_rewards": cf_training_rewards,
                    "raw_group_decay_infos": cf_raw_group_decay_infos,
                }
        for prepared, effective_reward_profile, raw_group_decay_info in zip(
            normalization_sessions,
            effective_reward_profiles,
            raw_group_decay_infos,
            strict=True,
        ):
            prepared["effective_reward_profile"] = copy.deepcopy(effective_reward_profile)
            prepared["effective_reward_profile_override"] = copy.deepcopy(reward_override_metadata)
            prepared["final_reward_raw_group_decay"] = copy.deepcopy(raw_group_decay_info)
        for idx, prepared in enumerate(finalization_sessions):
            if not stage_counterfactual_results:
                continue
            norm_idx = finalization_indices[idx]
            prepared["stage_reward_counterfactuals"] = {
                stage: {
                    "stage": stage,
                    "reward_profile": copy.deepcopy(result["reward_profile"]),
                    "final_reward_group_normalized": float(result["grouped_final_rewards"][norm_idx]),
                    "final_reward_training": float(result["training_final_rewards"][norm_idx]),
                    "final_reward_raw_group_decay": copy.deepcopy(result["raw_group_decay_infos"][norm_idx]),
                    "advantage_pre_normalization": float(result["training_final_rewards"][norm_idx]),
                    "advantage_note": (
                        "Counterfactual terminal reward under this curriculum stage. "
                        "Per-turn GRPO pre-normalization advantages are recorded in turn audit records."
                    ),
                }
                for stage, result in stage_counterfactual_results.items()
            }
        group_verified_success_hit_counts = self._compute_group_verified_success_hit_counts(
            finalization_sessions
        )

        logger.info(
            "[GRPO] final-reward group key=%s partial_flush=%s corrected=%s "
            "group_bonus_source=%s grouped_bonus=%s "
            "training=%s raw_group_decay=%s reward_profiles=%s effective_reward_profiles=%s "
            "stage_counterfactuals=%s single_group_reward_override=%s verified_group_hit_counts=%s "
            "pure_grpo_episode_reward_only=%s zero_resample={attempt:%d,baseline_groups:%d,baseline_sessions:%d,normalization_group_size:%d}",
            group_key,
            is_partial_flush,
            corrected_rewards,
            group_bonus_source_rewards,
            grouped_final_rewards,
            training_final_rewards,
            raw_group_decay_infos,
            reward_profiles,
            effective_reward_profiles,
            {
                stage: result["training_final_rewards"]
                for stage, result in stage_counterfactual_results.items()
            },
            reward_override_metadata,
            group_verified_success_hit_counts,
            self._pure_grpo_episode_reward_only,
            zero_attempt_index,
            len(zero_baseline_groups),
            zero_baseline_prefix_count,
            normalization_group_size,
        )

        realized_group_size = len(finalization_sessions)
        for idx, prepared in enumerate(finalization_sessions):
            norm_idx = finalization_indices[idx]
            grouped_final_reward = grouped_final_rewards[norm_idx]
            training_final_reward = training_final_rewards[norm_idx]
            prepared["realized_group_size"] = realized_group_size
            prepared["normalization_group_size"] = normalization_group_size
            await self._finalize_session_training_rewards(
                prepared,
                grouped_final_reward=float(grouped_final_reward),
                training_final_reward=float(training_final_reward),
                is_partial_flush=is_partial_flush,
                group_key=group_key,
                group_verified_success_hit_counts=group_verified_success_hit_counts,
            )
        self._update_zero_accuracy_baseline_history(
            group_key=group_key,
            prepared_sessions=prepared_sessions,
            original_correct_count=original_correct_count,
            is_partial_flush=is_partial_flush,
        )

    async def _evaluate_entire_session(self, session_id: str, final_reward: float, pending: dict):
        prepared = await self._prepare_session_final_reward(
            session_id,
            float(final_reward),
            pending,
        )
        self._apply_success_length_penalty_group_gate([prepared])
        prepared["realized_group_size"] = 1
        pure_episode_reward_source = float(
            prepared.get(
                "group_normalization_reward",
                prepared.get(
                    "pre_length_corrected_final_reward",
                    prepared["corrected_final_reward"],
                ),
            )
        )
        if self._record_stage_reward_counterfactuals and not self._pure_grpo_episode_reward_only:
            corrected_rewards = [float(prepared["corrected_final_reward"])]
            group_bonus_source_rewards = [
                pure_episode_reward_source
            ]
            prepared["stage_reward_counterfactuals"] = {}
            for stage, profile in self._stage_reward_counterfactual_profiles.items():
                grouped_rewards, training_rewards, raw_group_decay_infos = self._compose_training_final_rewards(
                    corrected_rewards,
                    reward_profiles=[copy.deepcopy(profile)],
                    group_normalization_rewards=group_bonus_source_rewards,
                )
                prepared["stage_reward_counterfactuals"][stage] = {
                    "stage": stage,
                    "reward_profile": copy.deepcopy(profile),
                    "final_reward_group_normalized": float(grouped_rewards[0]),
                    "final_reward_training": float(training_rewards[0]),
                    "final_reward_raw_group_decay": copy.deepcopy(raw_group_decay_infos[0]),
                    "advantage_pre_normalization": float(training_rewards[0]),
                    "advantage_note": (
                        "Counterfactual terminal reward under this curriculum stage. "
                        "Per-turn GRPO pre-normalization advantages are recorded in turn audit records."
                    ),
                }
        if self._pure_grpo_episode_reward_only:
            grouped_rewards, training_rewards, raw_group_decay_infos = (
                self._compose_pure_grpo_training_final_rewards(
                    [pure_episode_reward_source]
                )
            )
            prepared["final_reward_raw_group_decay"] = copy.deepcopy(raw_group_decay_infos[0])
            grouped_final_reward = float(grouped_rewards[0])
            training_final_reward = float(training_rewards[0])
        else:
            grouped_final_reward = 0.0
            training_final_reward = float(prepared["corrected_final_reward"])
        await self._finalize_session_training_rewards(
            prepared,
            grouped_final_reward=grouped_final_reward,
            training_final_reward=training_final_reward,
            is_partial_flush=False,
            group_key=(None, session_id),
            group_verified_success_hit_counts={},
        )

    async def _submit_turn_sample(
        self,
        turn_data: dict,
        session_id: str,
        distill_result: dict,
        reward: float,
        group_id: int,
        *,
        reward_scale: float = 1.0,
        train_metadata: dict[str, Any] | None = None,
    ):
        prompt_ids = turn_data["prompt_ids"]
        response_ids = turn_data["response_ids"]
        drop_reason = turn_data.get("_train_sample_drop_reason")
        if drop_reason is not None:
            logger.info(
                "[GRPO] session=%s group_id=%s distill sample dropped before submit: reason=%s",
                session_id,
                group_id,
                drop_reason,
            )
            return

        if self._disable_train_sample_submission:
            logger.info(
                "[GRPO] session=%s group_id=%s distill sample not submitted because "
                "GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION=1",
                session_id,
                group_id,
            )
            return

        if not self._allow_training_sample_submission(
            session_id=session_id,
            group_id=group_id,
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            mode="distill",
        ):
            return

        teacher_log_probs = distill_result.get("teacher_log_probs") or []
        if len(teacher_log_probs) > len(response_ids):
            teacher_log_probs = teacher_log_probs[: len(response_ids)]
        elif len(teacher_log_probs) < len(response_ids):
            teacher_log_probs = teacher_log_probs + [0.0] * (len(response_ids) - len(teacher_log_probs))
        reward_scale = max(0.0, float(reward_scale))
        if reward_scale != 1.0:
            rollout_log_probs = turn_data["response_logprobs"]
            teacher_log_probs = [
                float(base_lp) + reward_scale * (float(teacher_lp) - float(base_lp))
                for teacher_lp, base_lp in zip(teacher_log_probs, rollout_log_probs, strict=False)
            ]

        sample = Sample()
        sample.prompt = turn_data["prompt_text"]
        sample.response = turn_data["response_text"]
        sample.tokens = prompt_ids + response_ids
        sample.response_length = len(response_ids)
        sample.loss_mask = [1] * len(response_ids)
        sample.rollout_log_probs = turn_data["response_logprobs"]
        sample.teacher_log_probs = torch.tensor(teacher_log_probs, dtype=torch.float32)

        if self._use_topk_distillation:
            K = self.distill_topk
            topk_lp = distill_result.get("teacher_topk_log_probs") or []
            topk_idx = distill_result.get("teacher_topk_indices") or []
            if len(topk_lp) > len(response_ids):
                topk_lp = topk_lp[: len(response_ids)]
                topk_idx = topk_idx[: len(response_ids)]
            elif len(topk_lp) < len(response_ids):
                pad_len = len(response_ids) - len(topk_lp)
                topk_lp = [[0.0] * K] * pad_len + topk_lp
                topk_idx = [list(range(K))] * pad_len + topk_idx
            sample.teacher_topk_log_probs = torch.tensor(topk_lp, dtype=torch.float32)
            sample.teacher_topk_indices = torch.tensor(topk_idx, dtype=torch.long)

        sample.status = Sample.Status.COMPLETED
        sample.index = next(self._index_counter)
        sample.group_index = group_id # Use matched group_id for GRPO!
        sample.reward = {"score": reward}
        sample.train_metadata = copy.deepcopy(train_metadata or {})

        await asyncio.to_thread(self.output_queue.put, (sample.group_index, [sample]))

    async def _submit_rl_turn_sample(
        self,
        turn_data: dict,
        session_id: str,
        reward: float,
        group_id: int,
        *,
        reward_scale: float = 1.0,
        train_metadata: dict[str, Any] | None = None,
    ):
        prompt_ids = turn_data["prompt_ids"]
        response_ids = turn_data["response_ids"]
        response_logprobs = turn_data["response_logprobs"]
        drop_reason = turn_data.get("_train_sample_drop_reason")
        if drop_reason is not None:
            logger.info(
                "[GRPO] session=%s group_id=%s rl-only sample dropped before submit: reason=%s",
                session_id,
                group_id,
                drop_reason,
            )
            return

        if self._disable_train_sample_submission:
            logger.info(
                "[GRPO] session=%s group_id=%s rl-only sample not submitted because "
                "GRPO_DISABLE_TRAIN_SAMPLE_SUBMISSION=1",
                session_id,
                group_id,
            )
            return

        if not self._allow_training_sample_submission(
            session_id=session_id,
            group_id=group_id,
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            mode="rl_only",
        ):
            return

        if len(response_logprobs) > len(response_ids):
            response_logprobs = response_logprobs[: len(response_ids)]
        elif len(response_logprobs) < len(response_ids):
            response_logprobs = response_logprobs + [0.0] * (len(response_ids) - len(response_logprobs))

        sample = Sample()
        sample.prompt = turn_data["prompt_text"]
        sample.response = turn_data["response_text"]
        sample.tokens = prompt_ids + response_ids
        sample.response_length = len(response_ids)
        sample.loss_mask = [1] * len(response_ids)
        sample.rollout_log_probs = response_logprobs
        sample.teacher_log_probs = torch.tensor(response_logprobs, dtype=torch.float32)
        sample.status = Sample.Status.COMPLETED
        sample.index = next(self._index_counter)
        sample.group_index = group_id # Use matched group_id for GRPO!
        sample.reward = {"score": reward}
        sample.train_metadata = copy.deepcopy(train_metadata or {})

        await asyncio.to_thread(self.output_queue.put, (sample.group_index, [sample]))
