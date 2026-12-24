import os

os.environ["GTIFF_SRS_SOURCE"] = "EPSG"
# Pin GDAL/PROJ data only when the conda layout really exists and the caller has not
# already pointed at a valid directory; otherwise let GDAL/PROJ discover their own.
for _env_name, _candidates in (
    ("GDAL_DATA", ("/opt/conda/envs/earth/share/gdal",)),
    (
        "PROJ_LIB",
        (
            "/opt/conda/envs/earth/lib/python3.10/site-packages/pyproj/proj_dir/share/proj",
            "/opt/conda/envs/earth/share/proj",
        ),
    ),
):
    _current = os.environ.get(_env_name, "")
    if _current and os.path.isdir(_current):
        continue
    for _candidate in _candidates:
        if os.path.isdir(_candidate):
            os.environ[_env_name] = _candidate
            break

import json
import logging
import asyncio
import argparse
import ast
import hashlib
import io
import math
import random
import re
import shutil
import sys
import time
import tokenize
import traceback
import uuid
from pathlib import Path
from datetime import datetime

from openai import AsyncOpenAI

# Add the OpenClaw-RL directory to sys.path.
OPENCLAW_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(OPENCLAW_DIR))

# Fallback if config_utils is unavailable.
try:
    from config_utils import load_env, load_config_with_env
except ImportError:
    def load_env(): pass
    def load_config_with_env(path):
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)

from gt_dataflow_utils import (
    evaluate_gt_dataflow_against_runtime,
    extract_gt_dataflow_steps,
)
from system_prompt import build_system_prompt
from code_executor import execute_code, create_namespace
from curriculum_utils import get_question_curriculum_info
try:
    from tool_registry import get_tool_description, list_kits, list_tools
except ImportError:
    get_tool_description = None
    list_kits = None
    list_tools = None

# Switch to the skills_agent directory so relative paths resolve correctly.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Global variables
run_logger = None       # Run-level log (run.log)
temp_dir_path = None
model_name = "skills-agent-lite"
sys_prompt = None


# ---------------------------------------------------------------------------
# Logging utility functions
# ---------------------------------------------------------------------------

def _write_question_log(path: Path, records: list):
    """Write the full record list to a JSON file, overwriting with valid JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def _get_env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw)
        except ValueError:
            value = default
    if minimum is not None and value < minimum:
        value = minimum
    return value


def _get_env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw)
        except ValueError:
            value = default
    if minimum is not None and value < minimum:
        value = minimum
    return value


# Hot-patch escape hatch for long-running RL jobs whose launch environment was
# created before helper-policy defaults were aligned with eval. This is read
# before module-level helper constants and is inherited by code-execution
# subprocesses, so future per-question run_agent.py processes in an active run
# pick up the stricter print/save checks and repeated-call allowance.
FORCE_EVAL_ALIGNED_HELPER_POLICY = _get_env_bool(
    "SKILLS_AGENT_FORCE_EVAL_ALIGNED_HELPER_POLICY",
    True,
)
if FORCE_EVAL_ALIGNED_HELPER_POLICY:
    os.environ["SKILLS_AGENT_REQUIRE_PRINT_IN_CODE"] = "1"
    os.environ["SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS"] = "1"
    os.environ["SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS"] = "1"


# Maximum LLM calls. Each call is one API request and one LLM response.
MAX_TURNS = _get_env_int("SKILLS_AGENT_MAX_TURNS", 21, minimum=1)
EVAL_MAX_TURNS = _get_env_int("SKILLS_AGENT_EVAL_MAX_TURNS", 40, minimum=1)
# LLM API retry configuration for 429s, timeouts, connection drops, and similar instability.
LLM_API_MAX_RETRIES = 5
LLM_API_RETRY_SLEEP_SECONDS = 15
TRAIN_ROLLOUT_TEMPERATURE = float(os.getenv("SKILLS_AGENT_TRAIN_TEMPERATURE", "0.7"))
EVAL_ROLLOUT_TEMPERATURE = float(os.getenv("SKILLS_AGENT_EVAL_TEMPERATURE", "0.1"))
MAIN_REQUEST_TIMEOUT_SECONDS = _get_env_float("SKILLS_AGENT_MAIN_REQUEST_TIMEOUT_SECONDS", 900.0, minimum=1.0)
FORMAT_RETRY_TIMEOUT_SECONDS = _get_env_float("SKILLS_AGENT_FORMAT_RETRY_TIMEOUT_SECONDS", 900.0, minimum=1.0)
SESSION_DONE_TIMEOUT_SECONDS = _get_env_float("SKILLS_AGENT_SESSION_DONE_TIMEOUT_SECONDS", 900.0, minimum=1.0)
SUCCESS_FINAL_REWARD = _get_env_float("SKILLS_AGENT_SUCCESS_FINAL_REWARD", 10.0)
FAILURE_FINAL_REWARD = _get_env_float("SKILLS_AGENT_FAILURE_FINAL_REWARD", -1.0)
INVALID_ACTION_FAILURE_REWARD = _get_env_float(
    "SKILLS_AGENT_INVALID_ACTION_FAILURE_REWARD",
    FAILURE_FINAL_REWARD,
)
REPEATED_BEHAVIOR_FAILURE_REWARD = _get_env_float(
    "SKILLS_AGENT_REPEATED_BEHAVIOR_FAILURE_REWARD",
    FAILURE_FINAL_REWARD,
)
MAIN_REQUEST_MAX_TOKENS = _get_env_int("SKILLS_AGENT_MAIN_MAX_TOKENS", 2048, minimum=1)
EVAL_REQUEST_MAX_TOKENS = _get_env_int("SKILLS_AGENT_EVAL_MAX_TOKENS", 4096, minimum=1)
MAX_CONSECUTIVE_INVALID_ACTION_WARNINGS = _get_env_int(
    "SKILLS_AGENT_MAX_CONSECUTIVE_INVALID_ACTION_WARNINGS",
    3,
    minimum=1,
)
MAX_REPEATED_BEHAVIOR_WARNINGS = _get_env_int(
    "SKILLS_AGENT_MAX_REPEATED_BEHAVIOR_WARNINGS",
    3,
    minimum=1,
)
MAX_PROGRESSIVE_DISCLOSURE_WARNINGS = _get_env_int(
    "SKILLS_AGENT_MAX_PROGRESSIVE_DISCLOSURE_WARNINGS",
    4,
    minimum=1,
)
TOOL_OUTPUT_ROOT = Path(
    os.getenv(
        "SKILLS_AGENT_TOOL_OUTPUT_ROOT",
        str(OPENCLAW_DIR / "benchmark" / "_sandbox_outputs"),
    )
).expanduser()
RESET_TOOL_OUTPUT_BEFORE_QUESTION = _get_env_bool("SKILLS_AGENT_RESET_TOOL_OUTPUT_BEFORE_QUESTION", True)
CLEANUP_TOOL_OUTPUTS = _get_env_bool("SKILLS_AGENT_CLEANUP_TOOL_OUTPUTS", True)
ROLLOUT_ONLY_MODE = _get_env_bool("SKILLS_AGENT_ROLLOUT_ONLY", False)
LEAN_QUESTION_LOGS = _get_env_bool("SKILLS_AGENT_LEAN_QUESTION_LOGS", ROLLOUT_ONLY_MODE)
SKIP_SESSION_DONE = _get_env_bool("SKILLS_AGENT_SKIP_SESSION_DONE", ROLLOUT_ONLY_MODE)
EXTERNAL_API_MODE = _get_env_bool("SKILLS_AGENT_EXTERNAL_API_MODE", False)
REQUIRE_SUCCESSFUL_CODE_EXEC_BEFORE_ANSWER = _get_env_bool(
    "SKILLS_AGENT_REQUIRE_SUCCESSFUL_CODE_EXEC_BEFORE_ANSWER",
    True,
)
MIN_SUCCESSFUL_CODE_EXECS_BEFORE_ANSWER = _get_env_int(
    "SKILLS_AGENT_MIN_SUCCESSFUL_CODE_EXECS_BEFORE_ANSWER",
    1,
    minimum=0,
)
REQUIRE_SUCCESSFUL_EARTH_CALL_BEFORE_ANSWER = _get_env_bool(
    "SKILLS_AGENT_REQUIRE_SUCCESSFUL_EARTH_CALL_BEFORE_ANSWER",
    True,
)
MIN_SUCCESSFUL_EARTH_CALLS_BEFORE_ANSWER = _get_env_int(
    "SKILLS_AGENT_MIN_SUCCESSFUL_EARTH_CALLS_BEFORE_ANSWER",
    1,
    minimum=0,
)
# Agent helper toggles (default: enabled)
REQUIRE_PRINT_IN_CODE = _get_env_bool("SKILLS_AGENT_REQUIRE_PRINT_IN_CODE", True)
REQUIRE_SAVED_TOOL_CALLS = _get_env_bool("SKILLS_AGENT_REQUIRE_SAVED_TOOL_CALLS", True)
ALLOW_REPEATED_EARTH_CALLS = _get_env_bool("SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS", False)
TRUNCATE_OUTPUT = _get_env_bool("SKILLS_AGENT_TRUNCATE_OUTPUT", True)
HARD_ABORT_ON_OBSERVATION_POLICY = _get_env_bool("SKILLS_AGENT_HARD_ABORT_ON_OBSERVATION_POLICY", True)
EVAL_FILELIST_WARNING_ENABLED = _get_env_bool("SKILLS_AGENT_EVAL_FILELIST_WARNING_ENABLED", True)
OBSERVATION_MAX_CHARS = _get_env_int("SKILLS_AGENT_OBSERVATION_MAX_CHARS", 12000, minimum=1)
FULL_FILELIST_MIN_ITEMS = _get_env_int("SKILLS_AGENT_FULL_FILELIST_MIN_ITEMS", 50, minimum=1)
CANONICALIZE_FIRST_FILELIST_TURN = _get_env_bool(
    "SKILLS_AGENT_CANONICALIZE_FIRST_FILELIST_TURN",
    False,
)
CANONICAL_FIRST_FILELIST_SAMPLE_COUNT = _get_env_int(
    "SKILLS_AGENT_CANONICAL_FIRST_FILELIST_SAMPLE_COUNT",
    10,
    minimum=2,
)
POLICY_ABORT_REWARD_DELTA = _get_env_float("SKILLS_AGENT_POLICY_ABORT_REWARD_DELTA", -0.5)
INVALID_ACTION_WARNING_REWARD_DELTA = _get_env_float(
    "SKILLS_AGENT_INVALID_ACTION_WARNING_REWARD_DELTA",
    -0.1,
)
MAX_INVALID_ACTION_WARNING_REWARD_PENALTY = _get_env_float(
    "SKILLS_AGENT_MAX_INVALID_ACTION_WARNING_REWARD_PENALTY",
    1.0,
    minimum=0.0,
)
REQUIRED_TOOL_RULES_ENABLED = _get_env_bool("SKILLS_AGENT_REQUIRED_TOOL_RULES_ENABLED", True)
REQUIRED_TOOL_RULES_APPLY_IN_EVAL = _get_env_bool(
    "SKILLS_AGENT_REQUIRED_TOOL_RULES_APPLY_IN_EVAL",
    False,
)
REQUIRED_TOOL_RULES_BY_QUESTION_ID = {
    "3": {
        "kit": "analysis",
        "tool_name": "count_spikes_from_values",
        "reason": (
            "Question 3 must identify drought-index spikes with the dedicated "
            "count_spikes_from_values tool rather than by guessing or using an ad-hoc count."
        ),
    },
}
_OPENAI_REQUEST_ARG_KEYS = {
    "frequency_penalty",
    "logit_bias",
    "max_completion_tokens",
    "max_tokens",
    "n",
    "parallel_tool_calls",
    "presence_penalty",
    "response_format",
    "seed",
    "stop",
    "stream",
    "temperature",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
}

# Code block extraction regex.
_CODE_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_LETTER_PREFIX_RE = re.compile(r"^([A-Za-z])(?:[.\s]|$)")
_OBSERVATION_TRAILING_PREFIXES = (
    "observation",
    "[system returns observation]",
    "**[system returns observation]**",
)
_PLAN_DOC_HEADER_RE = re.compile(r"^(Parameters|Args|Returns?|Example|Examples)\s*:?\s*$", re.IGNORECASE)
_PLAN_EPOCH_DIR_RE = re.compile(r"epoch_(\d+)", re.IGNORECASE)
_FILE_PATH_EXTENSIONS = (
    ".tif",
    ".tiff",
    ".nc",
    ".hdf",
    ".h5",
    ".json",
    ".csv",
    ".shp",
    ".vrt",
    ".txt",
    ".npy",
    ".npz",
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?:(?<![\w.-])/[^\s,'\"\]\)]+|[A-Za-z]:[\\/][^\s,'\"\]\)]+)"
)
_KIT_TO_SKILL_DIR = {
    "index": "eo-index",
    "inversion": "eo-inversion",
    "perception": "eo-perception",
    "analysis": "eo-analysis",
    "statistics": "eo-statistics",
}
_PLAN_TOOL_KIT_CACHE = None
_PLAN_HINT_ENABLED = _get_env_bool("SKILLS_AGENT_ENABLE_PLAN_HINT", True)
_PLAN_HINT_KEY_OVERRIDE = str(os.getenv("SKILLS_AGENT_PLAN_HINT_KEY", "") or "").strip()
_ALLOW_CURRICULUM_PLAN_FALLBACK = _get_env_bool(
    "SKILLS_AGENT_ALLOW_CURRICULUM_PLAN_FALLBACK",
    False,
)
_FAIL_ON_MISSING_CURRICULUM_PLAN = _get_env_bool(
    "SKILLS_AGENT_FAIL_ON_MISSING_CURRICULUM_PLAN",
    False,
)


def _load_plan_tool_kit_cache() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if list_kits is None or list_tools is None:
        return mapping
    try:
        for kit in list_kits():
            try:
                for tool_name in list_tools(kit):
                    mapping.setdefault(tool_name, kit)
            except Exception:
                continue
    except Exception:
        return {}
    return mapping


def _find_tool_kit(tool_name: str) -> str | None:
    global _PLAN_TOOL_KIT_CACHE
    if tool_name == "get_filelist":
        return "filelist"
    if _PLAN_TOOL_KIT_CACHE is None:
        _PLAN_TOOL_KIT_CACHE = _load_plan_tool_kit_cache()
    return _PLAN_TOOL_KIT_CACHE.get(tool_name)


def _summarize_tool_description(tool_name: str, kit: str | None) -> str:
    if kit in (None, "filelist") or get_tool_description is None:
        return ""
    try:
        raw = get_tool_description(kit, tool_name)
    except Exception:
        return ""

    lines = []
    for line in raw.splitlines():
        stripped = " ".join(line.strip().split())
        if not stripped:
            continue
        if _PLAN_DOC_HEADER_RE.match(stripped):
            break
        lines.append(stripped)

    summary = " ".join(lines).strip()
    if not summary:
        return ""
    return summary if summary.endswith(".") else f"{summary}."


def _tool_specific_plan_advice(tool_name: str) -> str:
    batch_stats_tools = {
        "calc_batch_image_mean",
        "calc_batch_image_mean_mean",
        "calc_batch_image_std",
        "calc_batch_image_max",
        "calc_batch_image_min",
        "count_images_exceeding_threshold_ratio",
        "calculate_threshold_ratio",
    }
    raster_pipeline_tools = {
        "compute_tvdi",
        "lst_single_channel",
        "lst_multi_channel",
        "modis_day_night_lst",
        "split_window",
        "band_ratio",
        "calculate_batch_ndsi",
        "calculate_ndwi",
        "apply_cloud_mask",
        "calculate_tif_average",
        "subtract",
    }
    numeric_summary_tools = {
        "mean",
        "percentage_change",
        "compute_linear_trend",
        "count_spikes_from_values",
        "calculate_tif_average",
        "calc_batch_image_mean_mean",
    }

    if tool_name in batch_stats_tools:
        return "Apply it to the full set of discovered rasters rather than a single sample, and print the returned list or scalar."
    if tool_name in raster_pipeline_tools:
        return "Treat this as an intermediate processing step: print the returned output path(s) and feed those real paths into the next tool."
    if tool_name in numeric_summary_tools:
        return "Use it only after you have printed and sanity-checked the upstream numeric series."
    return ""


def _normalize_plan_text(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    return raw.strip()


def _normalize_plan_tool_names(raw: object) -> list[str]:
    if isinstance(raw, list):
        values = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = re.split(r"[\n,]+", text)
        values = parsed if isinstance(parsed, list) else [parsed]
    else:
        return []

    seen: set[str] = set()
    ordered: list[str] = []
    for item in values:
        tool_name = str(item).strip()
        if not tool_name or tool_name in seen:
            continue
        seen.add(tool_name)
        ordered.append(tool_name)
    return ordered


_PLAN_PAYLOAD_UNSET = object()


def _has_plan_payload(plan_payload: object) -> bool:
    plan_text = _normalize_plan_text(plan_payload)
    return bool(plan_text) or (isinstance(plan_payload, list) and bool(plan_payload))


def _get_question_plan_by_key(question: dict, plan_key: str | None) -> object:
    if not isinstance(question, dict) or not plan_key:
        return None
    return question.get(plan_key)


def _resolve_curriculum_plan_payload(
    question: dict,
    curriculum_info: dict[str, object] | None = None,
) -> tuple[object, str | None]:
    default_plan_key = "plan"
    if _PLAN_HINT_KEY_OVERRIDE:
        return _get_question_plan_by_key(question, _PLAN_HINT_KEY_OVERRIDE), _PLAN_HINT_KEY_OVERRIDE

    if not isinstance(curriculum_info, dict) or not curriculum_info.get("enabled"):
        return _get_question_plan_by_key(question, default_plan_key), default_plan_key

    requested_plan_key = str(curriculum_info.get("plan_key") or "").strip() or None
    if not requested_plan_key:
        return None, None

    requested_plan_payload = _get_question_plan_by_key(question, requested_plan_key)
    if _has_plan_payload(requested_plan_payload):
        return requested_plan_payload, requested_plan_key

    if requested_plan_key != default_plan_key and _ALLOW_CURRICULUM_PLAN_FALLBACK:
        fallback_plan_payload = _get_question_plan_by_key(question, default_plan_key)
        if _has_plan_payload(fallback_plan_payload):
            return fallback_plan_payload, default_plan_key

    return requested_plan_payload, requested_plan_key


def _build_plan_hint(question: dict, plan_payload: object = _PLAN_PAYLOAD_UNSET) -> str:
    plan = question.get("plan") if plan_payload is _PLAN_PAYLOAD_UNSET else plan_payload
    plan_text = _normalize_plan_text(plan)
    if plan_text:
        return plan_text
    if not isinstance(plan, list) or not plan:
        return ""

    data_dir = str(question.get("data") or "").strip()
    lines = [
        "[Expert plan hint]",
        "The following is a likely action path from an expert trace. Use it as guidance, not as a rigid script.",
        "You still need to inspect the real files first and follow the progressive disclosure rule: first `earth_agent.skill(...)`, then `earth_agent.doc(...)`, and only then `earth_agent.call(...)`.",
    ]
    if data_dir:
        lines.append(
            f"Start by calling `earth_agent.filelist(\"{data_dir}\")` to inspect the real files, naming pattern, dates, and band layout before deciding any arguments."
        )

    unique_kits = []
    for tool_name in plan:
        kit = _find_tool_kit(str(tool_name))
        if kit and kit not in {"filelist"} and kit not in unique_kits:
            unique_kits.append(kit)
    if unique_kits:
        kit_refs = []
        for kit in unique_kits:
            skill_dir = _KIT_TO_SKILL_DIR.get(kit)
            if skill_dir:
                kit_refs.append(
                    f"`earth_agent.skill(\"{kit}\")` for the {kit} kit overview (mirrors `skills_agent/.claude/skills/{skill_dir}/SKILL.md`)"
                )
            else:
                kit_refs.append(f"`earth_agent.skill(\"{kit}\")` for the {kit} kit overview")
        lines.append("Likely kits to inspect early: " + "; ".join(kit_refs) + ".")

    lines.append("Suggested sequence:")
    for idx, raw_tool_name in enumerate(plan, start=1):
        tool_name = str(raw_tool_name).strip()
        if not tool_name:
            continue
        if tool_name == "get_filelist":
            if data_dir:
                lines.append(
                    f"{idx}. Use `earth_agent.filelist(\"{data_dir}\")` first; do not guess filenames, timestamps, or band roles."
                )
            else:
                lines.append(
                    f"{idx}. Use `earth_agent.filelist(...)` first to inspect real files before choosing any downstream tool."
                )
            continue

        kit = _find_tool_kit(tool_name)
        summary = _summarize_tool_description(tool_name, kit)
        advice = _tool_specific_plan_advice(tool_name)
        if kit and kit != "filelist":
            skill_dir = _KIT_TO_SKILL_DIR.get(kit)
            skill_ref = (
                f"`earth_agent.skill(\"{kit}\")` (from `skills_agent/.claude/skills/{skill_dir}/SKILL.md`)"
                if skill_dir
                else f"`earth_agent.skill(\"{kit}\")`"
            )
            parts = [f"{idx}. `{tool_name}` belongs to the `{kit}` kit."]
            if summary:
                parts.append(summary)
            parts.append(
                f"Read {skill_ref}, then inspect `earth_agent.doc(\"{kit}\", \"{tool_name}\")` for the exact arguments before calling it."
            )
            if advice:
                parts.append(advice)
            lines.append(" ".join(parts))
        else:
            parts = [
                f"{idx}. `{tool_name}` appears in the expert trace, but its kit could not be resolved automatically.",
                "Search the most relevant kit overview with `earth_agent.skill(...)`, confirm the exact entry with `earth_agent.doc(...)`, and only then use it.",
            ]
            if advice:
                parts.append(advice)
            lines.append(" ".join(parts))

    # lines.append(
    #     "Execution advice: keep the plan order, print intermediate file lists / returned raster paths / numeric lists, and always reuse the actual returned paths instead of fabricating output filenames."
    # )
    # lines.append(
    #     "If the real files or tool docs contradict the plan, revise the plan after inspection rather than forcing the original sequence."
    # )
    return "\n".join(lines)


def _extract_plan_tool_names(
    question: dict,
    *,
    plan_payload: object = _PLAN_PAYLOAD_UNSET,
) -> list[str]:
    explicit_plan_tools = _normalize_plan_tool_names(question.get("plan_tools"))
    if explicit_plan_tools:
        return explicit_plan_tools

    plan = question.get("plan") if plan_payload is _PLAN_PAYLOAD_UNSET else plan_payload
    if not isinstance(plan, list):
        return []
    return _normalize_plan_tool_names(plan)


def _resolve_current_epoch(batch_dir: Path | None) -> int | None:
    raw_epoch = os.getenv("SKILLS_AGENT_CURRENT_EPOCH", "").strip()
    if raw_epoch:
        try:
            epoch_value = int(raw_epoch)
        except ValueError:
            epoch_value = None
        else:
            if epoch_value > 0:
                return epoch_value

    if batch_dir is None:
        return None

    for part in batch_dir.parts:
        match = _PLAN_EPOCH_DIR_RE.search(str(part))
        if not match:
            continue
        try:
            epoch_value = int(match.group(1))
        except ValueError:
            continue
        if epoch_value > 0:
            return epoch_value
    return None



def _get_plan_hint_payload(
    question: dict,
    *,
    is_eval: bool,
    batch_dir: Path | None,
    curriculum_info: dict[str, object] | None = None,
) -> tuple[str, dict[str, object]]:
    selected_plan_payload, selected_plan_key = _resolve_curriculum_plan_payload(
        question,
        curriculum_info,
    )
    current_epoch = _resolve_current_epoch(batch_dir)
    has_plan = _has_plan_payload(selected_plan_payload)
    curriculum_enabled = bool(isinstance(curriculum_info, dict) and curriculum_info.get("enabled"))
    curriculum_stage = (
        str(curriculum_info.get("stage") or "").strip()
        if isinstance(curriculum_info, dict)
        else ""
    )
    curriculum_plan_key = (
        str(curriculum_info.get("plan_key") or "").strip() or None
        if isinstance(curriculum_info, dict)
        else None
    )

    metadata: dict[str, object] = {
        "enabled": False,
        "current_epoch": current_epoch,
        "reason": "unknown",
        "curriculum_enabled": curriculum_enabled,
        "curriculum_stage": curriculum_stage or None,
        "curriculum_plan_enabled": (
            bool(curriculum_info.get("plan_enabled"))
            if isinstance(curriculum_info, dict)
            else None
        ),
        "curriculum_plan_key": curriculum_plan_key,
        "selected_plan_key": selected_plan_key,
        "selected_plan_available": has_plan,
        "allow_curriculum_plan_fallback": _ALLOW_CURRICULUM_PLAN_FALLBACK,
        "fail_on_missing_curriculum_plan": _FAIL_ON_MISSING_CURRICULUM_PLAN,
    }

    if not _PLAN_HINT_ENABLED:
        metadata["reason"] = "disabled_by_env"
        return "", metadata
    if is_eval:
        metadata["reason"] = "eval_mode"
        return "", metadata

    if curriculum_enabled:
        if not curriculum_plan_key:
            metadata["reason"] = f"curriculum_stage_{curriculum_stage or 'disabled'}"
            return "", metadata
        if not has_plan:
            metadata["reason"] = f"missing_curriculum_plan_payload_{curriculum_plan_key}"
            return "", metadata
        hint_text = _build_plan_hint(question, selected_plan_payload)
        if not hint_text:
            metadata["reason"] = "empty_generated_hint"
            return "", metadata
        metadata["enabled"] = True
        if curriculum_stage == "guided_bootstrap":
            metadata["reason"] = "curriculum_guided_bootstrap_plan"
        elif curriculum_stage == "unguided_consolidation":
            if selected_plan_key == "plan-mid":
                metadata["reason"] = "curriculum_unguided_consolidation_plan_mid"
            else:
                metadata["reason"] = "curriculum_unguided_consolidation_plan_fallback"
        else:
            metadata["reason"] = f"curriculum_stage_{curriculum_stage}_plan"
        return hint_text, metadata

    if not has_plan:
        metadata["reason"] = "no_plan"
        return "", metadata

    hint_text = _build_plan_hint(question, selected_plan_payload)
    if not hint_text:
        metadata["reason"] = "empty_generated_hint"
        return "", metadata

    # Plan hint is always enabled when a plan exists.
    # Curriculum stage switching (guided_bootstrap / unguided_consolidation)
    # controls which plan key is used, based on consecutive correct rate.
    metadata["enabled"] = True
    metadata["reason"] = "always_enabled"
    return hint_text, metadata


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Skills-Agent-Lite: lite progressive tool-discovery EO evaluation runner")
    parser.add_argument("--batch_dir", type=str, default=None,
                        help="Batch output directory, e.g. batch_001")
    parser.add_argument("--question_ids", type=str, nargs="+", default=None,
                        help="Question IDs. Supports single IDs (1 2 3), ranges (1-20), or mixed forms (1-5 10 15-20)")
    parser.add_argument("--question_ids_file", type=str, default=None,
                        help="Read question IDs from a text file, one per line. Range format such as 1-20 is supported")
    parser.add_argument("--config", type=str, default="config.json",
                        help="Model config file path. Default: config.json")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset path, such as train.json or test.json. Defaults to question.json")
    parser.add_argument("--is_eval", action="store_true",
                        help="Evaluation mode. In this mode the backend does not enqueue trajectories for backpropagation")
    return parser.parse_args()


def expand_question_ids(ids: list[str]) -> list[str]:
    """Expand question IDs, supporting ranges such as '1-20' mixed with single IDs."""
    result = []
    for item in ids:
        if "-" in item and not item.startswith("-"):
            start, end = item.split("-", 1)
            result.extend(str(i) for i in range(int(start), int(end) + 1))
        else:
            result.append(item)
    return result


def load_question_ids_from_file(path: str) -> list[str]:
    file_path = Path(path)
    lines = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines()]
    raw_ids = [line for line in lines if line and not line.startswith("#")]
    return expand_question_ids(raw_ids)


def init_logging(batch_dir=None):
    """
    Initialize directory structure and logging.

    Output structure:
        <temp_dir>/
        - run.log              # Run-level progress, errors, and timing.
        - results_summary.json # Summary with final answers and statistics.
        - questions/
            - q<id>.json       # Per-question JSON array, written incrementally.
    """
    global temp_dir_path, run_logger

    if temp_dir_path is None:
        if batch_dir:
            temp_dir_path = Path(batch_dir).absolute()
        else:
            temp_dir_path = Path("./evaluate_langchain/{}_{}".format(
                model_name,
                datetime.now().strftime("%y-%m-%d_%H-%M")
            )).absolute()

    temp_dir_path.mkdir(parents=True, exist_ok=True)
    (temp_dir_path / "questions").mkdir(exist_ok=True)

    # run.log: plain text progress/error/statistics log, no size limit.
    run_logger = logging.getLogger("run_logger")
    run_logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(temp_dir_path / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    run_logger.addHandler(fh)
    # Also output to terminal.
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    run_logger.addHandler(sh)

    run_logger.info(f"Output directory: {temp_dir_path}")
    return temp_dir_path


def _build_client(model_config: dict) -> tuple[AsyncOpenAI, str]:
    """Build an AsyncOpenAI client from model config and return (client, model_name)."""
    import httpx
    try:
        from langsmith.wrappers import wrap_openai
    except ImportError:
        wrap_openai = None
    # Disable system proxy variables. ALL_PROXY may contain socks://, which httpx does not support here.
    client = AsyncOpenAI(
        api_key=model_config["api_key"],
        base_url=model_config["client_args"]["base_url"],
        http_client=httpx.AsyncClient(proxy=None),
    )
    # Wrap the client with LangSmith so LLM calls are traced automatically.
    if wrap_openai is not None:
        client = wrap_openai(client)
    return client, model_config["model_name"]


def _build_request_kwargs(
    api_kwargs_template: dict,
    model_config: dict,
    model_id: str,
    *,
    inherit_generate_args: bool = True,
) -> dict:
    """Merge model generate_args into a request while preserving rollout metadata."""
    kwargs = dict(api_kwargs_template)
    generate_args = dict(model_config.get("generate_args") or {}) if inherit_generate_args else {}
    extra_body = dict(generate_args.pop("extra_body", {}) or {})
    request_extra_body = dict(kwargs.get("extra_body") or {})

    chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
    chat_template_kwargs.update(dict(generate_args.pop("chat_template_kwargs", {}) or {}))

    # Backward compatibility: promote `enable_thinking` into the structure SGLang expects.
    if "enable_thinking" in generate_args and "enable_thinking" not in chat_template_kwargs:
        chat_template_kwargs["enable_thinking"] = generate_args.pop("enable_thinking")

    request_chat_template_kwargs = dict(request_extra_body.pop("chat_template_kwargs", {}) or {})
    chat_template_kwargs.update(request_chat_template_kwargs)
    if chat_template_kwargs:
        extra_body["chat_template_kwargs"] = chat_template_kwargs

    for key in _OPENAI_REQUEST_ARG_KEYS:
        if key in generate_args and key not in kwargs:
            kwargs[key] = generate_args.pop(key)

    for key, value in generate_args.items():
        extra_body.setdefault(key, value)

    extra_body.update(request_extra_body)
    if extra_body:
        kwargs["extra_body"] = extra_body
    else:
        kwargs.pop("extra_body", None)
    kwargs["model"] = model_id
    return kwargs


def _extract_assistant_text(msg, *, qid: object, turn_idx: int, trim_code_tail: bool = True) -> str:
    """Use only the visible assistant content; reasoning traces are never fed back as action text."""
    content = msg.content or ""
    extra = getattr(msg, "model_extra", None) or {}
    reasoning_content = extra.get("reasoning_content") or ""
    if reasoning_content:
        run_logger.debug(
            f"[Q{qid}] turn#{turn_idx} received reasoning_content ({len(reasoning_content)} chars); ignored"
        )
    if not trim_code_tail:
        return content
    trimmed_content = _trim_observation_suffix_after_code_block(content)
    if trimmed_content != content:
        run_logger.debug(
            f"[Q{qid}] turn#{turn_idx} trimmed trailing observation suffix after code block "
            f"({len(content) - len(trimmed_content)} chars removed)"
        )
    return trimmed_content


def _trim_observation_suffix_after_code_block(content: str) -> str:
    text = str(content or "")
    match = _CODE_BLOCK_RE.search(text)
    if match is None:
        return text
    trailing = text[match.end():].lstrip()
    if not trailing:
        return text
    # CodeAct executes exactly one code block per assistant turn. Anything
    # after the first closed Python block is non-action text, often a
    # self-fabricated Observation or answer, so never feed it back.
    return text[:match.end()]


def _extract_status_code(error: Exception) -> int | None:
    """Best-effort extraction of HTTP status code from an exception object."""
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        return status_code
    response = getattr(error, "response", None)
    if response is not None:
        return getattr(response, "status_code", None)
    return None


def _get_episode_final_reward(correct: bool) -> float:
    return SUCCESS_FINAL_REWARD if bool(correct) else FAILURE_FINAL_REWARD


def _get_forced_failure_reward(mode: str) -> float:
    normalized = str(mode or "").strip().lower()
    if normalized in {"repeated_code", "repeated_action"}:
        return REPEATED_BEHAVIOR_FAILURE_REWARD
    return INVALID_ACTION_FAILURE_REWARD


def _calculate_invalid_action_warning_reward_delta(warning_count: int) -> float:
    """Small shaping penalty for recoverable invalid-action warnings."""
    if warning_count <= 0:
        return 0.0
    raw_delta = float(warning_count) * INVALID_ACTION_WARNING_REWARD_DELTA
    if MAX_INVALID_ACTION_WARNING_REWARD_PENALTY <= 0:
        return raw_delta
    return max(raw_delta, -MAX_INVALID_ACTION_WARNING_REWARD_PENALTY)


def _is_non_retryable_llm_error(error: Exception) -> bool:
    """
    Decide whether an LLM API error is clearly non-retryable.
    Retry is disabled only for deterministic parameter/auth/permission/not-found errors.
    Other errors go through the retry path to cover transient instability.
    """
    status_code = _extract_status_code(error)
    if status_code in {400, 401, 403, 404, 409, 422}:
        return True

    error_name = type(error).__name__
    if error_name in {
        "BadRequestError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "ConflictError",
        "UnprocessableEntityError",
    }:
        return True

    message = str(error).lower()
    non_retry_keywords = [
        "invalid api key",
        "incorrect api key",
        "authentication",
        "unauthorized",
        "forbidden",
        "model does not exist",
        "invalid request",
        "context_length_exceeded",
        "insufficient_quota",
        "exceeded today's quota",
    ]
    return any(keyword in message for keyword in non_retry_keywords)


def _is_context_limit_error(error: Exception) -> bool:
    message = str(error).lower()
    context_keywords = [
        "context_length_exceeded",
        "maximum context length",
        "requested token count exceeds",
        "please reduce the number of tokens",
    ]
    return any(keyword in message for keyword in context_keywords)


async def _chat_completion_with_fallback(
    model_configs: list,
    api_kwargs_template: dict,
    *,
    context: str,
    inherit_generate_args: bool = True,
) -> object:
    """
    Two-stage model switching logic:
    Stage 1 quick scan: try each model once in order and return the first success.
    Stage 2 retry mode: if all models fail, retry each model up to LLM_API_MAX_RETRIES times,
    waiting LLM_API_RETRY_SLEEP_SECONDS between attempts.
    If all stage-2 attempts fail, raise RuntimeError.

    "Model unavailable" includes any API-layer exception or an empty choices response.
    """
    def _try_build(cfg):
        client, model_id = _build_client(cfg)
        kwargs = _build_request_kwargs(
            api_kwargs_template,
            cfg,
            model_id,
            inherit_generate_args=inherit_generate_args,
        )
        return client, model_id, kwargs

    # Stage 1: try each model once.
    for cfg in model_configs:
        client, model_id, api_kwargs = _try_build(cfg)
        try:
            resp = await client.chat.completions.create(**api_kwargs)
            if resp.choices:
                return resp
            run_logger.warning(f"{context} model {model_id} returned empty choices, trying next")
        except Exception as e:
            if _is_context_limit_error(e):
                raise RuntimeError(f"{context} context limit exceeded: {e}") from e
            run_logger.warning(
                f"{context} model {model_id} failed: {type(e).__name__}: {e}, trying next"
            )

    # Stage 2: retry each model up to LLM_API_MAX_RETRIES times.
    run_logger.warning(f"{context} all models failed, entering retry mode (up to {LLM_API_MAX_RETRIES} attempts per model)")
    for cfg in model_configs:
        client, model_id, api_kwargs = _try_build(cfg)
        for attempt in range(1, LLM_API_MAX_RETRIES + 1):
            try:
                resp = await client.chat.completions.create(**api_kwargs)
                if resp.choices:
                    run_logger.info(f"{context} model {model_id} retry attempt {attempt} succeeded")
                    return resp
                run_logger.warning(
                    f"{context} model {model_id} returned empty choices ({attempt}/{LLM_API_MAX_RETRIES})"
                )
            except Exception as e:
                if _is_context_limit_error(e):
                    raise RuntimeError(f"{context} context limit exceeded: {e}") from e
                if _is_non_retryable_llm_error(e):
                    run_logger.error(
                        f"{context} model {model_id} had a non-retryable error, skipping remaining retries: "
                        f"{type(e).__name__}: {e}"
                    )
                    break
                run_logger.warning(
                    f"{context} model {model_id} failed ({attempt}/{LLM_API_MAX_RETRIES}): "
                    f"{type(e).__name__}: {e}"
                )
            if attempt < LLM_API_MAX_RETRIES:
                await asyncio.sleep(LLM_API_RETRY_SLEEP_SECONDS)

    raise RuntimeError(f"{context} all models unavailable, exhausted all retry attempts")


def load_model_config(config_path="config.json") -> list:
    """Load config and return all model configs without probing them."""
    load_env()
    config = load_config_with_env(config_path)
    models = config["models"]
    if not models:
        raise RuntimeError("No models configured in config.json")
    run_logger.info(
        f"Loaded {len(models)} model configs: "
        + ", ".join(m["model_name"] for m in models)
    )
    return models


def load_questions(test_json_path: str = None, is_eval: bool = False):
    """Load evaluation questions and preserve gt_answer for correctness checks."""
    if test_json_path is None:
        raise ValueError("Please pass --dataset to specify the dataset path")

    # Seed RNG from epoch so all workers in the same epoch pick the same variant per question
    _epoch_seed = os.getenv("SKILLS_AGENT_CURRENT_EPOCH", "")
    if _epoch_seed.isdigit():
        random.seed(int(_epoch_seed))

    with open(test_json_path, "r", encoding="utf-8-sig") as f:
        test_json = json.load(f)

    out = []
    for _, (question_idx, question_info) in enumerate(test_json.items()):
        eval_type_0 = (question_info["evaluation"][0].get("type") or "").strip().lower()
        AP_INDEX = 0 if eval_type_0 == "autonomous planning" else 1
        if is_eval:
            eval_variant = (
                os.getenv("SKILLS_AGENT_EVAL_QUESTION_VARIANT", "ap")
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )
            if eval_variant in {"if", "instruction", "instruction_following"}:
                selected_index = 1 - AP_INDEX
            elif eval_variant in {"ap", "autonomous", "autonomous_planning"}:
                selected_index = AP_INDEX
            else:
                raise ValueError(
                    "SKILLS_AGENT_EVAL_QUESTION_VARIANT must be ap/autonomous_planning "
                    f"or if/instruction_following, got {eval_variant!r}"
                )
        else:
            selected_index = AP_INDEX
        fallback_index = 1 - selected_index

        data = question_info["evaluation"][selected_index].get("data", None)
        data = question_info["evaluation"][fallback_index].get("data", None) if data is None else data
        if data is None:
            continue
        gt = question_info["evaluation"][selected_index].get("gt_answer") or \
             question_info["evaluation"][fallback_index].get("gt_answer")
        if is_eval:
            # Eval defaults to Autonomous Planning, but can be switched to
            # Instruction Following with SKILLS_AGENT_EVAL_QUESTION_VARIANT=if.
            auto_question = question_info["evaluation"][selected_index]["question"]
            instruct_question = question_info["evaluation"][fallback_index]["question"]
        else:
            # Train: weighted random selection
            eval_entries = question_info["evaluation"]
            if len(eval_entries) >= 6:
                weights = [0.4, 0.4] + [0.05] * (len(eval_entries) - 2)
            else:
                weights = [1.0 / len(eval_entries)] * len(eval_entries)
            selected_eval = random.choices(eval_entries, weights=weights, k=1)[0]
            auto_question = selected_eval["question"]
            other_entries = [e for e in eval_entries if e is not selected_eval]
            instruct_question = random.choice(other_entries)["question"] if other_entries else auto_question
        out.append({
            "question_id": question_idx,
            "auto": auto_question,
            "instruct": instruct_question,
            "data": data,
            "choices": question_info.get("choices", None),
            "plan_tools": question_info.get("plan_tools"),
            "toolkit": question_info.get("toolkit"),
            "plan": question_info.get("plan")
                    or question_info["evaluation"][selected_index].get("plan")
                    or question_info["evaluation"][fallback_index].get("plan"),
        "plan-mid": question_info.get("plan-mid")
                        or question_info["evaluation"][selected_index].get("plan-mid")
                        or question_info["evaluation"][fallback_index].get("plan-mid"),
            "gt_hint": question_info.get("gt_hint")
                       or question_info["evaluation"][selected_index].get("gt_hint")
                       or question_info["evaluation"][fallback_index].get("gt_hint"),
            "gt_code": question_info.get("gt_code"),
            "gt_dataflow_steps": question_info.get("gt_dataflow_steps"),
            "gt_answer": gt,  # {"whitelist": "C", "blacklist": null}
        })
    return out


def _normalize_choice_text(choice: object) -> str:
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        for key in ("text", "content", "label", "value"):
            value = choice.get(key)
            if isinstance(value, str):
                return value
    return str(choice)


def _remap_answer_letter(answer_letter: object, old_to_new: dict[int, int]) -> object:
    if not isinstance(answer_letter, str):
        return answer_letter
    text = answer_letter.strip().upper()
    if len(text) != 1 or not ("A" <= text <= "Z"):
        return answer_letter
    old_index = ord(text) - ord("A")
    new_index = old_to_new.get(old_index)
    if new_index is None:
        return answer_letter
    return chr(ord("A") + new_index)


def _build_choice_shuffle_seed(question: dict, *, epoch_id: int | None = None) -> int:
    """Build a deterministic seed so repeated runs of the same question share one option order."""
    payload = {
        "question_id": str(question.get("question_id", "")),
        "epoch_id": int(epoch_id) if epoch_id is not None else None,
        "choices": [_normalize_choice_text(choice) for choice in (question.get("choices") or [])],
        "gt_answer": question.get("gt_answer"),
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _normalize_transport_json_value(value: object):
    """Normalize values before they are attached to outbound request metadata."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, tuple):
        return [_normalize_transport_json_value(item) for item in value]
    if isinstance(value, list):
        return [_normalize_transport_json_value(item) for item in value]
    if isinstance(value, set):
        return [_normalize_transport_json_value(item) for item in sorted(value, key=lambda item: str(item))]
    if isinstance(value, dict):
        return {str(key): _normalize_transport_json_value(item) for key, item in value.items()}
    return repr(value)


def _get_invalid_action_counter_update(
    mode: str,
    *,
    consecutive_invalid_action_warnings: int,
    repeated_behavior_warning_count: int,
    progressive_disclosure_warning_count: int,
) -> dict[str, object]:
    normalized_mode = str(mode or "").strip()

    if normalized_mode in {"repeated_code", "repeated_action", "repeated_runtime_call"}:
        current_warning_count = repeated_behavior_warning_count + 1
        return {
            "bucket": "repeated_behavior",
            "current_warning_count": current_warning_count,
            "max_warning_count": MAX_REPEATED_BEHAVIOR_WARNINGS,
            "threshold_reason": (
                f"Repeated-behavior warnings reached {current_warning_count}."
            ),
            "threshold_label": "repeated behavior threshold",
            "consecutive_invalid_action_warnings": consecutive_invalid_action_warnings,
            "repeated_behavior_warning_count": current_warning_count,
            "progressive_disclosure_warning_count": progressive_disclosure_warning_count,
        }

    if normalized_mode == "progressive_disclosure":
        current_warning_count = progressive_disclosure_warning_count + 1
        return {
            "bucket": "progressive_disclosure",
            "current_warning_count": current_warning_count,
            "max_warning_count": MAX_PROGRESSIVE_DISCLOSURE_WARNINGS,
            "threshold_reason": (
                f"Progressive-disclosure warnings reached {current_warning_count}."
            ),
            "threshold_label": "progressive disclosure threshold",
            "consecutive_invalid_action_warnings": consecutive_invalid_action_warnings,
            "repeated_behavior_warning_count": repeated_behavior_warning_count,
            "progressive_disclosure_warning_count": current_warning_count,
        }

    current_warning_count = consecutive_invalid_action_warnings + 1
    return {
        "bucket": "invalid_action",
        "current_warning_count": current_warning_count,
        "max_warning_count": MAX_CONSECUTIVE_INVALID_ACTION_WARNINGS,
        "threshold_reason": (
            f"Consecutive invalid-action warnings reached {current_warning_count}."
        ),
        "threshold_label": "invalid action threshold",
        "consecutive_invalid_action_warnings": current_warning_count,
        "repeated_behavior_warning_count": repeated_behavior_warning_count,
        "progressive_disclosure_warning_count": progressive_disclosure_warning_count,
    }


def _shuffle_question_choices(question: dict, *, epoch_id: int | None = None) -> dict:
    """Create a deterministically shuffled copy of the question and remap gt letters."""
    choices = question.get("choices")
    gt_answer = question.get("gt_answer")
    if not isinstance(choices, list) or len(choices) < 2:
        return dict(question)
    if not isinstance(gt_answer, dict):
        return dict(question)

    indexed_choices = list(enumerate(choices))
    shuffle_seed = _build_choice_shuffle_seed(question, epoch_id=epoch_id)
    random.Random(shuffle_seed).shuffle(indexed_choices)
    if all(old_idx == new_idx for new_idx, (old_idx, _) in enumerate(indexed_choices)):
        # Keep behavior simple; a no-op shuffle is still valid.
        pass

    shuffled_choices = [choice for _, choice in indexed_choices]
    old_to_new_index = {
        old_idx: new_idx for new_idx, (old_idx, _) in enumerate(indexed_choices)
    }
    remapped_gt_answer = dict(gt_answer)
    remapped_gt_answer["whitelist"] = _remap_answer_letter(gt_answer.get("whitelist"), old_to_new_index)
    remapped_gt_answer["blacklist"] = _remap_answer_letter(gt_answer.get("blacklist"), old_to_new_index)

    shuffled_question = dict(question)
    shuffled_question["choices"] = shuffled_choices
    shuffled_question["gt_answer"] = remapped_gt_answer
    shuffled_question["choice_shuffle"] = {
        "applied": True,
        "policy": "deterministic_by_question_and_epoch",
        "epoch_id": epoch_id,
        "seed": str(shuffle_seed),
        "old_to_new_index": {str(old_idx): new_idx for old_idx, new_idx in old_to_new_index.items()},
        "new_choice_order": [
            {
                "new_letter": chr(ord("A") + new_idx),
                "old_letter": chr(ord("A") + old_idx),
                "choice_text": _normalize_choice_text(choice),
            }
            for new_idx, (old_idx, choice) in enumerate(indexed_choices)
        ],
        "original_gt_answer": gt_answer,
        "shuffled_gt_answer": remapped_gt_answer,
    }
    return shuffled_question


def _sanitize_question_id(question_id: object) -> str:
    text = str(question_id).strip()
    if not text:
        return "unknown"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def _prepare_question_output_dir(
    question_id: object,
    *,
    session_id: object | None = None,
    batch_dir: Path | None = None,
) -> Path:
    dir_parts = [f"q{_sanitize_question_id(question_id)}"]
    if batch_dir is not None:
        batch_label = _sanitize_question_id(batch_dir.name)
        if batch_label and batch_label != "unknown":
            dir_parts.append(batch_label)
    if session_id is not None:
        session_label = _sanitize_question_id(session_id)
        if session_label and session_label != "unknown":
            dir_parts.append(session_label)

    out_dir = TOOL_OUTPUT_ROOT / "__".join(dir_parts)
    if RESET_TOOL_OUTPUT_BEFORE_QUESTION and out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _attach_question_instance_ids(questions: list[dict]) -> list[dict]:
    """Attach stable per-run instance ids so repeated question ids do not overwrite logs."""
    seen_counts: dict[str, int] = {}
    annotated: list[dict] = []
    for question in questions:
        question_copy = dict(question)
        qid = str(question_copy.get("question_id", "unknown"))
        seen_counts[qid] = seen_counts.get(qid, 0) + 1
        instance_ordinal = seen_counts[qid]
        question_copy["_question_instance_ordinal"] = instance_ordinal
        question_copy["_question_instance_id"] = f"{qid}run{instance_ordinal:02d}"
        annotated.append(question_copy)
    return annotated


def check_correct(answer: str, gt_answer: dict) -> bool:
    """Check whether the answer is correct.
    The answer must be a single letter such as "B", or start with "B." / "B ".
    This avoids incorrectly accepting long text just because it contains a letter.
    """
    if not gt_answer or not answer:
        return False
    # Match only the first answer letter, supporting both "C" and "C.xxx" forms.
    m = re.match(r"^([A-Za-z])", answer.strip())
    if not m:
        return False
    answer_letter = m.group(1).upper()
    whitelist = gt_answer.get("whitelist")
    blacklist = gt_answer.get("blacklist")
    if whitelist and whitelist.strip().upper() != answer_letter:
        return False
    if blacklist and blacklist.strip().upper() == answer_letter:
        return False
    return True


def _normalize_question_id_for_rule(question_id: object) -> str:
    text = str(question_id or "").strip().lower()
    for prefix in ("question_", "question-", "question", "q_", "q-"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if text.isdigit():
        return text.lstrip("0") or "0"
    return text


def _required_tool_rule_for_question(question: dict, *, is_eval: bool) -> dict[str, object] | None:
    if not REQUIRED_TOOL_RULES_ENABLED:
        return None
    if is_eval and not REQUIRED_TOOL_RULES_APPLY_IN_EVAL:
        return None
    qid = _normalize_question_id_for_rule(question.get("question_id"))
    rule = REQUIRED_TOOL_RULES_BY_QUESTION_ID.get(qid)
    if not rule:
        return None
    return {
        "question_id": qid,
        "kit": str(rule.get("kit") or "").strip(),
        "tool_name": str(rule.get("tool_name") or "").strip(),
        "reason": str(rule.get("reason") or "").strip(),
    }


def _evaluate_required_tool_rule(
    question: dict,
    runtime_call_audit: list[dict[str, object]],
    *,
    is_eval: bool,
) -> dict[str, object]:
    rule = _required_tool_rule_for_question(question, is_eval=is_eval)
    if rule is None:
        return {
            "applied": False,
            "satisfied": None,
            "violation": False,
        }

    required_kit = str(rule.get("kit") or "").strip()
    required_tool_name = str(rule.get("tool_name") or "").strip()
    matched_ok_calls = [
        record
        for record in runtime_call_audit
        if isinstance(record, dict)
        and str(record.get("status") or "").strip().lower() == "ok"
        and str(record.get("tool_name") or "").strip() == required_tool_name
        and (
            not required_kit
            or str(record.get("kit") or "").strip() == required_kit
        )
    ]
    satisfied = bool(matched_ok_calls)
    return {
        "applied": True,
        "satisfied": satisfied,
        "violation": not satisfied,
        "question_id": rule.get("question_id"),
        "required_kit": required_kit,
        "required_tool_name": required_tool_name,
        "matched_ok_call_count": len(matched_ok_calls),
        "reason": rule.get("reason"),
    }


def _build_required_tool_rule_feedback(rule_result: dict[str, object]) -> str:
    if not rule_result.get("violation"):
        return ""
    required_kit = str(rule_result.get("required_kit") or "").strip()
    required_tool_name = str(rule_result.get("required_tool_name") or "").strip()
    question_id = str(rule_result.get("question_id") or "unknown").strip()
    if required_kit:
        required_call = f"earth_agent.call({required_kit!r}, {required_tool_name!r}, ...)"
    else:
        required_call = f"earth_agent.call(..., {required_tool_name!r}, ...)"
    return (
        "\n[REQUIRED_TOOL_RULE]\n"
        f"Question {question_id} requires a successful {required_call} call. "
        f"No successful call to `{required_tool_name}` was recorded, so the final answer is scored incorrect."
    )


def _get_gt_answer_letter(gt_answer: dict | None) -> str:
    if not gt_answer:
        return "Unknown"
    whitelist = gt_answer.get("whitelist")
    if isinstance(whitelist, str) and whitelist.strip():
        return whitelist.strip().upper()
    return "Unknown"


def extract_answer_metadata_from_messages(messages: list) -> dict:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content", "")
        if not content or not content.strip():
            continue
        content_outside_code = _CODE_BLOCK_RE.sub("", content)
        tagged_match = _ANSWER_TAG_RE.search(content_outside_code)
        if tagged_match:
            raw = tagged_match.group(1).strip()
            m = _ANSWER_LETTER_PREFIX_RE.match(raw)
            normalized = m.group(1).upper() if m else raw
            return {
                "answer": normalized,
                "raw_answer": raw,
                "format_ok": True,
                "source": "tagged_answer",
            }
        stripped = content.strip()
        if stripped.startswith("```python") and stripped.endswith("```"):
            continue
        return {
            "answer": stripped,
            "raw_answer": stripped,
            "format_ok": False,
            "source": "fallback_assistant_text",
        }
    return {
        "answer": "No answer found",
        "raw_answer": "",
        "format_ok": False,
        "source": "no_answer_found",
    }


def extract_answer_from_messages(messages: list) -> str:
    return extract_answer_metadata_from_messages(messages)["answer"]


def _build_format_retry_message() -> str:
    return (
        "[FORMAT_ERROR_RETRY]\n"
        "You did not provide the final answer in the required `<Answer>X</Answer>` format.\n"
        "Execution/state status: this is a final-answer formatting retry. No Python code will be executed for this retry, "
        "and the Python namespace / persisted variables are unchanged from the last code execution.\n"
        "Do not write code. Do not add explanations.\n"
        "Reply with exactly one line in the form `<Answer>A</Answer>`."
    )


def _build_terminal_feedback(answer_meta: dict, gt_answer: dict | None, *, correct: bool) -> str:
    gt_letter = _get_gt_answer_letter(gt_answer)
    if answer_meta.get("format_ok"):
        final_answer = answer_meta.get("answer", "")
        if correct:
            return (
                "[TERMINAL_FEEDBACK]\n"
                f"Ground truth answer: {gt_letter}.\n"
                f"Your final answer: {final_answer}.\n"
                "You answered correctly."
            )
        return (
            "[TERMINAL_FEEDBACK]\n"
            f"Ground truth answer: {gt_letter}.\n"
            f"Your final answer: {final_answer}.\n"
            "You answered incorrectly."
        )

    raw_answer = answer_meta.get("raw_answer") or "No valid answer extracted."
    return (
        "[FORMAT_ERROR_FINAL]\n"
        "You did not provide the final answer in the required `<Answer>X</Answer>` format.\n"
        "Execution/state status: no new Python code was executed at this final formatting stage; "
        "the namespace remained unchanged from the previous code execution.\n"
        f"Your last answer was: {raw_answer}\n"
        f"Ground truth answer: {gt_letter}.\n"
        "This is a format failure and should be penalized."
    )


def _extract_code_block(content: str) -> str | None:
    """Extract a Python code block from an LLM response, returning code or None."""
    match = _CODE_BLOCK_RE.search(content)
    if match:
        return match.group(1).strip()
    return None


def _build_canonical_first_filelist_code(data_dir: str, *, sample_count: int) -> str:
    """Build the standardized first-turn file reconnaissance code."""
    data_dir_literal = json.dumps(str(data_dir), ensure_ascii=False)
    return (
        "import os\n"
        "\n"
        f"files = earth_agent.filelist({data_dir_literal})\n"
        "n = len(files)\n"
        f"sample_count = {int(sample_count)}\n"
        "if n <= sample_count:\n"
        "    selected = files\n"
        "else:\n"
        "    pair_count = sample_count // 2\n"
        "    selected_idx = []\n"
        "    for i in range(pair_count):\n"
        "        anchor = int(i * (n - 1) / max(pair_count - 1, 1))\n"
        "        if anchor >= n - 1:\n"
        "            anchor = n - 2\n"
        "        for idx in (anchor, anchor + 1):\n"
        "            if idx not in selected_idx:\n"
        "                selected_idx.append(idx)\n"
        "    selected = [files[i] for i in selected_idx[:sample_count]]\n"
        "\n"
        "print(f\"Total files found: {n}\")\n"
        "print(\"Filename sample:\", [os.path.basename(f) for f in selected])"
    )


def _build_canonical_first_filelist_content(data_dir: str, *, sample_count: int) -> str:
    """Build the standardized assistant content for the first filelist turn."""
    code = _build_canonical_first_filelist_code(data_dir, sample_count=sample_count)
    return (
        "Thought:\n"
        "[Plan]: First inspect the data directory to learn the file count, naming pattern, "
        "dates, regions, and band layout before doing any parsing or tool discovery.\n"
        "[Next]: Call `earth_agent.filelist` and print a compact filename sample.\n"
        "```python\n"
        f"{code}\n"
        "```"
    )


def _replace_first_python_code_block(content: str, replacement_code: str) -> str:
    """Replace only the first Python code block, preserving surrounding text."""
    text = str(content or "")
    match = _CODE_BLOCK_RE.search(text)
    if match is None:
        return text
    replacement_block = f"```python\n{str(replacement_code).strip()}\n```"
    return f"{text[:match.start()]}{replacement_block}{text[match.end():]}"


def _normalize_code_fingerprint(code: str) -> str:
    """Build a formatting-insensitive fingerprint for a Python code block."""
    text = str(code or "").strip()
    if not text:
        return ""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        normalized_lines = [" ".join(line.strip().split()) for line in text.splitlines() if line.strip()]
        return "\n".join(normalized_lines)
    return ast.dump(tree, annotate_fields=True, include_attributes=False)


def _normalize_ast_expr(node: ast.AST | None) -> str:
    if node is None:
        return "<missing>"
    try:
        text = ast.unparse(node)
    except Exception:
        text = ast.dump(node, annotate_fields=False, include_attributes=False)
    return " ".join(str(text).strip().split())


def _build_call_signature(node: ast.Call) -> tuple[str, str]:
    func = node.func
    if not isinstance(func, ast.Attribute):
        return "", ""
    if not isinstance(func.value, ast.Name) or func.value.id != "earth_agent":
        return "", ""

    method = str(func.attr)
    label = _normalize_ast_expr(node)

    if method == "call":
        kit_node = None
        tool_node = None
        if len(node.args) >= 1:
            kit_node = node.args[0]
        if len(node.args) >= 2:
            tool_node = node.args[1]
        remaining_args = list(node.args[2:])
        remaining_kwargs = []
        for kw in node.keywords:
            if kw.arg == "kit":
                kit_node = kw.value
                continue
            if kw.arg == "tool_name":
                tool_node = kw.value
                continue
            remaining_kwargs.append((kw.arg or "**", _normalize_ast_expr(kw.value)))

        args_part = tuple(_normalize_ast_expr(arg) for arg in remaining_args)
        kwargs_part = tuple(sorted(remaining_kwargs))
        signature = (
            f"earth_agent.call|kit={_normalize_ast_expr(kit_node)}|"
            f"tool={_normalize_ast_expr(tool_node)}|args={args_part}|kwargs={kwargs_part}"
        )
        return signature, label

    if method in {"doc", "skill", "filelist", "tools"}:
        args_part = tuple(_normalize_ast_expr(arg) for arg in node.args)
        kwargs_part = tuple(sorted((kw.arg or "**", _normalize_ast_expr(kw.value)) for kw in node.keywords))
        signature = f"earth_agent.{method}|args={args_part}|kwargs={kwargs_part}"
        return signature, label

    return "", ""


def _extract_earth_action_events(code: str) -> list[dict[str, object]]:
    text = str(code or "").strip()
    if not text:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    events: list[dict[str, object]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        signature, label = _build_call_signature(node)
        if not signature:
            continue
        events.append(
            {
                "signature": signature,
                "label": label,
                "lineno": int(getattr(node, "lineno", 0) or 0),
                "col_offset": int(getattr(node, "col_offset", 0) or 0),
            }
        )

    events.sort(key=lambda item: (int(item.get("lineno", 0)), int(item.get("col_offset", 0))))
    return events


_READ_ONLY_EARTH_ACTION_SIGNATURE_PREFIXES = (
    "earth_agent.filelist|",
    "earth_agent.skill|",
    "earth_agent.doc|",
    "earth_agent.tools|",
)


def _is_read_only_earth_action_signature(signature: object) -> bool:
    text = str(signature or "")
    return text.startswith(_READ_ONLY_EARTH_ACTION_SIGNATURE_PREFIXES)


def _is_runtime_tool_call_signature(signature: object) -> bool:
    return str(signature or "").startswith("earth_agent.call|")


def _looks_like_file_path(text: str) -> bool:
    value = str(text or "").strip().strip("\"'")
    lowered = value.lower()
    return bool(value) and lowered.endswith(_FILE_PATH_EXTENSIONS)


def _is_absolute_path_text(text: str) -> bool:
    value = str(text or "").strip().strip("\"'")
    return value.startswith("/") or bool(re.match(r"^[A-Za-z]:[\\/]", value))


def _extract_string_literals_from_node(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    values: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            text = child.value.strip()
            if text:
                values.append(text)
    return values


def _is_earth_agent_filelist_call_node(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "earth_agent"
        and func.attr == "filelist"
    )


def _earth_agent_filelist_dir_arg_node(node: ast.Call) -> ast.AST | None:
    if node.args:
        return node.args[0]
    for keyword in node.keywords:
        if keyword.arg == "dir_path":
            return keyword.value
    return None


def _is_relative_earth_agent_filelist_call_node(node: ast.AST | None) -> bool:
    if not _is_earth_agent_filelist_call_node(node):
        return False
    assert isinstance(node, ast.Call)
    dir_node = _earth_agent_filelist_dir_arg_node(node)
    try:
        dir_value = ast.literal_eval(dir_node) if dir_node is not None else None
    except Exception:
        dir_value = None
    # Unknown variables are treated as potentially relative, but literal
    # absolute filelist roots are left to the redaction layer instead.
    if isinstance(dir_value, str) and _is_absolute_path_text(dir_value):
        return False
    return True


def _is_print_call_node(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name) and func.id == "print":
        return True
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "print"
        and isinstance(func.value, ast.Name)
        and func.value.id == "builtins"
    )


def _collect_assignment_target_names(target: ast.AST | None) -> list[str]:
    if target is None:
        return []
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for item in target.elts:
            names.extend(_collect_assignment_target_names(item))
        return names
    return []


_SAFE_FILELIST_SCALAR_CALLS = {
    "len",
    "bool",
    "any",
    "all",
    "sum",
    "min",
    "max",
}

_FILELIST_SEQUENCE_CALLS = {
    "list",
    "tuple",
    "set",
    "sorted",
    "filter",
    "map",
    "reversed",
}


def _literal_int_from_ast(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    try:
        value = ast.literal_eval(node)
    except Exception:
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_concise_filelist_slice(slice_node: ast.AST | None) -> bool:
    """Allow only small, bounded slices such as files[:5] or files[-5:]."""
    if slice_node is None:
        return False
    # A single index, e.g. files[0], prints one item rather than a whole list.
    if not isinstance(slice_node, ast.Slice):
        return True

    lower = _literal_int_from_ast(slice_node.lower)
    upper = _literal_int_from_ast(slice_node.upper)
    step = _literal_int_from_ast(slice_node.step)
    if slice_node.step is not None and step not in (None, 1):
        return False

    if slice_node.lower is None and upper is not None:
        return 0 <= upper <= 10
    if lower is not None and slice_node.upper is None:
        return -10 <= lower < 0
    if lower is not None and upper is not None:
        return 0 <= upper - lower <= 10
    return False


def _is_safe_filelist_scalar_call(expr: ast.AST) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    func = expr.func
    return isinstance(func, ast.Name) and func.id in _SAFE_FILELIST_SCALAR_CALLS


def _expr_is_filelist_sequence(expr: ast.AST, filelist_names: set[str]) -> bool:
    """Return True when an expression is likely a full filelist-derived sequence.

    This intentionally follows simple dataflow transformations so filtered
    aliases such as `tiff_files = [f for f in file_paths if f.endswith(".tif")]`
    are still treated as full file-list dumps unless the printed expression is
    explicitly sliced to a small sample.
    """
    if isinstance(expr, ast.Name):
        return expr.id in filelist_names
    if _is_relative_earth_agent_filelist_call_node(expr):
        return True
    if isinstance(expr, ast.Starred):
        return _expr_is_filelist_sequence(expr.value, filelist_names)
    if _is_safe_filelist_scalar_call(expr):
        return False

    if isinstance(expr, ast.Subscript):
        if _expr_is_filelist_sequence(expr.value, filelist_names):
            return not _is_concise_filelist_slice(expr.slice)
        return _expr_is_filelist_sequence(expr.value, filelist_names)

    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        return any(_expr_is_filelist_sequence(gen.iter, filelist_names) for gen in expr.generators)

    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return any(_expr_is_filelist_sequence(item, filelist_names) for item in expr.elts)

    if isinstance(expr, ast.Dict):
        return any(
            (key is not None and _expr_is_filelist_sequence(key, filelist_names))
            or _expr_is_filelist_sequence(value, filelist_names)
            for key, value in zip(expr.keys, expr.values, strict=False)
        )

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _expr_is_filelist_sequence(expr.left, filelist_names) or _expr_is_filelist_sequence(
            expr.right,
            filelist_names,
        )

    if isinstance(expr, ast.BoolOp):
        return any(_expr_is_filelist_sequence(value, filelist_names) for value in expr.values)

    if isinstance(expr, ast.IfExp):
        return (
            _expr_is_filelist_sequence(expr.body, filelist_names)
            or _expr_is_filelist_sequence(expr.orelse, filelist_names)
        )

    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id in _FILELIST_SEQUENCE_CALLS:
            return any(_expr_is_filelist_sequence(arg, filelist_names) for arg in expr.args)
        if isinstance(func, ast.Attribute) and func.attr in {"copy"}:
            return _expr_is_filelist_sequence(func.value, filelist_names)
        return False

    return False


def _collect_filelist_variable_names(
    tree: ast.AST,
    *,
    initial_names: set[str] | None = None,
) -> set[str]:
    names: set[str] = set(initial_names or set())
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            target_nodes: list[ast.AST] = []
            value_node: ast.AST | None = None
            if isinstance(node, ast.Assign):
                target_nodes = list(node.targets)
                value_node = node.value
            elif isinstance(node, ast.AnnAssign):
                target_nodes = [node.target]
                value_node = node.value
            elif isinstance(node, ast.NamedExpr):
                target_nodes = [node.target]
                value_node = node.value

            if value_node is None:
                continue
            if not _expr_is_filelist_sequence(value_node, names):
                continue
            for target in target_nodes:
                for name in _collect_assignment_target_names(target):
                    if name not in names:
                        names.add(name)
                        changed = True
    return names


def _expr_prints_unsliced_filelist(expr: ast.AST, filelist_names: set[str]) -> bool:
    if isinstance(expr, ast.Starred):
        return _expr_prints_unsliced_filelist(expr.value, filelist_names)
    if _is_safe_filelist_scalar_call(expr):
        return False
    if isinstance(expr, ast.Subscript) and _expr_is_filelist_sequence(expr.value, filelist_names):
        return not _is_concise_filelist_slice(expr.slice)
    if _expr_is_filelist_sequence(expr, filelist_names):
        return True
    return any(_expr_prints_unsliced_filelist(child, filelist_names) for child in ast.iter_child_nodes(expr))


def _find_unsliced_filelist_prints(
    code: str,
    *,
    known_filelist_names: set[str] | None = None,
) -> list[str]:
    text = str(code or "").strip()
    if not text:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    filelist_names = _collect_filelist_variable_names(
        tree,
        initial_names=known_filelist_names,
    )
    violations: list[str] = []
    for node in ast.walk(tree):
        if not _is_print_call_node(node):
            continue
        assert isinstance(node, ast.Call)
        if any(_expr_prints_unsliced_filelist(arg, filelist_names) for arg in node.args):
            violations.append(_normalize_ast_expr(node))
            if len(violations) >= 5:
                break
    return violations


def _find_hardcoded_earth_call_paths(code: str) -> list[str]:
    return []


def _count_filelist_like_output_items(output_text: str) -> int:
    count = 0
    for raw_line in str(output_text or "").splitlines():
        line = raw_line.strip().strip("[](),")
        if not line:
            continue
        parts = re.split(r"[,\s]+", line)
        if any(_looks_like_file_path(part.strip().strip("'\"")) for part in parts):
            count += 1
    return count


def _find_absolute_path_literals_in_node(node: ast.AST | None) -> list[str]:
    literals: list[str] = []
    for literal in _extract_string_literals_from_node(node):
        if (
            _is_absolute_path_text(literal)
            or _ABSOLUTE_PATH_RE.search(literal) is not None
        ) and literal not in literals:
            literals.append(literal)
    return literals


def _target_name_looks_path_like(name: str) -> bool:
    lowered = str(name or "").strip().lower()
    if not lowered:
        return False
    exact_names = {
        "path",
        "paths",
        "filepath",
        "filepaths",
        "file_path",
        "file_paths",
        "filename",
        "filenames",
        "file_name",
        "file_names",
        "out_path",
        "output_path",
        "output_paths",
        "result_path",
        "result_paths",
        "raster_path",
        "raster_paths",
        "image_path",
        "image_paths",
    }
    if lowered in exact_names:
        return True
    path_markers = (
        "_path",
        "_paths",
        "path_",
        "paths_",
        "filepath",
        "filename",
    )
    return any(marker in lowered for marker in path_markers)


def _expr_contains_earth_agent_call(expr: ast.AST | None) -> bool:
    if expr is None:
        return False
    return any(
        isinstance(node, ast.Call) and _is_earth_agent_call_node(node)
        for node in ast.walk(expr)
    )


def _expr_is_path_like_value(expr: ast.AST | None, path_like_names: set[str]) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Name):
        return expr.id in path_like_names
    if _find_absolute_path_literals_in_node(expr):
        return True
    if isinstance(expr, ast.Starred):
        return _expr_is_path_like_value(expr.value, path_like_names)
    if isinstance(expr, ast.Subscript):
        return _expr_is_path_like_value(expr.value, path_like_names)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return any(_expr_is_path_like_value(item, path_like_names) for item in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(
            (key is not None and _expr_is_path_like_value(key, path_like_names))
            or _expr_is_path_like_value(value, path_like_names)
            for key, value in zip(expr.keys, expr.values, strict=False)
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return (
            _expr_is_path_like_value(expr.left, path_like_names)
            or _expr_is_path_like_value(expr.right, path_like_names)
        )
    if isinstance(expr, ast.BoolOp):
        return any(_expr_is_path_like_value(value, path_like_names) for value in expr.values)
    if isinstance(expr, ast.IfExp):
        return (
            _expr_is_path_like_value(expr.body, path_like_names)
            or _expr_is_path_like_value(expr.orelse, path_like_names)
        )
    if isinstance(expr, ast.JoinedStr):
        return any(
            isinstance(value, ast.FormattedValue)
            and _expr_is_path_like_value(value.value, path_like_names)
            for value in expr.values
        )
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id in {"str", "repr", "list", "tuple", "set"}:
            return any(_expr_is_path_like_value(arg, path_like_names) for arg in expr.args)
        if isinstance(func, ast.Name) and func.id in {"Path"}:
            return any(_expr_is_path_like_value(arg, path_like_names) for arg in expr.args)
        if isinstance(func, ast.Attribute) and func.attr in {"resolve", "absolute", "as_posix"}:
            return _expr_is_path_like_value(func.value, path_like_names)
        return False
    return False


def _collect_path_like_variable_names(
    tree: ast.AST,
    *,
    initial_names: set[str] | None = None,
) -> set[str]:
    names: set[str] = set(initial_names or set())
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            target_nodes: list[ast.AST] = []
            value_node: ast.AST | None = None
            if isinstance(node, ast.Assign):
                target_nodes = list(node.targets)
                value_node = node.value
            elif isinstance(node, ast.AnnAssign):
                target_nodes = [node.target]
                value_node = node.value
            elif isinstance(node, ast.NamedExpr):
                target_nodes = [node.target]
                value_node = node.value

            if value_node is None:
                continue

            value_is_path_like = _expr_is_path_like_value(value_node, names)
            value_contains_earth_call = _expr_contains_earth_agent_call(value_node)
            for target in target_nodes:
                for name in _collect_assignment_target_names(target):
                    if name in names:
                        continue
                    if value_is_path_like or (
                        value_contains_earth_call and _target_name_looks_path_like(name)
                    ):
                        names.add(name)
                        changed = True
    return names


def _detect_static_observation_policy_violation(
    *,
    code: str,
    next_code_exec_index: int,
    action_events: list[dict[str, object]],
    known_filelist_names: set[str] | None = None,
) -> dict[str, object] | None:
    hardcoded_paths = _find_hardcoded_earth_call_paths(code)
    if hardcoded_paths:
        return {
            "reason": "hardcoded_path_in_earth_agent_call",
            "details": hardcoded_paths[:5],
        }

    called_filelist = any(
        str(event.get("signature") or "").startswith("earth_agent.filelist|")
        for event in action_events
    )

    # First-turn file discovery must execute so variables like `files` are
    # persisted. Later turns still keep the existing file-list print guard.
    if not (next_code_exec_index == 1 and called_filelist):
        unsliced_filelist_prints = _find_unsliced_filelist_prints(
            code,
            known_filelist_names=known_filelist_names,
        )
        if unsliced_filelist_prints:
            return {
                "reason": "unsliced_filelist_print",
                "details": {
                    "print_calls": unsliced_filelist_prints,
                    "guidance": "Print concise file-list checks such as len(files), files[:5], and files[-5:], not the full list.",
                },
            }
    return None


def _is_relative_refinement_stage(curriculum_stage: str | None) -> bool:
    normalized = str(curriculum_stage or "").strip().lower()
    return normalized in {
        "relative_refinement",
        "stage2",
        "stage_2",
        "2",
        "stage3",
        "stage_3",
        "3",
    }


def _uses_relative_filelist_warning_policy(
    *,
    is_eval: bool,
    curriculum_stage: str | None,
) -> bool:
    if is_eval:
        return False
    return _is_relative_refinement_stage(curriculum_stage)


def _is_full_filelist_policy_violation(
    policy_violation: dict[str, object] | None,
    *,
    code: str = "",
    known_filelist_names: set[str] | None = None,
) -> bool:
    if not policy_violation:
        return False
    reason = str(policy_violation.get("reason") or "").strip()
    if reason in {
        "unsliced_filelist_print",
        "unsliced_filelist_print_first_step",
        "full_filelist_printed_first_step",
    }:
        return True
    if reason == "observation_too_large":
        return bool(
            _find_unsliced_filelist_prints(
                code,
                known_filelist_names=known_filelist_names,
            )
        )
    return False


def _extract_policy_print_calls(details: object) -> str:
    if isinstance(details, dict):
        print_calls = details.get("print_calls")
        if isinstance(print_calls, list) and print_calls:
            return "; ".join(str(item) for item in print_calls[:2])
    return ""


def _format_observation_policy_retry_reason(policy_violation: dict[str, object]) -> str:
    reason = str(policy_violation.get("reason") or "observation_policy_violation")
    details = policy_violation.get("details")

    if reason == "hardcoded_path_in_earth_agent_call":
        return f"hard-coded path in `earth_agent.call(...)`: {details}"
    if reason in {"unsliced_filelist_print", "unsliced_filelist_print_first_step"}:
        print_calls = _extract_policy_print_calls(details)
        return f"full file-list print{': ' + print_calls if print_calls else ''}"
    if reason == "observation_too_large":
        if isinstance(details, dict):
            return f"observation too large: {details.get('chars')} chars"
        return "observation too large"
    if reason == "full_filelist_printed_first_step":
        if isinstance(details, dict):
            return f"full file list printed: {details.get('filelist_like_items')} items"
        return "full file list printed"
    return f"{reason}: {details}"


def _detect_observation_policy_violation(
    *,
    code: str,
    output_text: str,
    code_exec_count: int,
    action_events: list[dict[str, object]],
    known_filelist_names: set[str] | None = None,
) -> dict[str, object] | None:
    if not HARD_ABORT_ON_OBSERVATION_POLICY:
        return None

    hardcoded_paths = _find_hardcoded_earth_call_paths(code)
    if hardcoded_paths:
        return {
            "reason": "hardcoded_path_in_earth_agent_call",
            "details": hardcoded_paths[:5],
        }

    if len(str(output_text or "")) > OBSERVATION_MAX_CHARS:
        return {
            "reason": "observation_too_large",
            "details": {
                "chars": len(str(output_text or "")),
                "max_chars": OBSERVATION_MAX_CHARS,
            },
        }

    return None


def _literal_string_from_ast(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        value = ast.literal_eval(node)
    except Exception:
        return None
    return str(value).strip() if isinstance(value, str) and value.strip() else None


def _extract_earth_agent_disclosure_actions(code: str) -> list[dict[str, object]]:
    text = str(code or "").strip()
    if not text:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    actions: list[dict[str, object]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            not isinstance(func, ast.Attribute)
            or not isinstance(func.value, ast.Name)
            or func.value.id != "earth_agent"
        ):
            continue

        method = str(func.attr)
        if method not in {"skill", "tools", "doc", "call"}:
            continue

        kit_node = node.args[0] if len(node.args) >= 1 else None
        tool_node = node.args[1] if len(node.args) >= 2 else None
        for kw in node.keywords:
            if kw.arg == "kit":
                kit_node = kw.value
            elif kw.arg == "tool_name":
                tool_node = kw.value

        actions.append(
            {
                "method": method,
                "kit": _literal_string_from_ast(kit_node),
                "tool": _literal_string_from_ast(tool_node),
                "label": _normalize_ast_expr(node),
                "lineno": int(getattr(node, "lineno", 0) or 0),
                "col_offset": int(getattr(node, "col_offset", 0) or 0),
            }
        )

    actions.sort(key=lambda item: (int(item.get("lineno", 0)), int(item.get("col_offset", 0))))
    return actions


def _find_progressive_disclosure_violations(
    actions: list[dict[str, object]],
    *,
    seen_skill_kits: set[str],
    seen_tool_docs: set[tuple[str, str]],
) -> list[str]:
    violations: list[str] = []
    for action in actions:
        method = str(action.get("method") or "")
        kit = str(action.get("kit") or "").strip()
        tool = str(action.get("tool") or "").strip()
        label = str(action.get("label") or "").strip()

        if method == "doc":
            if not kit or not tool:
                violations.append(
                    "`earth_agent.doc(...)` must use literal kit and tool names."
                )
                continue
            if kit not in seen_skill_kits:
                violations.append(
                    f"Before reading this doc, you did not read `earth_agent.skill(\"{kit}\")` "
                    "in an earlier successful code block."
                )
            continue

        if method == "call":
            if not kit or not tool:
                violations.append(
                    "`earth_agent.call(...)` must use literal kit and tool names."
                )
                continue
            if (kit, tool) not in seen_tool_docs:
                violations.append(
                    f"Before calling `{tool}`, you did not read `earth_agent.doc(\"{kit}\", \"{tool}\")` "
                    "in an earlier successful code block."
                )
    return violations


def _is_earth_agent_call_node(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "earth_agent"
        and func.attr == "call"
    )


def _node_is_inside(parent: ast.AST, target: ast.AST) -> bool:
    return any(child is target for child in ast.walk(parent))


def _earth_call_is_saved_to_variable(node: ast.Call, parent_map: dict[ast.AST, ast.AST]) -> bool:
    current: ast.AST = node
    while current in parent_map:
        parent = parent_map[current]
        if isinstance(parent, ast.Assign):
            return _node_is_inside(parent.value, node)
        if isinstance(parent, ast.AnnAssign):
            return parent.value is not None and _node_is_inside(parent.value, node)
        if isinstance(parent, ast.AugAssign):
            return _node_is_inside(parent.value, node)
        if isinstance(parent, ast.stmt):
            return False
        current = parent
    return False


def _find_unsaved_earth_agent_calls(code: str) -> list[str]:
    text = str(code or "").strip()
    if not text:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    parent_map = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    labels: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_earth_agent_call_node(node):
            continue
        if _earth_call_is_saved_to_variable(node, parent_map):
            continue
        label = _normalize_ast_expr(node)
        if label and label not in labels:
            labels.append(label)
    return labels


def _code_has_print_call(code: str) -> bool:
    text = str(code or "").strip()
    if not text:
        return False
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tokens = []
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                tokens.append(token)
        except tokenize.TokenError:
            pass
        for idx, token in enumerate(tokens):
            if token.type != tokenize.NAME or token.string != "print":
                continue
            for next_token in tokens[idx + 1 :]:
                if next_token.type in {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}:
                    continue
                return next_token.type == tokenize.OP and next_token.string == "("
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "print":
            return True
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "print"
            and isinstance(func.value, ast.Name)
            and func.value.id == "builtins"
        ):
            return True
    return False


def _truncate_output(text: str, max_chars: int = 8000) -> str:
    """Truncate long code output while keeping both the head and tail."""
    if not TRUNCATE_OUTPUT:
        return text
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n\n... [truncated, total {len(text)} characters] ...\n\n" + text[-half:]


_STATE_PERSISTENCE_LINE_PREFIXES = (
    "State restore skipped names:",
    "State persistence auto-normalized names:",
    "State persistence skipped names:",
    "StateSaveError:",
)


def _extract_state_persistence_notes(stderr_text: str) -> list[str]:
    notes: list[str] = []
    for raw_line in str(stderr_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for prefix in _STATE_PERSISTENCE_LINE_PREFIXES:
            if line.startswith(prefix):
                notes.append(line)
                break
    return notes


def _build_invalid_action_state_note(mode: str) -> str:
    if mode == "repeated_code":
        return (
            "Execution/state status: this latest code block was blocked before execution. "
            "No statements ran, no tool calls were made, and no new variables were persisted from this blocked block. "
            "Any variables currently available come only from earlier executed blocks."
        )
    if mode == "repeated_action":
        return (
            "Execution/state status: this latest code block was blocked before execution because it only repeated "
            "non-read-only EarthAgent actions that had already completed successfully. No new variables were persisted from this blocked block. "
            "Read-only discovery helpers such as `earth_agent.filelist(...)`, `earth_agent.skill(...)`, "
            "`earth_agent.doc(...)`, and `earth_agent.tools(...)` may be repeated; exact duplicate `earth_agent.call(...)` "
            "requests remain blocked by resolved runtime arguments."
        )
    if mode == "repeated_runtime_call":
        return (
            "Execution/state status: the code started, but an `earth_agent.call(...)` repeated a previous successful "
            "tool call with identical resolved runtime arguments, so that repeated tool call was blocked. "
            "Statements before the blocked call may have run; statements after it did not run. "
            "Reuse the previous result, or change `output_path` / another meaningful tool argument before calling again."
        )
    if mode == "unsaved_tool_call":
        return (
            "Execution/state status: this code block was blocked before execution. The `earth_agent.call(...)` did not run, "
            "no tool side effects occurred, and no variables were persisted from this blocked block."
        )
    if mode == "missing_print":
        return (
            "Execution/state status: this code block was blocked before execution because it would produce no observable output. "
            "No statements ran, no tool calls were made, and no variables were persisted from this blocked block."
        )
    if mode == "progressive_disclosure":
        return (
            "Execution/state status: this code block was blocked before execution by progressive disclosure. "
            "No code ran and no variables changed."
        )
    if mode == "premature_final_answer":
        return (
            "Execution/state status: the final answer reply was rejected before episode termination because the required minimum grounded work had not been completed yet. "
            "No new Python code was executed by that answer-only reply, and the namespace remains exactly as it was after the last successful code execution."
        )
    if mode == "observation_policy":
        return "State: code not executed; variables unchanged."
    if mode == "observation_policy_after_execution":
        return "State: code executed; unsafe observation withheld."
    if mode == "missing_action":
        return (
            "Execution/state status: no Python code block was executed for the previous reply, "
            "so no variables changed and no new state was persisted."
        )
    return (
        "Execution/state status: the previous reply was rejected before any new valid action ran. "
        "No new variables were persisted from that rejected reply."
    )


def _is_filelist_policy_reason_text(reason: str) -> bool:
    lowered_reason = str(reason or "").lower()
    return "file-list" in lowered_reason or "file list" in lowered_reason


def _build_observation_policy_warning(
    reason: str,
    *,
    mode: str,
    curriculum_stage: str | None,
    is_eval: bool = False,
) -> str:
    if (is_eval or _is_relative_refinement_stage(curriculum_stage)) and _is_filelist_policy_reason_text(reason):
        return (
            "[FORMAT_ERROR_RETRY]\n"
            "Your file-list observation is too broad, so the code was not executed."
        )

    if _is_relative_refinement_stage(curriculum_stage):
        if mode == "observation_policy_after_execution":
            return (
                "[FORMAT_ERROR_RETRY]\n"
                "Your previous operation is not recommended, so its observation was withheld. Please revise your next step."
            )
        return (
            "[FORMAT_ERROR_RETRY]\n"
            "Your previous operation is not recommended, so the code was not executed. Please modify it."
        )

    lowered_reason = str(reason or "").lower()
    after_execution = mode == "observation_policy_after_execution"
    blocked_suffix = "the observation was withheld" if after_execution else "the code was not executed"
    if "file-list" in lowered_reason or "file list" in lowered_reason:
        guidance = (
            f"Your file-list observation is too broad, so {blocked_suffix}. "
            "Please print a small slice or count,  `len(files)`, `files[:5]`, and `files[-5:]`."
        )
    elif "hard-coded path" in lowered_reason or "hardcoded path" in lowered_reason:
        guidance = (
            f"Hard-coded paths in tool calls are not recommended, so {blocked_suffix}. "
            "Use variables from `earth_agent.filelist(...)` or previous tool results instead."
        )
    elif "too large" in lowered_reason:
        guidance = (
            f"The observation was too large, so {blocked_suffix}. "
            "Please print compact summaries, counts, or small slices."
        )
    else:
        guidance = f"Your previous operation is not recommended, so {blocked_suffix}. Please modify it."

    return (
        "[FORMAT_ERROR_RETRY]\n"
        f"{guidance}\n"
        f"{_build_invalid_action_state_note(mode)}\n"
        f"Reason: {reason}"
    )


def _build_code_execution_status_feedback(
    exec_result: dict,
    *,
    code_exec_index: int,
    earth_action_count: int,
) -> str:
    error_text = exec_result.get("error")
    stderr_text = str(exec_result.get("stderr") or "")
    persistence_notes = _extract_state_persistence_notes(stderr_text)
    lines = [
        "[CODE_EXECUTION_STATUS]",
        f"Executed: yes (code execution #{code_exec_index}).",
    ]

    if error_text is None:
        lines.extend([
            "Success: yes. The code block completed normally.",
            "State persistence: completed after execution. Serializable variables assigned by this code are available in later code blocks.",
            "If stderr lists skipped names, those specific variables were not persisted. If stderr lists auto-normalized names, those variables were persisted after safe conversion.",
        ])
        if earth_action_count:
            lines.append(
                "Repeated-call tracking: exact duplicate `earth_agent.call(...)` requests with identical resolved runtime arguments remain blocked. "
                "Read-only discovery helpers (`filelist`, `skill`, `doc`, `tools`) may be repeated."
            )
    else:
        lines.extend([
            "Success: no. The code block started running but raised an error.",
            "State persistence: still attempted after the error. Variables assigned before the exception may be available later if they were serializable; statements after the exception did not run.",
            "Repeated-code tracking: this exact code block may be rejected as repeated_code if you submit it again immediately unchanged.",
        ])
        if earth_action_count:
            lines.append(
                "EarthAgent action tracking: because the block failed, its EarthAgent actions are not marked as successfully completed for repeated-action detection, although side effects before the exception may already have happened."
            )
        lines.append(
            "Next step: diagnose the error and write a smaller corrected block. Do not blindly rerun the same code."
        )

    if persistence_notes:
        lines.append("Persistence details from stderr: " + " | ".join(persistence_notes))
    return "\n".join(lines)


def _build_invalid_action_warning(
    reason: str,
    *,
    mode: str,
    curriculum_stage: str | None = None,
    is_eval: bool = False,
) -> str:
    if mode in {"observation_policy", "observation_policy_after_execution"}:
        return _build_observation_policy_warning(
            reason,
            mode=mode,
            curriculum_stage=curriculum_stage,
            is_eval=is_eval,
        )

    if mode == "missing_action":
        guidance = (
            "Your previous reply did not contain a valid next action.\n"
            "For the next turn, output exactly one Python code block for the next step, "
            "or output a standalone final answer in `<Answer>X</Answer>` format."
        )
    elif mode == "repeated_code":
        guidance = (
            "Your latest Python code block matches the immediately previous Python code block.\n"
            "Do not submit the same code block twice in a row. "
            "Use the latest observation to diagnose what changed, "
            "then produce a meaningfully different next step. "
            "Read-only EarthAgent actions such as `earth_agent.filelist(...)`, `earth_agent.skill(...)`, "
            "and `earth_agent.doc(...)` may still be used again inside a different code block; "
            "what is blocked here is only the identical whole code block repeated on consecutive code turns."
        )
    elif mode == "repeated_action":
        guidance = (
            "Your latest Python code block repeats non-read-only EarthAgent actions that were already executed successfully earlier.\n"
            "Read-only discovery helpers such as `earth_agent.filelist(...)`, `earth_agent.skill(...)`, "
            "`earth_agent.doc(...)`, and `earth_agent.tools(...)` may be repeated. Exact duplicate "
            "`earth_agent.call(...)` requests with identical resolved runtime arguments remain blocked; "
            "reuse the previous result or change a meaningful tool argument."
        )
    elif mode == "repeated_runtime_call":
        guidance = (
            "Your latest Python code block tried to repeat an `earth_agent.call(...)` whose resolved runtime arguments "
            "exactly match a previous successful tool call.\n"
            "The environment now allows corrected reruns when `output_path` or another meaningful tool argument actually changes, "
            "but it blocks exact duplicate tool calls. Reuse the previous returned result, or rerun with a genuinely different "
            "`output_path` / parameter set."
        )
    elif mode == "unsaved_tool_call":
        guidance = (
            "Your latest Python code block attempted to call a tool via EarthAgent without saving the returned value first.\n"
            "Every `earth_agent.call(...)` result must be assigned to a variable before it can be used or printed, "
            "for example `result = earth_agent.call(...)`.\n"
            "Read-only observation helpers such as `earth_agent.skill(...)`, `earth_agent.doc(...)`, "
            "`earth_agent.tools(...)`, and `earth_agent.filelist(...)` may be printed directly.\n"
            "The code was not executed, so no tool side effects occurred. Rewrite the next action with saved variables."
        )
    elif mode == "missing_print":
        guidance = (
            "Your latest Python code block did not contain any `print(...)` call.\n"
            "Every executable code block must print a concise observation, such as counts, existence checks, "
            "selected filenames, returned values, or computed numeric summaries.\n"
            "The code was not executed, so no variable updates or tool side effects occurred. "
            "Rewrite the next action with at least one useful `print(...)` statement."
        )
    elif mode == "progressive_disclosure":
        guidance = (
            "Your latest Python code block violated progressive disclosure.\n"
            "Use turn-based order only: earlier code block `earth_agent.skill(kit)` -> later code block "
            "`earth_agent.doc(kit, tool_name)` -> later code block `earth_agent.call(kit, tool_name, ...)`.\n"
            "Do not put `skill`, `doc`, and `call` for the same tool in the same code block."
        )
    elif mode == "premature_final_answer":
        guidance = (
            "Your latest reply tried to finish with a final answer too early.\n"
            "In training episodes, you must first complete enough grounded work before answering: "
            "execute real code, print useful observations, and complete at least one successful `earth_agent.call(...)` when the task requires tool-based computation.\n"
            "Do not jump directly to `<Answer>...</Answer>` from planning or weak observations."
        )
    else:
        guidance = "Your previous reply did not follow the required CodeAct protocol."
    return (
        "[FORMAT_ERROR_RETRY]\n"
        f"{guidance}\n"
        f"{_build_invalid_action_state_note(mode)}\n"
        f"Reason: {reason}\n"
        "Keep the next reply short, concrete, and compliant with the required format."
    )


def _build_terminal_failure_feedback(reason: str) -> str:
    return (
        "[TERMINAL_FEEDBACK]\n"
        "The task was terminated early because the interaction got stuck or hit an infrastructure failure.\n"
        "Execution/state status: no further code will run in this episode. "
        "Any persisted variables are only for the already-finished internal session and cannot be used anymore.\n"
        f"Reason: {reason}\n"
        "Treat this episode as failed with a negative final reward."
    )


def _build_ordinary_failure_feedback(reason: str) -> str:
    return (
        "[TERMINAL_FEEDBACK]\n"
        "The task ended without a valid final answer.\n"
        "Execution/state status: no further code will run in this episode. "
        "Any persisted variables are only for the already-finished internal session and cannot be used anymore.\n"
        f"Reason: {reason}\n"
        "Treat this episode as a normal failed attempt."
    )


def _build_policy_violation_feedback(reason: str, details: object) -> str:
    return (
        "[TERMINAL_FEEDBACK]\n"
        "The task was terminated early because the latest code execution violated the observation policy.\n"
        "Execution/state status: no further code will run in this episode. "
        "The model must learn to print concise slices/summaries, avoid printing absolute paths, "
        "and avoid hard-coded file paths in tool calls.\n"
        f"Reason: {reason}\n"
        f"Details: {details}\n"
        "Treat this episode as a normal failed attempt; policy penalties are recorded but not applied to failed-episode reward."
    )


async def handle_question(model_configs: list, question: dict, is_eval: bool = False) -> dict:
    """
    Handle a single question and return a result dict.
    Uses a custom multi-turn loop: LLM generates code, code executes, output is returned, then the loop continues.

    JSON file structure, as a list where each item is one record:
      {"type": "meta", ...}            # Question metadata, written immediately.
      {"type": "input", ...}           # Full input, written immediately.
      {"type": "turn", "turn": N, ...} # Per-turn messages, written as soon as produced.
      {"type": "result", ...}          # Final answer and timing statistics.
      {"type": "error", ...}           # Exception details if an error occurs.
    """
    current_epoch = _resolve_current_epoch(temp_dir_path)
    max_turns = EVAL_MAX_TURNS if is_eval else MAX_TURNS
    policy_hard_abort_enabled = HARD_ABORT_ON_OBSERVATION_POLICY and not is_eval
    if not is_eval:
        question = _shuffle_question_choices(question, epoch_id=current_epoch)
    qid = question["question_id"]
    question_instance_id = str(question.get("_question_instance_id") or qid)
    question_instance_ordinal = int(question.get("_question_instance_ordinal") or 1)
    log_path = temp_dir_path / "questions" / f"q{_sanitize_question_id(question_instance_id)}.json"
    t_start = time.time()
    session_id = f"s_{qid}_{time.time_ns()}_{os.getpid()}_{uuid.uuid4().hex[:12]}"
    question_output_dir = _prepare_question_output_dir(
        question_instance_id,
        session_id=session_id,
        batch_dir=temp_dir_path,
    )

    # Build complete input.
    curriculum_info = get_question_curriculum_info(qid)
    active_plan_payload, active_plan_key = _resolve_curriculum_plan_payload(
        question,
        curriculum_info,
    )
    question_sys_prompt = build_system_prompt(
        max_turns=max_turns,
        curriculum_stage=str(curriculum_info.get("stage") or "").strip(),
    )
    query = question["auto"] + question["data"]
    if question["choices"]:
        query += "\n" + "\n".join([
            "{}.{}".format(chr(ord("A") + i), choice)
            for i, choice in enumerate(question["choices"])
        ])
    plan_hint, plan_hint_policy = _get_plan_hint_payload(
        question,
        is_eval=is_eval,
        batch_dir=temp_dir_path,
        curriculum_info=curriculum_info,
    )
    if plan_hint:
        query += "\n\n" + plan_hint
    missing_curriculum_plan_error = ""
    if (
        _FAIL_ON_MISSING_CURRICULUM_PLAN
        and not is_eval
        and plan_hint_policy.get("curriculum_enabled")
        and plan_hint_policy.get("curriculum_plan_key")
        and not plan_hint_policy.get("selected_plan_available")
    ):
        missing_key = plan_hint_policy.get("curriculum_plan_key")
        missing_curriculum_plan_error = (
            f"curriculum stage requires plan key {missing_key!r}, "
            "but the loaded question has no non-empty payload for that key"
        )

    # Keep the complete record list in memory and overwrite the JSON file after each append.
    records = []

    def push(record: dict):
        """Append one record and write it immediately."""
        records.append(record)
        _write_question_log(log_path, records)

    # Write metadata and input immediately.
    meta_record = {
        "type": "meta",
        "question_id": qid,
        "question_instance_id": question_instance_id,
        "question_instance_ordinal": question_instance_ordinal,
        "run_start": datetime.now().isoformat(),
        "model": model_name,
        "choices": question["choices"],
        "gt_answer": question.get("gt_answer"),
        "helper_policy": {
            "force_eval_aligned": FORCE_EVAL_ALIGNED_HELPER_POLICY,
            "require_print": REQUIRE_PRINT_IN_CODE,
            "require_saved_tool_calls": REQUIRE_SAVED_TOOL_CALLS,
            "allow_repeated_earth_calls": ALLOW_REPEATED_EARTH_CALLS,
        },
    }
    if not LEAN_QUESTION_LOGS:
        meta_record.update({
            "session_id": session_id,
            "choice_shuffle": question.get("choice_shuffle"),
            "tool_output_dir": str(question_output_dir),
        })
    push(meta_record)

    input_record = {
        "type": "input",
        "question_auto": question["auto"],
        "question_data": question["data"],
        "question_instance_id": question_instance_id,
        "question_instance_ordinal": question_instance_ordinal,
    }
    if LEAN_QUESTION_LOGS:
        input_record.update({
            "system_prompt_chars": len(question_sys_prompt),
            "plan_hint_enabled": bool(plan_hint),
            "plan_hint_reason": plan_hint_policy.get("reason"),
            "plan_hint_selected_plan_key": plan_hint_policy.get("selected_plan_key"),
            "question_plan_tools": question.get("plan_tools"),
            "question_toolkit": question.get("toolkit"),
            "question_gt_code": question.get("gt_code"),
        })
    else:
        input_record.update({
            "system_prompt": question_sys_prompt,
            "question_plan": question.get("plan"),
            "question_plan_mid": question.get("plan-mid"),
            "question_active_plan_key": active_plan_key,
            "question_active_plan": active_plan_payload,
            "question_plan_tools": question.get("plan_tools"),
            "question_toolkit": question.get("toolkit"),
            "question_gt_code": question.get("gt_code"),
            "question_curriculum": curriculum_info,
            "plan_hint": plan_hint,
            "plan_hint_policy": plan_hint_policy,
        })
    push(input_record)

    if missing_curriculum_plan_error:
        push({
            "type": "error",
            "question_id": qid,
            "error_type": "MissingCurriculumPlan",
            "error_message": missing_curriculum_plan_error,
            "plan_hint_policy": plan_hint_policy,
            "run_end": datetime.now().isoformat(),
        })
        run_logger.error(f"[Q{qid}] {missing_curriculum_plan_error}")
        return {
            "question_id": qid,
            "answer": f"Error: {missing_curriculum_plan_error}",
            "raw_answer": f"Error: {missing_curriculum_plan_error}",
            "gt_answer": question.get("gt_answer"),
            "correct": False,
            "answer_format_ok": False,
            "answer_source": "missing_curriculum_plan",
            "code_exec_count": 0,
            "elapsed_seconds": round(time.time() - t_start, 2),
            "tool_output_dir": str(question_output_dir),
            "fatal_error": True,
        }

    run_logger.info(
        f"[Q{qid} run#{question_instance_ordinal}] started, "
        f"question_instance_id={question_instance_id}, tool_output_dir={question_output_dir}"
    )
    run_logger.info(
        f"[Q{qid}] helper_policy force_eval_aligned={FORCE_EVAL_ALIGNED_HELPER_POLICY} "
        f"require_print={REQUIRE_PRINT_IN_CODE} "
        f"require_saved_tool_calls={REQUIRE_SAVED_TOOL_CALLS} "
        f"allow_repeated_earth_calls={ALLOW_REPEATED_EARTH_CALLS}"
    )
    if LEAN_QUESTION_LOGS:
        run_logger.info(
            f"[Q{qid}] plan_hint enabled={plan_hint_policy.get('enabled')} "
            f"reason={plan_hint_policy.get('reason')} "
            f"selected_plan_key={plan_hint_policy.get('selected_plan_key')} "
            f"current_epoch={current_epoch}"
        )
    else:
        run_logger.info(
            f"[Q{qid}] plan_hint enabled={plan_hint_policy.get('enabled')} "
            f"reason={plan_hint_policy.get('reason')} "
            f"current_epoch={current_epoch} "
            f"selected_plan_key={plan_hint_policy.get('selected_plan_key')} "
            f"curriculum_stage={curriculum_info.get('stage')} "
            f"curriculum_enabled={curriculum_info.get('enabled')}"
        )

    # Conversation messages in OpenAI format.
    messages = [
        {"role": "system", "content": question_sys_prompt},
        {"role": "user", "content": f"Question: {query}"},
    ]
    # Full message history for logging and answer extraction.
    all_messages = list(messages)
    code_exec_count = 0
    turn_idx = 0
    llm_call_count = 0             # Actual LLM calls, used for turn-limit enforcement.
    previous_submitted_code_meta: dict[str, object] | None = None
    # Only successful EarthAgent actions participate in action-repeat detection.
    seen_action_signatures: dict[str, dict[str, object]] = {}
    seen_skill_kits: set[str] = set()
    seen_tool_docs: set[tuple[str, str]] = set()
    seen_filelist_names: set[str] = set()
    successful_code_exec_count = 0
    successful_earth_call_count = 0
    episode_runtime_call_audit: list[dict[str, object]] = []
    total_prompt_tokens = 0            # Cumulative input token count.
    total_completion_tokens = 0        # Cumulative output token count.
    group_id = str(qid)
    plan_payload = active_plan_payload
    plan_tools = _extract_plan_tool_names(question, plan_payload=plan_payload)
    # Persistent namespace: variables are preserved across code blocks within one question.
    exec_ns = create_namespace(question_output_dir)
    fatal_error = False
    consecutive_invalid_action_warnings = 0
    repeated_behavior_warning_count = 0
    progressive_disclosure_warning_count = 0
    invalid_action_warning_total = 0
    invalid_action_warning_counts_by_mode: dict[str, int] = {}
    relaxed_observation_policy_warnings: set[str] = set()
    final_answer_emitted = False
    forced_terminal_feedback: str | None = None
    forced_final_answer: str | None = None
    forced_answer_source: str | None = None
    forced_final_reward: float | None = None
    toolkit = question.get("toolkit") if isinstance(question.get("toolkit"), dict) else None
    gt_code = str(question.get("gt_code") or "").strip()
    request_extra_body_base = {
        "session_id": session_id,
        "question_id": qid,
        "turn_type": "main",
        "is_eval": is_eval,
        "choices": _normalize_transport_json_value(question.get("choices")),
        "choice_shuffle": _normalize_transport_json_value(question.get("choice_shuffle")),
    }
    if not ROLLOUT_ONLY_MODE:
        request_extra_body_base["group_id"] = group_id
    curriculum_stage = str(curriculum_info.get("stage") or "").strip()
    curriculum_reward_profile = (
        dict(curriculum_info.get("reward_profile"))
        if isinstance(curriculum_info.get("reward_profile"), dict)
        else None
    )
    curriculum_trainer_profile = (
        dict(curriculum_info.get("trainer_profile"))
        if isinstance(curriculum_info.get("trainer_profile"), dict)
        else None
    )
    if not ROLLOUT_ONLY_MODE and curriculum_info.get("enabled") and curriculum_stage:
        request_extra_body_base["curriculum_stage"] = curriculum_stage
    if not ROLLOUT_ONLY_MODE and curriculum_info.get("enabled") and active_plan_key:
        request_extra_body_base["curriculum_plan_key"] = active_plan_key
    if not ROLLOUT_ONLY_MODE and curriculum_reward_profile:
        request_extra_body_base["curriculum_reward_profile"] = curriculum_reward_profile
    if not ROLLOUT_ONLY_MODE and plan_payload:
        request_extra_body_base["plan"] = _normalize_transport_json_value(plan_payload)
    if not ROLLOUT_ONLY_MODE and plan_tools:
        request_extra_body_base["plan_tools"] = plan_tools
    if not ROLLOUT_ONLY_MODE and toolkit:
        request_extra_body_base["toolkit"] = dict(toolkit)
    if not ROLLOUT_ONLY_MODE and gt_code:
        request_extra_body_base["gt_code"] = gt_code
    if current_epoch is not None:
        request_extra_body_base["epoch_id"] = current_epoch
    if EXTERNAL_API_MODE:
        request_extra_body_base = {}
    previous_code_execution_metadata: dict[str, object] | None = None

    async def flush_session_done(
        *,
        final_reward: float,
        terminal_feedback: str,
        answer_format_ok: bool,
        final_answer: str,
        answer_source: str,
        elapsed_seconds: float,
        invalid_action_reward_delta: float | None = None,
    ) -> None:
        if SKIP_SESSION_DONE:
            return
        dummy_messages = [{"role": "user", "content": "session done."}]
        api_kwargs_template = {
            "messages": dummy_messages,
            "temperature": 0.0,
            "max_tokens": 1,
            "timeout": SESSION_DONE_TIMEOUT_SECONDS,
            "extra_body": {
                **dict(request_extra_body_base),
                "turn_type": "side",
                "session_done": True,
                "final_reward": final_reward,
                "terminal_feedback": terminal_feedback,
                "terminal_feedback_role": "user",
                "answer_format_ok": answer_format_ok,
                "final_answer": final_answer,
                "gt_answer_letter": _get_gt_answer_letter(question.get("gt_answer")),
                "total_turns": turn_idx,
                "code_exec_count": code_exec_count,
                "elapsed_seconds": round(elapsed_seconds, 2),
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "answer_source": answer_source,
                "invalid_action_warning_count": invalid_action_warning_total,
                "invalid_action_warning_counts_by_mode": _normalize_transport_json_value(
                    invalid_action_warning_counts_by_mode
                ),
                "invalid_action_reward_delta": (
                    float(invalid_action_reward_delta)
                    if invalid_action_reward_delta is not None
                    else _calculate_invalid_action_warning_reward_delta(
                        invalid_action_warning_total
                    )
                ),
            }
        }
        if model_configs:
            await _chat_completion_with_fallback(
                model_configs,
                api_kwargs_template,
                context=f"[Q{qid}] session_done flush API",
                inherit_generate_args=True,
            )
            run_logger.info(
                f"[Q{qid}] session_done flushed ok session_id={session_id} final_reward={final_reward}"
            )

    def register_invalid_action(reason: str, *, mode: str) -> bool:
        nonlocal turn_idx, forced_terminal_feedback, forced_final_answer, forced_answer_source, forced_final_reward
        nonlocal consecutive_invalid_action_warnings
        nonlocal repeated_behavior_warning_count
        nonlocal progressive_disclosure_warning_count
        nonlocal invalid_action_warning_total

        counter_update = _get_invalid_action_counter_update(
            mode,
            consecutive_invalid_action_warnings=consecutive_invalid_action_warnings,
            repeated_behavior_warning_count=repeated_behavior_warning_count,
            progressive_disclosure_warning_count=progressive_disclosure_warning_count,
        )
        consecutive_invalid_action_warnings = int(counter_update["consecutive_invalid_action_warnings"])
        repeated_behavior_warning_count = int(counter_update["repeated_behavior_warning_count"])
        progressive_disclosure_warning_count = int(counter_update["progressive_disclosure_warning_count"])
        current_warning_count = int(counter_update["current_warning_count"])
        max_warning_count = int(counter_update["max_warning_count"])
        threshold_reason = f"{reason}. {counter_update['threshold_reason']}"
        threshold_label = str(counter_update["threshold_label"])
        normalized_mode = str(mode or "unknown").strip() or "unknown"
        invalid_action_warning_total += 1
        invalid_action_warning_counts_by_mode[normalized_mode] = (
            invalid_action_warning_counts_by_mode.get(normalized_mode, 0) + 1
        )

        if is_eval:
            warning_text = _build_invalid_action_warning(
                reason,
                mode=mode,
                curriculum_stage=curriculum_stage,
                is_eval=True,
            )
            warning_msg = {"role": "user", "content": warning_text}
            messages.append(warning_msg)
            all_messages.append(warning_msg)
            push({
                "type": "turn",
                "turn": turn_idx,
                "role": "system_inject",
                "content": warning_text,
                "invalid_action_warning_count": invalid_action_warning_total,
                "invalid_action_warning_counts_by_mode": dict(invalid_action_warning_counts_by_mode),
                "timestamp": datetime.now().isoformat(),
            })
            turn_idx += 1
            run_logger.warning(
                f"[Q{qid}] eval {mode} warning {current_warning_count}/{max_warning_count}: {reason}"
            )
            return True
        if current_warning_count >= max_warning_count:
            forced_final_answer = f"Task aborted: {reason}"
            forced_terminal_feedback = _build_ordinary_failure_feedback(
                threshold_reason
            )
            forced_final_reward = None
            forced_answer_source = (
                f"ordinary_failure_{mode}"
                if mode
                else "ordinary_failure"
            )
            run_logger.warning(
                f"[Q{qid}] {threshold_label} reached "
                f"({current_warning_count}/{max_warning_count}): {reason}"
            )
            return False

        warning_text = _build_invalid_action_warning(
            reason,
            mode=mode,
            curriculum_stage=curriculum_stage,
            is_eval=False,
        )
        warning_msg = {"role": "user", "content": warning_text}
        messages.append(warning_msg)
        all_messages.append(warning_msg)
        push({
            "type": "turn",
            "turn": turn_idx,
            "role": "system_inject",
            "content": warning_text,
            "invalid_action_warning_count": invalid_action_warning_total,
            "invalid_action_warning_counts_by_mode": dict(invalid_action_warning_counts_by_mode),
            "timestamp": datetime.now().isoformat(),
        })
        turn_idx += 1
        run_logger.warning(
            f"[Q{qid}] {mode} warning "
            f"{current_warning_count}/{max_warning_count}: {reason}"
        )
        return True

    try:
        while llm_call_count < max_turns:
            # Call the LLM.
            rollout_temperature = EVAL_ROLLOUT_TEMPERATURE if is_eval else TRAIN_ROLLOUT_TEMPERATURE
            if (
                not is_eval
                and isinstance(curriculum_trainer_profile, dict)
                and curriculum_trainer_profile.get("rollout_temperature") is not None
            ):
                try:
                    rollout_temperature = float(curriculum_trainer_profile.get("rollout_temperature"))
                except (TypeError, ValueError):
                    rollout_temperature = TRAIN_ROLLOUT_TEMPERATURE
            request_max_tokens = EVAL_REQUEST_MAX_TOKENS if is_eval else MAIN_REQUEST_MAX_TOKENS
            api_kwargs_template = {
                "messages": messages,
                "temperature": rollout_temperature,
                "max_tokens": request_max_tokens,
                "timeout": MAIN_REQUEST_TIMEOUT_SECONDS,
                "extra_body": dict(request_extra_body_base),
            }
            if previous_code_execution_metadata is not None and not EXTERNAL_API_MODE:
                api_kwargs_template["extra_body"]["previous_code_execution"] = _normalize_transport_json_value(
                    previous_code_execution_metadata
                )

            response = await _chat_completion_with_fallback(
                model_configs,
                api_kwargs_template,
                context=f"[Q{qid}] turn#{turn_idx} LLM API",
                inherit_generate_args=True,
            )
            previous_code_execution_metadata = None
            if not response.choices:
                # _chat_completion_with_fallback already filters empty choices; this is a fallback.
                if not register_invalid_action(
                    "The model returned an empty or unusable reply: neither executable code nor a final answer was available.",
                    mode="missing_action",
                ):
                    break
                continue
            msg = response.choices[0].message
            content = _extract_assistant_text(
                msg,
                qid=qid,
                turn_idx=turn_idx,
                trim_code_tail=not is_eval,
            )
            usage = None
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
                total_prompt_tokens += response.usage.prompt_tokens
                total_completion_tokens += response.usage.completion_tokens

            original_content = content
            original_code = _extract_code_block(original_content)
            first_filelist_canonicalization: dict[str, object] | None = None
            if (
                CANONICALIZE_FIRST_FILELIST_TURN
                and not is_eval
                and llm_call_count == 0
                and code_exec_count == 0
                and original_code is not None
                and str(question.get("data") or "").strip()
            ):
                canonical_code = _build_canonical_first_filelist_code(
                    str(question.get("data") or "").strip(),
                    sample_count=CANONICAL_FIRST_FILELIST_SAMPLE_COUNT,
                )
                content = _replace_first_python_code_block(
                    original_content,
                    canonical_code,
                )
                first_filelist_canonicalization = {
                    "enabled": True,
                    "mode": "replace_first_code_block_only",
                    "reason": (
                        "SFT bootstrap normalization: replace only the first assistant Python "
                        "code block with the standard filelist reconnaissance block before execution."
                    ),
                    "data_dir": str(question.get("data") or "").strip(),
                    "sample_count": CANONICAL_FIRST_FILELIST_SAMPLE_COUNT,
                    "original_content": original_content,
                    "original_code": original_code,
                    "canonical_code": canonical_code,
                }
                run_logger.info(
                    f"[Q{qid}] canonicalized first filelist turn "
                    f"sample_count={CANONICAL_FIRST_FILELIST_SAMPLE_COUNT}"
                )

            # Record assistant message.
            assistant_msg = {"role": "assistant", "content": content}
            messages.append(assistant_msg)
            all_messages.append(assistant_msg)

            assistant_record = {
                "type": "turn",
                "turn": turn_idx,
                "role": "assistant",
                "session_turn_num": llm_call_count + 1,
                "content": content,
                "usage": usage,
                "timestamp": datetime.now().isoformat(),
            }
            if first_filelist_canonicalization is not None:
                assistant_record["first_filelist_canonicalization"] = first_filelist_canonicalization
            push(assistant_record)

            content_preview = content[:80].replace("\n", " ")
            run_logger.debug(f"[Q{qid}] turn#{turn_idx} AI | {content_preview!r}")
            turn_idx += 1
            llm_call_count += 1

            # Extract code first. Code blocks take priority over answer detection.
            # This prevents planning responses that contain both code and <Answer> from being misclassified as final answers.
            code = _extract_code_block(content)
            content_outside_code = _CODE_BLOCK_RE.sub("", content)

            # Detect <Answer> only when there is no code block.
            if not code and _ANSWER_TAG_RE.search(content_outside_code):
                answer_gate_reasons: list[str] = []
                if (
                    REQUIRE_SUCCESSFUL_CODE_EXEC_BEFORE_ANSWER
                    and successful_code_exec_count < MIN_SUCCESSFUL_CODE_EXECS_BEFORE_ANSWER
                ):
                    answer_gate_reasons.append(
                        "successful code executions="
                        f"{successful_code_exec_count} < required {MIN_SUCCESSFUL_CODE_EXECS_BEFORE_ANSWER}"
                    )
                if (
                    REQUIRE_SUCCESSFUL_EARTH_CALL_BEFORE_ANSWER
                    and successful_earth_call_count < MIN_SUCCESSFUL_EARTH_CALLS_BEFORE_ANSWER
                ):
                    answer_gate_reasons.append(
                        "successful earth_agent.call executions="
                        f"{successful_earth_call_count} < required {MIN_SUCCESSFUL_EARTH_CALLS_BEFORE_ANSWER}"
                    )
                if answer_gate_reasons:
                    if not register_invalid_action(
                        "; ".join(answer_gate_reasons),
                        mode="premature_final_answer",
                    ):
                        break
                    continue
                consecutive_invalid_action_warnings = 0
                final_answer_emitted = True
                run_logger.debug(f"[Q{qid}] detected <Answer> tag, ending dialogue")
                break

            if code:
                code_fingerprint = _normalize_code_fingerprint(code)
                previous_code_meta = (
                    previous_submitted_code_meta
                    if (
                        code_fingerprint
                        and previous_submitted_code_meta is not None
                        and previous_submitted_code_meta.get("fingerprint") == code_fingerprint
                    )
                    else None
                )
                current_action_events = _extract_earth_action_events(code)
                current_disclosure_actions = _extract_earth_agent_disclosure_actions(code)
                unsaved_earth_calls = _find_unsaved_earth_agent_calls(code)
                repeated_action_events = [
                    event for event in current_action_events
                    if str(event.get("signature") or "") in seen_action_signatures
                    # Runtime-valued tool calls are checked inside EarthAgentNamespace.call
                    # after variables such as output_path have been resolved. Read-only
                    # discovery actions may be repeated freely as actions; exact whole
                    # code-block repeats are handled independently below.
                    and not _is_runtime_tool_call_signature(event.get("signature"))
                    and not _is_read_only_earth_action_signature(event.get("signature"))
                ]

                if previous_code_meta is not None:
                    prev_exec_index = previous_code_meta.get("code_exec_index")
                    prev_turn = previous_code_meta.get("turn")
                    repeated_code_reason = (
                        "Your latest Python code block is exactly the same as the immediately "
                        "previous submitted code block"
                    )
                    if prev_turn is not None:
                        repeated_code_reason += f" (previous turn #{prev_turn}"
                        if prev_exec_index is not None:
                            repeated_code_reason += f", previous code execution #{prev_exec_index}"
                        repeated_code_reason += ")."
                    elif prev_exec_index is not None:
                        repeated_code_reason += f" (previous code execution #{prev_exec_index})."
                    else:
                        repeated_code_reason += "."
                    if not register_invalid_action(
                        repeated_code_reason,
                        mode="repeated_code",
                    ):
                        break
                    continue
                if code_fingerprint:
                    # Whole-code repeat tracking is separate from EarthAgent action
                    # tracking and intentionally checks only the immediately previous
                    # code block. This blocks blind consecutive copy-paste retries,
                    # while allowing a corrected rerun after an intervening doc/skill
                    # or diagnostic action.
                    previous_submitted_code_meta = {
                        "fingerprint": code_fingerprint,
                        "code_exec_index": None,
                        "turn": turn_idx,
                        "status": "submitted",
                    }

                if REQUIRE_PRINT_IN_CODE and not _code_has_print_call(code):
                    if not register_invalid_action(
                        "Your latest Python code block contains no `print(...)` call, so it would produce no observable output for the next step.",
                        mode="missing_print",
                    ):
                        break
                    continue
                if REQUIRE_SAVED_TOOL_CALLS and unsaved_earth_calls:
                    unsaved_desc = "; ".join(unsaved_earth_calls[:3])
                    if len(unsaved_earth_calls) > 3:
                        unsaved_desc += f"; ... ({len(unsaved_earth_calls)} unsaved EarthAgent calls total)"
                    if not register_invalid_action(
                        f"Your latest Python code block contains EarthAgent calls whose return values are not saved to variables: {unsaved_desc}",
                        mode="unsaved_tool_call",
                    ):
                        break
                    continue
                static_policy_violation = None
                static_full_filelist_violation = False
                static_policy_violation = _detect_static_observation_policy_violation(
                    code=code,
                    next_code_exec_index=code_exec_count + 1,
                    action_events=current_action_events,
                    known_filelist_names=seen_filelist_names,
                )
                static_full_filelist_violation = (
                    _uses_relative_filelist_warning_policy(
                        is_eval=is_eval,
                        curriculum_stage=curriculum_stage,
                    )
                    and _is_full_filelist_policy_violation(
                        static_policy_violation,
                        code=code,
                        known_filelist_names=seen_filelist_names,
                    )
                )
                if static_full_filelist_violation:
                    if "full_filelist_print" in relaxed_observation_policy_warnings:
                        reason = "repeated full file-list print after one warning"
                        forced_final_answer = f"Task aborted: {reason}"
                        forced_terminal_feedback = _build_ordinary_failure_feedback(
                            "Repeated full file-list print after one warning; "
                            "training sample truncated before executing the code."
                        )
                        forced_answer_source = "ordinary_failure_repeated_full_filelist_print"
                        run_logger.warning(f"[Q{qid}] training truncated: {reason}")
                        break
                    else:
                        relaxed_observation_policy_warnings.add("full_filelist_print")
                if static_policy_violation is not None:
                    policy_reason = _format_observation_policy_retry_reason(
                        static_policy_violation
                    )
                    if not register_invalid_action(
                        policy_reason,
                        mode="observation_policy",
                    ):
                        break
                    continue

                if not is_eval:
                    progressive_violations = _find_progressive_disclosure_violations(
                        current_disclosure_actions,
                        seen_skill_kits=seen_skill_kits,
                        seen_tool_docs=seen_tool_docs,
                    )
                    if progressive_violations:
                        violation_desc = "; ".join(progressive_violations[:3])
                        if len(progressive_violations) > 3:
                            violation_desc += f"; ... ({len(progressive_violations)} violations total)"
                        if not register_invalid_action(
                            violation_desc,
                            mode="progressive_disclosure",
                        ):
                            break
                        continue
                    repeat_checked_action_events = [
                        event for event in current_action_events
                        if not _is_runtime_tool_call_signature(event.get("signature"))
                        and not _is_read_only_earth_action_signature(event.get("signature"))
                    ]
                    if (
                        repeat_checked_action_events
                        and len(repeat_checked_action_events) == len(current_action_events)
                        and len(repeated_action_events) == len(repeat_checked_action_events)
                    ):
                        repeated_labels: list[str] = []
                        for event in repeated_action_events:
                            signature = str(event.get("signature") or "")
                            previous_action_meta = seen_action_signatures.get(signature, {})
                            prev_label = str(previous_action_meta.get("label") or event.get("label") or "").strip()
                            if prev_label and prev_label not in repeated_labels:
                                repeated_labels.append(prev_label)
                        repeated_desc = "; ".join(repeated_labels[:3]) if repeated_labels else "all EarthAgent actions in this block"
                        if len(repeated_labels) > 3:
                            repeated_desc += f"; ... ({len(repeated_labels)} repeated actions total)"
                        if not register_invalid_action(
                            f"Your latest Python code block only repeats earlier EarthAgent actions: {repeated_desc}",
                            mode="repeated_action",
                        ):
                            break
                        continue

                # Execute code.
                code_exec_count += 1
                run_logger.debug(f"[Q{qid}] executing code block #{code_exec_count} ({len(code)} characters)")
                previous_allow_repeated_calls_env = os.environ.get(
                    "SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS"
                )
                if is_eval:
                    os.environ["SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS"] = "1"
                try:
                    exec_result = execute_code(
                        code,
                        question_output_dir,
                        exec_globals=exec_ns,
                    )
                finally:
                    if is_eval:
                        if previous_allow_repeated_calls_env is None:
                            os.environ.pop("SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS", None)
                        else:
                            os.environ[
                                "SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS"
                            ] = previous_allow_repeated_calls_env
                runtime_call_audit = list(exec_result.get("earth_agent_runtime_calls") or [])
                episode_runtime_call_audit.extend(
                    dict(record)
                    for record in runtime_call_audit
                    if isinstance(record, dict)
                    and str(record.get("status") or "").strip().lower() == "ok"
                )
                blocked_repeated_runtime_calls = [
                    record for record in runtime_call_audit
                    if isinstance(record, dict)
                    and str(record.get("status") or "").strip().lower() == "blocked_repeated_call"
                ]
                if exec_result["error"] is not None and blocked_repeated_runtime_calls and not is_eval:
                    repeated_labels = []
                    for record in blocked_repeated_runtime_calls:
                        label = (
                            f"earth_agent.call({record.get('kit')!r}, {record.get('tool_name')!r}, "
                            f"resolved_kwargs={record.get('resolved_kwargs')!r})"
                        )
                        repeated_labels.append(label)
                    repeated_desc = "; ".join(repeated_labels[:2])
                    if len(repeated_labels) > 2:
                        repeated_desc += f"; ... ({len(repeated_labels)} repeated runtime calls total)"
                    if not register_invalid_action(
                        f"Your latest Python code block repeated previous successful tool calls with identical resolved runtime arguments: {repeated_desc}",
                        mode="repeated_runtime_call",
                    ):
                        break
                    continue

                if code_fingerprint:
                    if (
                        previous_submitted_code_meta is not None
                        and previous_submitted_code_meta.get("fingerprint") == code_fingerprint
                    ):
                        if previous_submitted_code_meta.get("code_exec_index") is None:
                            previous_submitted_code_meta["code_exec_index"] = code_exec_count
                        previous_submitted_code_meta["status"] = "executed"
                if exec_result["error"] is None:
                    # Only a successful execution counts as progress that clears the
                    # "consecutive invalid action" state. Repeated-behavior warnings
                    # are tracked separately across the full episode and are never
                    # cleared by successful execution.
                    consecutive_invalid_action_warnings = 0
                    successful_code_exec_count += 1
                    successful_earth_call_count += sum(
                        1
                        for record in runtime_call_audit
                        if isinstance(record, dict)
                        and str(record.get("status") or "").strip().lower() == "ok"
                        and str(record.get("kit") or "").strip()
                        and str(record.get("tool_name") or "").strip()
                    )
                    for event in current_action_events:
                        signature = str(event.get("signature") or "")
                        if not signature:
                            continue
                        if _is_read_only_earth_action_signature(signature):
                            continue
                        seen_action_signatures.setdefault(
                            signature,
                            {
                                "label": event.get("label"),
                                "code_exec_index": code_exec_count,
                                "turn": turn_idx,
                            },
                        )
                    for action in current_disclosure_actions:
                        method = str(action.get("method") or "")
                        kit = str(action.get("kit") or "").strip()
                        tool = str(action.get("tool") or "").strip()
                        if method == "skill" and kit:
                            seen_skill_kits.add(kit)
                        elif method == "doc" and kit and tool:
                            seen_tool_docs.add((kit, tool))
                    try:
                        executed_tree = ast.parse(code)
                    except SyntaxError:
                        executed_tree = None
                    if executed_tree is not None:
                        seen_filelist_names.update(
                            _collect_filelist_variable_names(
                                executed_tree,
                                initial_names=seen_filelist_names,
                            )
                        )

                # Build feedback message with raw output, without compression or patch injection.
                output_parts = []
                if exec_result["stdout"]:
                    output_parts.append(exec_result["stdout"])
                if exec_result["stderr"]:
                    output_parts.append(f"[stderr]\n{exec_result['stderr']}")
                if exec_result["error"]:
                    output_parts.append(f"[Error]\n{exec_result['error']}")

                output_text_raw = "\n".join(output_parts) if output_parts else "(No output)"
                policy_violation = None
                if policy_hard_abort_enabled:
                    policy_violation = _detect_observation_policy_violation(
                        code=code,
                        output_text=str(exec_result["stdout"] or ""),
                        code_exec_count=code_exec_count,
                        action_events=current_action_events,
                        known_filelist_names=seen_filelist_names,
                    )
                if policy_violation is not None:
                    reason = str(policy_violation.get("reason") or "observation_policy_violation")
                    details = policy_violation.get("details")
                    post_full_filelist_violation = (
                        _uses_relative_filelist_warning_policy(
                            is_eval=is_eval,
                            curriculum_stage=curriculum_stage,
                        )
                        and _is_full_filelist_policy_violation(
                            policy_violation,
                            code=code,
                            known_filelist_names=seen_filelist_names,
                        )
                    )
                    if (
                        post_full_filelist_violation
                        and "full_filelist_print" in relaxed_observation_policy_warnings
                    ):
                        forced_reason = "repeated full file-list print after one warning"
                        forced_final_answer = f"Task aborted: {forced_reason}"
                        forced_terminal_feedback = _build_ordinary_failure_feedback(
                            "Repeated full file-list print after one warning; "
                            "training sample truncated after execution and the unsafe observation was withheld."
                        )
                        forced_answer_source = "ordinary_failure_repeated_full_filelist_print"
                        previous_code_execution_metadata = {
                            "code_exec_index": code_exec_count,
                            "earth_agent_runtime_calls": _normalize_transport_json_value(runtime_call_audit),
                            "observation_policy_violation": _normalize_transport_json_value(policy_violation),
                        }
                        code_execution_record = {
                            "type": "turn",
                            "turn": turn_idx,
                            "role": "code_execution",
                            "code": code,
                            "code_fingerprint": code_fingerprint,
                            "earth_actions": [str(event.get("label") or "") for event in current_action_events],
                            "earth_agent_runtime_calls": runtime_call_audit,
                            "stdout": _truncate_output(str(exec_result["stdout"] or ""), max_chars=2000),
                            "stderr": _truncate_output(str(exec_result["stderr"] or ""), max_chars=2000),
                            "error": exec_result["error"],
                            "policy_violation": policy_violation,
                            "observation_withheld": True,
                            "terminal_feedback": forced_terminal_feedback,
                            "timestamp": datetime.now().isoformat(),
                        }
                        push(code_execution_record)
                        run_logger.warning(f"[Q{qid}] training truncated: {forced_reason}")
                        turn_idx += 1
                        break

                    if policy_violation is None:
                        pass
                    elif post_full_filelist_violation:
                        relaxed_observation_policy_warnings.add("full_filelist_print")
                        previous_code_execution_metadata = {
                            "code_exec_index": code_exec_count,
                            "earth_agent_runtime_calls": _normalize_transport_json_value(runtime_call_audit),
                            "observation_policy_violation": _normalize_transport_json_value(policy_violation),
                        }
                        code_execution_record = {
                            "type": "turn",
                            "turn": turn_idx,
                            "role": "code_execution",
                            "code": code,
                            "code_fingerprint": code_fingerprint,
                            "earth_actions": [str(event.get("label") or "") for event in current_action_events],
                            "earth_agent_runtime_calls": runtime_call_audit,
                            "stdout": _truncate_output(str(exec_result["stdout"] or ""), max_chars=2000),
                            "stderr": _truncate_output(str(exec_result["stderr"] or ""), max_chars=2000),
                            "error": exec_result["error"],
                            "policy_violation": policy_violation,
                            "observation_withheld": True,
                            "timestamp": datetime.now().isoformat(),
                        }
                        push(code_execution_record)
                        policy_reason = _format_observation_policy_retry_reason(policy_violation)
                        if not register_invalid_action(
                            policy_reason,
                            mode="observation_policy_after_execution",
                        ):
                            break
                        continue
                    elif not is_eval:
                        previous_code_execution_metadata = {
                            "code_exec_index": code_exec_count,
                            "earth_agent_runtime_calls": _normalize_transport_json_value(runtime_call_audit),
                            "observation_policy_violation": _normalize_transport_json_value(policy_violation),
                        }
                        code_execution_record = {
                            "type": "turn",
                            "turn": turn_idx,
                            "role": "code_execution",
                            "code": code,
                            "code_fingerprint": code_fingerprint,
                            "earth_actions": [str(event.get("label") or "") for event in current_action_events],
                            "earth_agent_runtime_calls": runtime_call_audit,
                            "stdout": _truncate_output(str(exec_result["stdout"] or ""), max_chars=2000),
                            "stderr": _truncate_output(str(exec_result["stderr"] or ""), max_chars=2000),
                            "error": exec_result["error"],
                            "policy_violation": policy_violation,
                            "observation_withheld": True,
                            "timestamp": datetime.now().isoformat(),
                        }
                        push(code_execution_record)
                        policy_reason = _format_observation_policy_retry_reason(policy_violation)
                        if not register_invalid_action(
                            policy_reason,
                            mode="observation_policy_after_execution",
                        ):
                            break
                        continue
                    else:
                        forced_final_answer = f"Task aborted: {reason}"
                        forced_terminal_feedback = _build_policy_violation_feedback(reason, details)
                        forced_final_reward = FAILURE_FINAL_REWARD
                        forced_answer_source = f"policy_violation_{reason}"
                        previous_code_execution_metadata = {
                            "code_exec_index": code_exec_count,
                            "earth_agent_runtime_calls": _normalize_transport_json_value(runtime_call_audit),
                        }
                        code_execution_record = {
                            "type": "turn",
                            "turn": turn_idx,
                            "role": "code_execution",
                            "code": code,
                            "code_fingerprint": code_fingerprint,
                            "earth_actions": [str(event.get("label") or "") for event in current_action_events],
                            "earth_agent_runtime_calls": runtime_call_audit,
                            "stdout": _truncate_output(str(exec_result["stdout"] or ""), max_chars=2000),
                            "stderr": _truncate_output(str(exec_result["stderr"] or ""), max_chars=2000),
                            "error": exec_result["error"],
                            "policy_violation": policy_violation,
                            "terminal_feedback": forced_terminal_feedback,
                            "timestamp": datetime.now().isoformat(),
                        }
                        push(code_execution_record)
                        run_logger.warning(
                            f"[Q{qid}] observation policy violation after code block #{code_exec_count}: "
                            f"{reason} details={details}"
                        )
                        turn_idx += 1
                        break

                output_text = _truncate_output(output_text_raw)  # Still truncate to avoid context overflow.
                execution_status_text = ""
                if exec_result["error"] is not None:
                    execution_status_text = _build_code_execution_status_feedback(
                        exec_result,
                        code_exec_index=code_exec_count,
                        earth_action_count=len(current_action_events),
                    )
                previous_code_execution_metadata = {
                    "code_exec_index": code_exec_count,
                    "earth_agent_runtime_calls": _normalize_transport_json_value(runtime_call_audit),
                }

                feedback_content = f"Code execution output:\n{output_text}"
                if execution_status_text:
                    feedback_content = f"{execution_status_text}\n\n{feedback_content}"
                feedback_msg = {
                    "role": "user",
                    "content": feedback_content,
                }
                messages.append(feedback_msg)
                all_messages.append(feedback_msg)

                code_execution_record = {
                    "type": "turn",
                    "turn": turn_idx,
                    "role": "code_execution",
                    "code": code,
                    "code_fingerprint": code_fingerprint,
                    "earth_actions": [str(event.get("label") or "") for event in current_action_events],
                    "earth_agent_runtime_calls": runtime_call_audit,
                    "stdout": exec_result["stdout"],
                    "stderr": exec_result["stderr"],
                    "error": exec_result["error"],
                    "timestamp": datetime.now().isoformat(),
                }
                if execution_status_text:
                    code_execution_record["execution_status_feedback"] = execution_status_text
                push(code_execution_record)

                output_preview = output_text[:80].replace("\n", " ")
                run_logger.debug(f"[Q{qid}] turn#{turn_idx} CODE_EXEC | {output_preview!r}")
                turn_idx += 1
                continue

            # Neither answer nor code block. In eval this is recoverable so a
            # shaky model gets one more chance until max_turns; training keeps
            # the terminal behavior so rollout/collection semantics stay fixed.
            missing_action_reason = (
                "Your reply contained neither a Python code block nor a standalone final answer."
            )
            if is_eval:
                if not register_invalid_action(
                    missing_action_reason,
                    mode="missing_action",
                ):
                    break
                continue

            normalized_mode = "missing_action"
            invalid_action_warning_total += 1
            invalid_action_warning_counts_by_mode[normalized_mode] = (
                invalid_action_warning_counts_by_mode.get(normalized_mode, 0) + 1
            )
            forced_final_answer = f"Task aborted: {missing_action_reason}"
            forced_terminal_feedback = _build_ordinary_failure_feedback(
                missing_action_reason
            )
            forced_answer_source = "ordinary_failure_missing_action"
            forced_final_reward = None
            run_logger.warning(
                f"[Q{qid}] missing_action terminal abort: {missing_action_reason}"
            )
            break

        if forced_terminal_feedback is None and llm_call_count >= max_turns and not final_answer_emitted:
            forced_final_answer = f"Task aborted: maximum assistant turns reached ({max_turns})."
            forced_terminal_feedback = _build_ordinary_failure_feedback(
                f"Maximum assistant turns reached ({max_turns})."
            )
            forced_answer_source = "ordinary_failure_max_turns_exhausted"

        answer_meta = extract_answer_metadata_from_messages(all_messages)
        if forced_terminal_feedback is not None:
            answer_meta = {
                "answer": forced_final_answer or "Task aborted",
                "raw_answer": forced_final_answer or "Task aborted",
                "format_ok": False,
                "source": forced_answer_source or "forced_failure",
            }
        elif not answer_meta.get("format_ok") and llm_call_count < max_turns:
            retry_prompt = _build_format_retry_message()
            retry_user_msg = {"role": "user", "content": retry_prompt}
            messages.append(retry_user_msg)
            all_messages.append(retry_user_msg)
            push({
                "type": "turn",
                "turn": turn_idx,
                "role": "format_retry",
                "content": retry_prompt,
                "timestamp": datetime.now().isoformat(),
            })
            turn_idx += 1

            api_kwargs_template = {
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": request_max_tokens,
                "timeout": FORMAT_RETRY_TIMEOUT_SECONDS,
                "extra_body": dict(request_extra_body_base),
            }
            response = await _chat_completion_with_fallback(
                model_configs,
                api_kwargs_template,
                context=f"[Q{qid}] format-retry LLM API",
                inherit_generate_args=True,
            )
            if response.choices:
                msg = response.choices[0].message
                content = _extract_assistant_text(
                    msg,
                    qid=qid,
                    turn_idx=turn_idx,
                    trim_code_tail=not is_eval,
                )
                usage = None
                if response.usage:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }
                    total_prompt_tokens += response.usage.prompt_tokens
                    total_completion_tokens += response.usage.completion_tokens

                assistant_msg = {"role": "assistant", "content": content}
                messages.append(assistant_msg)
                all_messages.append(assistant_msg)
                push({
                    "type": "turn",
                    "turn": turn_idx,
                    "role": "assistant",
                    "session_turn_num": llm_call_count + 1,
                    "content": content,
                    "usage": usage,
                    "timestamp": datetime.now().isoformat(),
                })
                turn_idx += 1
                llm_call_count += 1
                answer_meta = extract_answer_metadata_from_messages(all_messages)
                final_answer_emitted = bool(answer_meta.get("format_ok"))

        final_answer = answer_meta["answer"]
        elapsed = time.time() - t_start
        raw_correct_before_required_tool_rule = (
            bool(answer_meta.get("format_ok"))
            and check_correct(final_answer, question.get("gt_answer"))
        )
        required_tool_rule_result = _evaluate_required_tool_rule(
            question,
            episode_runtime_call_audit,
            is_eval=is_eval,
        )
        raw_correct = raw_correct_before_required_tool_rule and not bool(
            required_tool_rule_result.get("violation")
        )
        gt_dataflow_steps = extract_gt_dataflow_steps(
            str(question.get("gt_code") or ""),
            plan_tools=question.get("plan_tools"),
            toolkit=question.get("toolkit"),
            pre_computed_steps=question.get("gt_dataflow_steps"),
        )
        gt_dataflow_summary = evaluate_gt_dataflow_against_runtime(
            gt_dataflow_steps,
            episode_runtime_call_audit,
            terminal_task_success=raw_correct,
        )
        gt_dataflow_complete = gt_dataflow_summary.get("complete")
        # Dataflow does NOT gate correctness - correctness is entirely determined by the judge.
        # Dataflow progress only provides bonus reward to failed trajectories.
        gt_dataflow_gate_applied = False
        effective_correct = raw_correct
        correct = raw_correct
        final_reward = (
            float(forced_final_reward)
            if forced_final_reward is not None
            else _get_episode_final_reward(raw_correct)
        )
        invalid_action_reward_delta_candidate = _calculate_invalid_action_warning_reward_delta(
            invalid_action_warning_total
        )
        invalid_action_reward_delta = invalid_action_reward_delta_candidate if raw_correct else 0.0
        final_reward += invalid_action_reward_delta
        terminal_feedback = (
            forced_terminal_feedback
            if forced_terminal_feedback is not None
            else _build_terminal_feedback(answer_meta, question.get("gt_answer"), correct=raw_correct)
        )
        terminal_feedback += _build_required_tool_rule_feedback(required_tool_rule_result)
        if invalid_action_warning_total > 0:
            terminal_feedback += (
                "\n[INVALID_ACTION_WARNING_PENALTY]\n"
                f"Recoverable invalid-action warnings: {invalid_action_warning_total}.\n"
                f"Warning counts by mode: {dict(invalid_action_warning_counts_by_mode)}.\n"
                f"Raw penalty candidate: {invalid_action_reward_delta_candidate}.\n"
                f"Applied only to successful episodes: {bool(raw_correct)}.\n"
                f"Reward delta: {invalid_action_reward_delta}."
            )

        result_record = {
            "type": "result",
            "question_id": qid,
            "question_instance_id": question_instance_id,
            "question_instance_ordinal": question_instance_ordinal,
            "final_answer": final_answer,
            "raw_answer": answer_meta.get("raw_answer"),
            "answer_format_ok": bool(answer_meta.get("format_ok")),
            "answer_source": answer_meta.get("source"),
            "gt_answer": question.get("gt_answer"),
            "raw_correct": raw_correct,
            "raw_correct_before_required_tool_rule": raw_correct_before_required_tool_rule,
            "effective_correct": effective_correct,
            "required_tool_rule": required_tool_rule_result,
            "required_tool_rule_applied": bool(required_tool_rule_result.get("applied")),
            "required_tool_rule_satisfied": required_tool_rule_result.get("satisfied"),
            "required_tool_rule_violation": bool(required_tool_rule_result.get("violation")),
            "gt_dataflow_has_dataflow": gt_dataflow_summary.get("has_dataflow"),
            "gt_dataflow_complete": gt_dataflow_complete,
            "gt_dataflow_gate_applied": gt_dataflow_gate_applied,
            "gt_dataflow_progress_ratio": gt_dataflow_summary.get("progress_ratio"),
            "gt_dataflow_completed_count": gt_dataflow_summary.get("completed_count"),
            "gt_dataflow_total_count": gt_dataflow_summary.get("total_count"),
            "gt_dataflow_ordered_steps": gt_dataflow_summary.get("ordered_dataflow_steps"),
            "gt_dataflow_completed_steps": gt_dataflow_summary.get("completed_dataflow_steps"),
            "gt_dataflow_remaining_steps": gt_dataflow_summary.get("remaining_dataflow_steps"),
            "gt_dataflow_out_of_order_calls": gt_dataflow_summary.get("out_of_order_calls"),
            "gt_dataflow_match_trace": gt_dataflow_summary.get("match_trace"),
            "correct": correct,
            "total_turns": turn_idx,
            "code_exec_count": code_exec_count,
            "elapsed_seconds": round(elapsed, 2),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "invalid_action_warning_count": invalid_action_warning_total,
            "invalid_action_warning_counts_by_mode": dict(invalid_action_warning_counts_by_mode),
            "invalid_action_reward_delta_candidate": invalid_action_reward_delta_candidate,
            "invalid_action_reward_delta": invalid_action_reward_delta,
            "run_end": datetime.now().isoformat(),
        }
        if not LEAN_QUESTION_LOGS:
            result_record.update({
                "session_id": session_id,
                "group_id": group_id,
                "final_reward": final_reward,
                "terminal_feedback": terminal_feedback,
            })
        push(result_record)

        # Send a dummy message to flush the session and provide the final reward
        try:
            await flush_session_done(
                final_reward=final_reward,
                terminal_feedback=terminal_feedback,
                answer_format_ok=bool(answer_meta.get("format_ok")),
                final_answer=final_answer,
                answer_source=str(answer_meta.get("source") or "unknown"),
                elapsed_seconds=elapsed,
                invalid_action_reward_delta=invalid_action_reward_delta,
            )
        except Exception as e:
            fatal_error = True
            raise RuntimeError(f"session_done notification failed: {e}") from e

        run_logger.info(
            f"[Q{qid}] completed | answer={final_answer} | raw_correct={raw_correct} | "
            f"effective_correct={effective_correct} | reported_correct={correct} | "
            f"turns={turn_idx} | code_exec={code_exec_count} | elapsed={elapsed:.1f}s | "
            f"tokens=({total_prompt_tokens}in+{total_completion_tokens}out)"
        )
        result_payload = {
            "question_id": qid,
            "question_instance_id": question_instance_id,
            "question_instance_ordinal": question_instance_ordinal,
            "answer": final_answer,
            "raw_answer": answer_meta.get("raw_answer"),
            "gt_answer": question.get("gt_answer"),
            "raw_correct": raw_correct,
            "raw_correct_before_required_tool_rule": raw_correct_before_required_tool_rule,
            "effective_correct": effective_correct,
            "required_tool_rule": required_tool_rule_result,
            "required_tool_rule_applied": bool(required_tool_rule_result.get("applied")),
            "required_tool_rule_satisfied": required_tool_rule_result.get("satisfied"),
            "required_tool_rule_violation": bool(required_tool_rule_result.get("violation")),
            "gt_dataflow_complete": gt_dataflow_complete,
            "gt_dataflow_gate_applied": gt_dataflow_gate_applied,
            "gt_dataflow_progress_ratio": gt_dataflow_summary.get("progress_ratio"),
            "gt_dataflow_completed_count": gt_dataflow_summary.get("completed_count"),
            "gt_dataflow_total_count": gt_dataflow_summary.get("total_count"),
            "correct": correct,
            "answer_format_ok": bool(answer_meta.get("format_ok")),
            "answer_source": answer_meta.get("source"),
            "code_exec_count": code_exec_count,
            "elapsed_seconds": round(elapsed, 2),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "invalid_action_warning_count": invalid_action_warning_total,
            "invalid_action_warning_counts_by_mode": dict(invalid_action_warning_counts_by_mode),
            "invalid_action_reward_delta_candidate": invalid_action_reward_delta_candidate,
            "invalid_action_reward_delta": invalid_action_reward_delta,
            "tool_output_dir": str(question_output_dir),
            "fatal_error": False,
        }
        if not ROLLOUT_ONLY_MODE:
            result_payload.update({
                "session_id": session_id,
                "group_id": group_id,
                "final_reward": final_reward,
            })
        return result_payload

    except Exception as e:
        elapsed = time.time() - t_start
        tb = traceback.format_exc()
        error_text = str(e)
        terminal_feedback = _build_terminal_failure_feedback(error_text)
        error_answer_source = "context_limit_exception" if _is_context_limit_error(e) else "exception_abort"
        try:
            await flush_session_done(
                final_reward=FAILURE_FINAL_REWARD,
                terminal_feedback=terminal_feedback,
                answer_format_ok=False,
                final_answer=f"Error: {error_text}",
                answer_source=error_answer_source,
                elapsed_seconds=elapsed,
            )
        except Exception as flush_error:
            fatal_error = True
            run_logger.error(
                f"[Q{qid}] session_done flush failed after exception: "
                f"{type(flush_error).__name__}: {flush_error}"
            )
        push({
            "type": "error",
            "question_id": qid,
            "error_type": type(e).__name__,
            "error_message": error_text,
            "traceback": tb,
            "elapsed_seconds": round(elapsed, 2),
            "run_end": datetime.now().isoformat(),
        })
        run_logger.error(f"[Q{qid}] exception: {type(e).__name__}: {e}\n{tb}")
        return {
            "question_id": qid,
            "answer": f"Error: {e}",
            "raw_answer": f"Error: {e}",
            "gt_answer": question.get("gt_answer"),
            "correct": False,
            "answer_format_ok": False,
            "answer_source": error_answer_source,
            "code_exec_count": code_exec_count,
            "elapsed_seconds": round(elapsed, 2),
            "tool_output_dir": str(question_output_dir),
            "fatal_error": fatal_error,
        }
    finally:
        cleaned = False
        if CLEANUP_TOOL_OUTPUTS and question_output_dir.exists():
            shutil.rmtree(question_output_dir, ignore_errors=True)
            cleaned = True
            run_logger.info(f"[Q{qid}] cleaned tool output directory: {question_output_dir}")
        push({
            "type": "tool_output_cleanup",
            "question_id": qid,
            "tool_output_dir": str(question_output_dir),
            "cleaned": cleaned,
            "cleanup_enabled": CLEANUP_TOOL_OUTPUTS,
            "timestamp": datetime.now().isoformat(),
        })


async def main():
    """Main evaluation function."""
    global sys_prompt, model_name, run_logger

    args = parse_args()

    # Load .env early so LANGSMITH_* variables exist before LLM clients are built.
    load_env()

    # Initialize log directory.
    init_logging(batch_dir=args.batch_dir)

    run_logger.info("=" * 60)
    run_logger.info("Skills-Agent-Lite: lite progressive tool-discovery EO evaluation")
    run_logger.info("=" * 60)

    # Load system prompt and inject the turn limit so the LLM can pace itself.
    prompt_max_turns = EVAL_MAX_TURNS if args.is_eval else MAX_TURNS
    sys_prompt = build_system_prompt(max_turns=prompt_max_turns)
    run_logger.info(f"System prompt length: {len(sys_prompt)} characters")

    llm_model_configs = load_model_config(args.config)

    try:
        all_questions = load_questions(args.dataset, is_eval=args.is_eval)
        target_ids = None
        if args.question_ids_file:
            target_ids = load_question_ids_from_file(args.question_ids_file)
        elif args.question_ids:
            target_ids = expand_question_ids(args.question_ids)

        if target_ids:
            question_by_id = {str(q["question_id"]): q for q in all_questions}
            questions = []
            missing_ids = []
            for target_id in target_ids:
                question = question_by_id.get(str(target_id))
                if question is None:
                    missing_ids.append(str(target_id))
                    continue
                questions.append(question)
            if missing_ids:
                run_logger.warning(f"Requested question IDs were not found in the dataset and were skipped: {missing_ids}")
        else:
            questions = all_questions
            target_ids = [q["question_id"] for q in questions]

        questions = _attach_question_instance_ids(questions)

        run_logger.info(f"Questions to evaluate: {len(questions)} (target {len(target_ids)}, total pool {len(all_questions)})")
        run_logger.info(f"Question ID list: {[q['question_id'] for q in questions]}")

        run_start = time.time()
        results = []
        errors = []

        for i, question in enumerate(questions, 1):
            run_logger.info(f"Progress: {i}/{len(questions)} | Q{question['question_id']}")
            result = await handle_question(llm_model_configs, question, args.is_eval)
            results.append(result)
            if result.get("fatal_error"):
                raise RuntimeError(f"Fatal infrastructure error on question {question['question_id']}: {result.get('answer')}")
            if result["answer"].startswith("Error:"):
                errors.append(result["question_id"])
            await asyncio.sleep(1)

        total_elapsed = time.time() - run_start
        correct_count = sum(1 for r in results if r.get("correct"))
        raw_correct_count = sum(
            1 for r in results
            if bool(r.get("raw_correct", r.get("correct", False)))
        )
        effective_correct_count = sum(
            1 for r in results
            if bool(r.get("effective_correct", r.get("correct", False)))
        )
        total_prompt = sum(r.get("prompt_tokens", 0) for r in results)
        total_completion = sum(r.get("completion_tokens", 0) for r in results)

        # Summary statistics.
        summary = {
            "run_end": datetime.now().isoformat(),
            "model": model_name,
            "total_questions": len(questions),
            "correct_count": correct_count,
            "accuracy": round(correct_count / len(questions), 4) if questions else 0,
            "raw_correct_count": raw_correct_count,
            "raw_accuracy": round(raw_correct_count / len(questions), 4) if questions else 0,
            "effective_correct_count": effective_correct_count,
            "effective_accuracy": round(effective_correct_count / len(questions), 4) if questions else 0,
            "total_elapsed_seconds": round(total_elapsed, 2),
            "avg_elapsed_seconds": round(total_elapsed / len(questions), 2) if questions else 0,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "error_count": len(errors),
            "error_question_ids": errors,
            "results": results,
        }

        results_path = temp_dir_path / "results_summary.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=4)

        run_logger.info("=" * 60)
        run_logger.info(
            f"Evaluation completed | total {len(questions)} questions | "
            f"correct {correct_count} | accuracy {correct_count/len(questions)*100:.1f}% | "
            f"errors {len(errors)} | total elapsed {total_elapsed:.1f}s"
        )
        run_logger.info(
            f"Token usage | input {total_prompt} | output {total_completion} | total {total_prompt + total_completion}"
        )
        run_logger.info(f"Results summary: {results_path}")
        run_logger.info(f"Per-question detailed logs: {temp_dir_path / 'questions'}/")
        run_logger.info("=" * 60)

    except Exception as e:
        run_logger.error(f"Main process exception: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
