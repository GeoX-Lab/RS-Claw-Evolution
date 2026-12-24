"""
Code executor: execute LLM-generated Python code in a controlled environment.
Provides the earth_agent namespace and wraps tool_registry tool calls.
"""
from __future__ import annotations

import os
import io
import math
import re
import sys
import json
import pickle
import shutil
import tempfile
import subprocess
import importlib
import inspect
import builtins
import traceback
import signal
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from typing import Any

OPENCLAW_DIR = Path(__file__).parent.parent
SKILLS_AGENT_DIR = Path(__file__).parent
CODE_EXECUTOR_WORKER = SKILLS_AGENT_DIR / "code_executor_worker.py"
STATE_FILE_NAME = ".code_executor_state.pkl"
RUNTIME_CALL_HISTORY_FILE_NAME = ".earth_agent_successful_call_history.json"

# Agent helper toggles (default: enabled)
SANITIZE_TOOL_RETURN = os.getenv("SKILLS_AGENT_SANITIZE_TOOL_RETURN", "1").strip().lower() in {"1", "true", "yes", "on"}
REDACT_PRINT_PATHS = os.getenv("SKILLS_AGENT_REDACT_PRINT_PATHS", "1").strip().lower() in {"1", "true", "yes", "on"}

# Ensure the skills_agent directory is in sys.path for importing tool_registry.
if str(SKILLS_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(SKILLS_AGENT_DIR))

# Kit name to SKILL.md file mapping.
_KIT_SKILL_MAP = {
    "index":      "eo-index",
    "inversion":  "eo-inversion",
    "perception": "eo-perception",
    "analysis":   "eo-analysis",
    "statistics": "eo-statistics",
}

_TOOL_OUTPUT_ARG_NAMES = {"output_path", "output_paths", "output_path_list", "save_name", "save_path"}
_TOOL_CALL_RETURN_MAX_CHARS = 1000
_CODE_EXEC_SUCCESS_MESSAGE = "Code execution succeeded\n"
_TOOL_INTERNAL_STDIO_CAPTURE_DEPTH = 0
_PATHLIKE_EXTENSIONS = {
    ".tif", ".tiff", ".vrt", ".img", ".nc", ".csv", ".json", ".txt",
    ".npy", ".npz", ".shp", ".geojson", ".gpkg", ".xml", ".dat", ".bin",
}
_OBSERVATION_PATHLIKE_EXTENSIONS = set(_PATHLIKE_EXTENSIONS) | {
    ".py", ".pyc", ".pkl", ".pickle", ".log",
}
_PRINT_PATH_REDACTION_PLACEHOLDER = " "
_PATHLIKE_EXTENSION_REGEX = "|".join(
    re.escape(ext)
    for ext in sorted(_PATHLIKE_EXTENSIONS, key=len, reverse=True)
)
_OBSERVATION_PATHLIKE_EXTENSION_REGEX = "|".join(
    re.escape(ext)
    for ext in sorted(_OBSERVATION_PATHLIKE_EXTENSIONS, key=len, reverse=True)
)
_EMBEDDED_ABSOLUTE_PATH_RE = re.compile(
    rf"(?P<path>(?:[A-Za-z]:[\\/]|(?<![\w.-])/)[^\"'<>|\r\n]*?(?:{_PATHLIKE_EXTENSION_REGEX}))",
    re.IGNORECASE,
)
_OBSERVATION_PATH_RE = re.compile(
    rf"(?P<path>(?:[A-Za-z]:[\\/]|(?<![\w.-])/)"
    rf"[^\"'<>|\r\n]*?(?:{_OBSERVATION_PATHLIKE_EXTENSION_REGEX}))",
    re.IGNORECASE,
)
_WRITE_MODE_CHARS = set("wax+")
_OS_OPEN_WRITE_FLAGS = tuple(
    flag
    for flag in (
        getattr(os, "O_WRONLY", 0),
        getattr(os, "O_RDWR", 0),
        getattr(os, "O_CREAT", 0),
        getattr(os, "O_APPEND", 0),
        getattr(os, "O_TRUNC", 0),
    )
    if flag
)


class RepeatedEarthAgentCallError(RuntimeError):
    """Raised when a tool call exactly repeats a previous successful runtime call."""


def _allow_repeated_earth_calls() -> bool:
    return os.getenv("SKILLS_AGENT_ALLOW_REPEATED_EARTH_CALLS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _build_runtime_call_signature(kit: str, tool_name: str, resolved_kwargs: object) -> str:
    payload = {
        "kit": str(kit),
        "tool_name": str(tool_name),
        "resolved_kwargs": resolved_kwargs,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _load_runtime_call_history(path: Path) -> dict[str, dict[str, object]]:
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(signature): record
        for signature, record in payload.items()
        if isinstance(record, dict)
    }


def _save_runtime_call_history(path: Path, records: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _try_resolve_temp_artifact_path(value, root: Path) -> Path | None:
    if isinstance(value, (bytes, bytearray)):
        value = os.fsdecode(value)
    if isinstance(value, Path):
        raw_path = value
    elif isinstance(value, str):
        text = value.strip().strip("\"'")
        if not text:
            return None
        raw_path = Path(text)
    else:
        return None
    if not raw_path.is_absolute():
        return None
    candidate = raw_path.resolve(strict=False)
    if not _is_path_within_root(candidate, root):
        return None
    return candidate


def _collect_temp_artifact_paths(value, root: Path) -> list[Path]:
    candidate = _try_resolve_temp_artifact_path(value, root)
    if candidate is not None:
        return [candidate]

    if isinstance(value, str):
        paths: list[Path] = []
        seen: set[str] = set()
        for path_text in _extract_path_strings_from_text(value):
            candidate = _try_resolve_temp_artifact_path(path_text, root)
            if candidate is None:
                continue
            candidate_key = str(candidate)
            if candidate_key in seen:
                continue
            seen.add(candidate_key)
            paths.append(candidate)
        return paths

    if isinstance(value, (list, tuple, set)):
        paths: list[Path] = []
        for item in value:
            paths.extend(_collect_temp_artifact_paths(item, root))
        return paths

    if isinstance(value, dict):
        paths: list[Path] = []
        for item in value.values():
            paths.extend(_collect_temp_artifact_paths(item, root))
        return paths

    return []


def _summarize_temp_artifact_existence(paths: list[Path]) -> str:
    if not paths:
        return ""
    exists_flags = [path.exists() for path in paths]
    if len(paths) == 1:
        return (
            "The referenced path currently exists."
            if exists_flags[0]
            else "The referenced path does not currently exist."
        )
    if all(exists_flags):
        return "All referenced paths currently exist."
    if not any(exists_flags):
        return "None of the referenced paths currently exist."
    return "Some referenced paths currently exist, while others do not."


def _build_temp_artifact_redaction_warning() -> str:
    return (
        "Warning: absolute paths in this observation are hidden by the permission policy. "
        "Every absolute path is replaced with a blank placeholder. "
        "Reuse stored path variables for later tool calls instead of copying paths from observations."
    )


def _normalize_redaction_warning_position(text: str) -> str:
    warning = _build_temp_artifact_redaction_warning()
    if not warning:
        return text
    lines = str(text or "").splitlines(keepends=True)
    if not lines:
        return str(text or "")

    found_warning = False
    remaining_lines: list[str] = []
    for line in lines:
        if line.rstrip("\r\n") == warning:
            found_warning = True
            continue
        remaining_lines.append(line)

    if not found_warning:
        return str(text or "")
    return warning + "\n" + "".join(remaining_lines)


def _display_name_for_redacted_path(path_text: str) -> str:
    return _PRINT_PATH_REDACTION_PLACEHOLDER


def _path_should_be_hidden_in_observation(path_text: str, temp_dir: Path | None = None) -> bool:
    try:
        path = Path(_normalize_pathlike_token(path_text)).resolve(strict=False)
    except Exception:
        return False

    roots = [(OPENCLAW_DIR / "benchmark" / "data").resolve(strict=False)]
    if temp_dir is not None:
        roots.append(Path(temp_dir).resolve(strict=False))
    return any(_is_path_within_root(path, root) for root in roots)


def _redact_observation_paths(text: str, temp_dir: Path | None = None) -> tuple[str, bool]:
    if not REDACT_PRINT_PATHS:
        return str(text or ""), False

    raw_text = str(text or "")
    if not raw_text:
        return raw_text, False

    changed = False

    def _replace_observation_path(match: re.Match) -> str:
        nonlocal changed
        path_text = match.group("path")
        if not _path_should_be_hidden_in_observation(path_text, temp_dir):
            return path_text
        changed = True
        return _display_name_for_redacted_path(path_text)

    redacted = _OBSERVATION_PATH_RE.sub(
        _replace_observation_path,
        raw_text,
    )
    return redacted, changed


def _sanitize_observation_text(text: object, temp_dir: Path | None = None) -> str:
    normalized = _normalize_redaction_warning_position(str(text or ""))
    redacted, changed = _redact_observation_paths(normalized, temp_dir)
    if not changed:
        return redacted

    warning = _build_temp_artifact_redaction_warning()
    if warning and warning not in {line.rstrip("\r\n") for line in redacted.splitlines()}:
        redacted = f"{warning}\n{redacted}"
    return _normalize_redaction_warning_position(redacted)


@contextmanager
def _capture_tool_internal_stdio(stdout_buf: io.StringIO, stderr_buf: io.StringIO):
    global _TOOL_INTERNAL_STDIO_CAPTURE_DEPTH
    _TOOL_INTERNAL_STDIO_CAPTURE_DEPTH += 1
    try:
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            yield
    finally:
        _TOOL_INTERNAL_STDIO_CAPTURE_DEPTH -= 1


def _build_tool_stdio_audit(stdout_text: str, stderr_text: str) -> dict[str, object]:
    stdout_text = str(stdout_text or "")
    stderr_text = str(stderr_text or "")
    return {
        "tool_internal_stdio_captured": bool(stdout_text or stderr_text),
        "tool_internal_stdout_chars": len(stdout_text),
        "tool_internal_stdout_lines": len(stdout_text.splitlines()),
        "tool_internal_stderr_chars": len(stderr_text),
        "tool_internal_stderr_lines": len(stderr_text.splitlines()),
    }


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    ordered: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered


def _sanitize_print_string(value: str, root: Path) -> tuple[str, list[Path]]:
    text = str(value or "")
    if not text:
        return text, []

    direct_candidate = _try_resolve_temp_artifact_path(text, root)
    if direct_candidate is not None:
        return _PRINT_PATH_REDACTION_PLACEHOLDER, [direct_candidate]

    matches: list[tuple[int, int, Path]] = []
    for match in _EMBEDDED_ABSOLUTE_PATH_RE.finditer(text):
        candidate = _normalize_pathlike_token(match.group("path"))
        resolved = _try_resolve_temp_artifact_path(candidate, root)
        if resolved is None:
            continue
        matches.append((match.start("path"), match.end("path"), resolved))

    if not matches:
        return text, []

    redacted_paths = _dedupe_paths([item[2] for item in matches])
    parts: list[str] = []
    last_end = 0
    for start, end, _ in matches:
        parts.append(text[last_end:start])
        parts.append(_PRINT_PATH_REDACTION_PLACEHOLDER)
        last_end = end
    parts.append(text[last_end:])
    return "".join(parts), redacted_paths


def _collapse_print_sequence_values(values: list[object], root: Path) -> tuple[list[object], list[Path]]:
    if not REDACT_PRINT_PATHS:
        return list(values), []
    sanitized_items: list[object] = []
    redacted_paths: list[Path] = []

    for value in values:
        sanitized, paths = _sanitize_print_value(value, root)
        sanitized_items.append(sanitized)
        if paths:
            redacted_paths.extend(paths)

    return sanitized_items, _dedupe_paths(redacted_paths)


def _sanitize_print_value(value: object, root: Path) -> tuple[object, list[Path]]:
    candidate = _try_resolve_temp_artifact_path(value, root)
    if candidate is not None:
        return _PRINT_PATH_REDACTION_PLACEHOLDER, [candidate]

    if isinstance(value, str):
        return _sanitize_print_string(value, root)

    if isinstance(value, Path):
        return value, []

    if isinstance(value, list):
        sanitized_items, paths = _collapse_print_sequence_values(list(value), root)
        return sanitized_items, paths

    if isinstance(value, tuple):
        sanitized_items, paths = _collapse_print_sequence_values(list(value), root)
        return tuple(sanitized_items), paths

    if isinstance(value, set):
        sanitized_items, paths = _collapse_print_sequence_values(list(value), root)
        return set(sanitized_items), paths

    if isinstance(value, dict):
        sanitized_dict: dict[object, object] = {}
        redacted_paths: list[Path] = []
        for key, item in value.items():
            sanitized_item, paths = _sanitize_print_value(item, root)
            sanitized_dict[key] = sanitized_item
            if paths:
                redacted_paths.extend(paths)
        return sanitized_dict, _dedupe_paths(redacted_paths)

    return value, []


def _normalize_pathlike_token(value: object) -> str:
    if isinstance(value, (bytes, bytearray)):
        value = os.fsdecode(value)
    return str(value or "").strip().strip("\"'").rstrip(",;")


def _looks_like_path_string(value: object) -> bool:
    text = _normalize_pathlike_token(value)
    if not text:
        return False
    if any(sep in text for sep in ("/", "\\")) and Path(text).suffix.lower() in _PATHLIKE_EXTENSIONS:
        return True
    if Path(text).suffix.lower() in _PATHLIKE_EXTENSIONS:
        return True
    return False


def _extract_path_strings_from_text(text: str) -> list[str]:
    normalized_text = str(text or "")
    ordered: list[str] = []
    seen: set[str] = set()

    direct_candidate = _normalize_pathlike_token(normalized_text)
    if _looks_like_path_string(direct_candidate):
        ordered.append(direct_candidate)
        seen.add(direct_candidate)

    for match in _EMBEDDED_ABSOLUTE_PATH_RE.finditer(normalized_text):
        candidate = _normalize_pathlike_token(match.group("path"))
        if not candidate or candidate in seen or not _looks_like_path_string(candidate):
            continue
        seen.add(candidate)
        ordered.append(candidate)

    return ordered


def _extract_single_clean_return_path(text: str, root: Path) -> str | None:
    candidates = _extract_path_strings_from_text(text)
    resolved_paths: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = _try_resolve_temp_artifact_path(candidate, root)
        if resolved is None:
            continue
        resolved_text = str(resolved)
        if resolved_text in seen:
            continue
        seen.add(resolved_text)
        resolved_paths.append(resolved_text)
    if len(resolved_paths) != 1:
        return None
    cleaned = resolved_paths[0]
    normalized_original = _normalize_pathlike_token(text)
    if normalized_original == cleaned:
        return cleaned
    return cleaned


def _extract_path_strings_from_value(value: object) -> list[str]:
    if isinstance(value, Path):
        text = _normalize_pathlike_token(str(value))
        return [text] if _looks_like_path_string(text) else []
    if isinstance(value, str):
        return _extract_path_strings_from_text(value)
    if isinstance(value, (list, tuple, set)):
        paths: list[str] = []
        for item in value:
            paths.extend(_extract_path_strings_from_value(item))
        return paths
    if isinstance(value, dict):
        paths: list[str] = []
        for item in value.values():
            paths.extend(_extract_path_strings_from_value(item))
        return paths
    return []


def _extract_plain_input_path_strings_for_policy(value: object) -> list[str]:
    """Extract user-supplied path tokens for input-path policy checks.

    Unlike audit extraction, this intentionally ignores descriptive strings such
    as "Result saved at /abs/path.tif" as direct relative paths; those strings
    are handled by their embedded absolute paths instead.
    """
    if isinstance(value, Path):
        text = _normalize_pathlike_token(str(value))
        return [text] if _looks_like_path_string(text) else []

    if isinstance(value, str):
        text = _normalize_pathlike_token(value)
        if text and not any(ch.isspace() for ch in text) and _looks_like_path_string(text):
            return [text]
        return [
            _normalize_pathlike_token(match.group("path"))
            for match in _EMBEDDED_ABSOLUTE_PATH_RE.finditer(str(value or ""))
        ]

    if isinstance(value, (list, tuple, set)):
        paths: list[str] = []
        for item in value:
            paths.extend(_extract_plain_input_path_strings_for_policy(item))
        return paths

    if isinstance(value, dict):
        paths: list[str] = []
        for item in value.values():
            paths.extend(_extract_plain_input_path_strings_for_policy(item))
        return paths

    return []


def _is_relative_original_benchmark_input(path_text: str, temp_dir: Path) -> bool:
    raw_path = Path(_normalize_pathlike_token(path_text))
    if raw_path.is_absolute():
        return True

    # If a same relative path exists under the sandbox, it is an intermediate
    # artifact and must be referenced by the absolute path returned by the tool.
    sandbox_candidate = (temp_dir / raw_path).resolve(strict=False)
    if sandbox_candidate.exists():
        return False

    repo_candidate = (OPENCLAW_DIR / raw_path).resolve(strict=False)
    original_data_root = (OPENCLAW_DIR / "benchmark" / "data").resolve(strict=False)
    return repo_candidate.exists() and _is_path_within_root(repo_candidate, original_data_root)


def _validate_tool_input_path_policy(kwargs: dict, temp_dir: Path) -> None:
    for key, value in kwargs.items():
        if key in _TOOL_OUTPUT_ARG_NAMES:
            continue
        for path_text in _extract_plain_input_path_strings_for_policy(value):
            normalized = _normalize_pathlike_token(path_text)
            if not normalized or Path(normalized).is_absolute():
                continue
            if _is_relative_original_benchmark_input(normalized, temp_dir):
                continue
            raise ValueError(
                "Relative input paths are only allowed for existing original files under "
                f"benchmark/data. Intermediate tool outputs must be passed as the absolute "
                f"path returned by earth_agent.call(), not as a relative path: {normalized}"
            )


def _resolve_runtime_audit_paths(paths: list[str], root: Path) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        normalized = _normalize_pathlike_token(raw)
        if not normalized:
            continue
        path_obj = Path(normalized)
        if not path_obj.is_absolute():
            path_obj = (root / path_obj).resolve(strict=False)
        else:
            path_obj = path_obj.resolve(strict=False)
        path_text = str(path_obj)
        if path_text in seen:
            continue
        seen.add(path_text)
        ordered.append(path_text)
    return ordered


def _json_safe_value(value: object):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, tuple):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, list):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, set):
        return [_json_safe_value(item) for item in sorted(value, key=lambda item: str(item))]
    if isinstance(value, dict):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    return repr(value)


def _is_path_within_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _coerce_sandbox_path(path_like, root: Path) -> Path:
    if isinstance(path_like, (bytes, bytearray)):
        path_like = os.fsdecode(path_like)
    raw_path = Path(path_like)
    candidate = raw_path.resolve(strict=False) if raw_path.is_absolute() else (root / raw_path).resolve(strict=False)
    if not _is_path_within_root(candidate, root):
        raise PermissionError(
            f"Write access outside the current question output directory is forbidden: {raw_path}"
    )
    return candidate


def _coerce_sandbox_path_from_base(path_like, base_dir: Path, root: Path) -> Path:
    if isinstance(path_like, (bytes, bytearray)):
        path_like = os.fsdecode(path_like)
    raw_path = Path(path_like)
    candidate = raw_path.resolve(strict=False) if raw_path.is_absolute() else (base_dir / raw_path).resolve(strict=False)
    if not _is_path_within_root(candidate, root):
        raise PermissionError(
            f"Write access outside the current question output directory is forbidden: {raw_path}"
        )
    return candidate


def _is_os_open_write(flags: int) -> bool:
    try:
        flag_value = int(flags)
    except (TypeError, ValueError):
        return False
    return any(flag_value & mask for mask in _OS_OPEN_WRITE_FLAGS)


def _normalize_output_arg(value, temp_dir: Path, arg_name: str):
    root = temp_dir.resolve(strict=False)

    if isinstance(value, (str, Path)):
        candidate = _coerce_sandbox_path(value, root)
        return str(candidate.relative_to(root))

    if isinstance(value, list):
        return [_normalize_output_arg(item, temp_dir, arg_name) for item in value]

    if isinstance(value, tuple):
        return tuple(_normalize_output_arg(item, temp_dir, arg_name) for item in value)

    raise TypeError(
        f"Output argument '{arg_name}' must be a path string, Path, or a list/tuple of them; "
        f"got {type(value).__name__}."
    )


def _sanitize_tool_kwargs(kwargs: dict, temp_dir: Path) -> dict:
    sanitized = {}
    for key, value in kwargs.items():
        if key in _TOOL_OUTPUT_ARG_NAMES:
            sanitized[key] = _normalize_output_arg(value, temp_dir, key)
        else:
            sanitized[key] = value
    return sanitized


def _sanitize_tool_return(value, temp_dir: Path):
    """Normalize tool return payloads while preserving the original text content."""
    if not SANITIZE_TOOL_RETURN:
        return value
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, str):
        cleaned_path = _extract_single_clean_return_path(value, temp_dir.resolve(strict=False))
        if cleaned_path is not None:
            return cleaned_path
        return value

    if isinstance(value, tuple):
        return tuple(_sanitize_tool_return(item, temp_dir) for item in value)

    if isinstance(value, list):
        return [_sanitize_tool_return(item, temp_dir) for item in value]

    if isinstance(value, dict):
        return {
            key: _sanitize_tool_return(item, temp_dir)
            for key, item in value.items()
        }

    return value


def _truncate_call_return_text(text: str, max_chars: int = _TOOL_CALL_RETURN_MAX_CHARS) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    marker = f"\n\n... [tool return truncated, omitted {omitted} chars] ...\n\n"
    if len(marker) >= max_chars:
        return text[:max_chars]
    available = max_chars - len(marker)
    head = available // 2
    tail = available - head
    omitted = len(text) - head - tail
    marker = f"\n\n... [tool return truncated, omitted {omitted} chars] ...\n\n"
    available = max_chars - len(marker)
    if available < 0:
        return text[:max_chars]
    head = available // 2
    tail = available - head
    return text[:head] + marker + text[-tail:]


def _truncate_tool_call_return(value, max_chars: int = _TOOL_CALL_RETURN_MAX_CHARS):
    """Apply length limits only to earth_agent.call(...) results, not docs/skills."""
    if isinstance(value, str):
        return _truncate_call_return_text(value, max_chars=max_chars)

    if isinstance(value, tuple):
        return tuple(_truncate_tool_call_return(item, max_chars=max_chars) for item in value)

    if isinstance(value, list):
        return [_truncate_tool_call_return(item, max_chars=max_chars) for item in value]

    if isinstance(value, dict):
        return {
            key: _truncate_tool_call_return(item, max_chars=max_chars)
            for key, item in value.items()
        }

    return value


@contextmanager
def _sandbox_file_writes(temp_dir: Path):
    """Best-effort runtime guard that confines file mutations to the current question output dir."""
    root = temp_dir.resolve(strict=False)
    patches = []
    env_patches = {}

    def _patch_attr(obj, attr_name, new_value):
        original = getattr(obj, attr_name)
        setattr(obj, attr_name, new_value)
        patches.append((obj, attr_name, original))

    def _patch_env(name: str, value: str):
        if name not in env_patches:
            env_patches[name] = os.environ.get(name)
        os.environ[name] = value

    def _is_write_mode(mode: str) -> bool:
        return any(ch in mode for ch in _WRITE_MODE_CHARS)

    def _sandboxed_dir(dir_path=None) -> str:
        if dir_path is None:
            return str(root)
        return str(_coerce_sandbox_path(dir_path, root))

    def _guard_output_path(path_like):
        if isinstance(path_like, (str, Path, bytes, bytearray)):
            return str(_coerce_sandbox_path(path_like, root))
        return path_like

    def _block_external_process(*args, **kwargs):
        raise PermissionError(
            "Launching external processes is disabled inside the code sandbox."
        )

    original_print = builtins.print
    original_open = builtins.open
    redaction_warning_emitted = False

    def _emit_redaction_warning_once(*, file=None, flush: bool = False) -> None:
        nonlocal redaction_warning_emitted
        if redaction_warning_emitted:
            return
        redaction_warning_emitted = True
        warning = _build_temp_artifact_redaction_warning()
        if warning:
            original_print(warning, file=file, flush=flush)

    def guarded_print(*args, **kwargs):
        sanitized_args_list, redacted_paths = _collapse_print_sequence_values(list(args), root)
        if redacted_paths and _TOOL_INTERNAL_STDIO_CAPTURE_DEPTH <= 0:
            _emit_redaction_warning_once(
                file=kwargs.get("file"),
                flush=bool(kwargs.get("flush", False)),
            )
        sanitized_args = tuple(sanitized_args_list)
        return original_print(*sanitized_args, **kwargs)

    _patch_attr(builtins, "print", guarded_print)

    def guarded_open(file, mode="r", *args, **kwargs):
        if not isinstance(file, int) and _is_write_mode(mode):
            file = str(_coerce_sandbox_path(file, root))
        return original_open(file, mode, *args, **kwargs)

    _patch_attr(builtins, "open", guarded_open)

    original_path_open = Path.open
    original_path_write_text = Path.write_text
    original_path_write_bytes = Path.write_bytes
    original_path_touch = Path.touch
    original_path_mkdir = Path.mkdir
    original_path_unlink = Path.unlink
    original_path_rmdir = Path.rmdir
    original_path_rename = Path.rename
    original_path_replace = Path.replace
    original_path_symlink_to = getattr(Path, "symlink_to", None)
    original_path_hardlink_to = getattr(Path, "hardlink_to", None)
    original_path_link_to = getattr(Path, "link_to", None)

    def guarded_path_open(self, mode="r", *args, **kwargs):
        target = _coerce_sandbox_path(self, root) if _is_write_mode(mode) else self
        return original_path_open(target, mode, *args, **kwargs)

    def guarded_path_write_text(self, data, *args, **kwargs):
        return original_path_write_text(_coerce_sandbox_path(self, root), data, *args, **kwargs)

    def guarded_path_write_bytes(self, data, *args, **kwargs):
        return original_path_write_bytes(_coerce_sandbox_path(self, root), data, *args, **kwargs)

    def guarded_path_touch(self, *args, **kwargs):
        return original_path_touch(_coerce_sandbox_path(self, root), *args, **kwargs)

    def guarded_path_mkdir(self, *args, **kwargs):
        return original_path_mkdir(_coerce_sandbox_path(self, root), *args, **kwargs)

    def guarded_path_unlink(self, *args, **kwargs):
        return original_path_unlink(_coerce_sandbox_path(self, root), *args, **kwargs)

    def guarded_path_rmdir(self, *args, **kwargs):
        return original_path_rmdir(_coerce_sandbox_path(self, root), *args, **kwargs)

    def guarded_path_rename(self, target, *args, **kwargs):
        source = _coerce_sandbox_path(self, root)
        destination = _coerce_sandbox_path(target, root)
        return original_path_rename(source, destination, *args, **kwargs)

    def guarded_path_replace(self, target, *args, **kwargs):
        source = _coerce_sandbox_path(self, root)
        destination = _coerce_sandbox_path(target, root)
        return original_path_replace(source, destination, *args, **kwargs)

    def guarded_path_symlink_to(self, target, *args, **kwargs):
        link_path = _coerce_sandbox_path(self, root)
        _coerce_sandbox_path_from_base(target, link_path.parent, root)
        raise PermissionError("Creating symlinks is disabled inside the code sandbox.")

    def guarded_path_hardlink_to(self, target, *args, **kwargs):
        _coerce_sandbox_path(self, root)
        _coerce_sandbox_path(target, root)
        raise PermissionError("Creating hard links is disabled inside the code sandbox.")

    def guarded_path_link_to(self, target, *args, **kwargs):
        _coerce_sandbox_path(self, root)
        _coerce_sandbox_path(target, root)
        raise PermissionError("Creating hard links is disabled inside the code sandbox.")

    _patch_attr(Path, "open", guarded_path_open)
    _patch_attr(Path, "write_text", guarded_path_write_text)
    _patch_attr(Path, "write_bytes", guarded_path_write_bytes)
    _patch_attr(Path, "touch", guarded_path_touch)
    _patch_attr(Path, "mkdir", guarded_path_mkdir)
    _patch_attr(Path, "unlink", guarded_path_unlink)
    _patch_attr(Path, "rmdir", guarded_path_rmdir)
    _patch_attr(Path, "rename", guarded_path_rename)
    _patch_attr(Path, "replace", guarded_path_replace)
    if original_path_symlink_to is not None:
        _patch_attr(Path, "symlink_to", guarded_path_symlink_to)
    if original_path_hardlink_to is not None:
        _patch_attr(Path, "hardlink_to", guarded_path_hardlink_to)
    if original_path_link_to is not None:
        _patch_attr(Path, "link_to", guarded_path_link_to)

    original_os_makedirs = os.makedirs
    original_os_mkdir = os.mkdir
    original_os_open = os.open
    original_os_remove = os.remove
    original_os_unlink = os.unlink
    original_os_rmdir = os.rmdir
    original_os_rename = os.rename
    original_os_replace = os.replace
    original_os_chdir = os.chdir
    original_os_symlink = getattr(os, "symlink", None)
    original_os_link = getattr(os, "link", None)

    def guarded_os_makedirs(name, mode=0o777, exist_ok=False):
        return original_os_makedirs(str(_coerce_sandbox_path(name, root)), mode=mode, exist_ok=exist_ok)

    def guarded_os_mkdir(name, mode=0o777, *args, **kwargs):
        return original_os_mkdir(str(_coerce_sandbox_path(name, root)), mode, *args, **kwargs)

    def guarded_os_open(path, flags, mode=0o777, *args, **kwargs):
        if not isinstance(path, int) and _is_os_open_write(flags):
            path = str(_coerce_sandbox_path(path, root))
        return original_os_open(path, flags, mode, *args, **kwargs)

    def guarded_os_remove(path, *args, **kwargs):
        return original_os_remove(str(_coerce_sandbox_path(path, root)), *args, **kwargs)

    def guarded_os_unlink(path, *args, **kwargs):
        return original_os_unlink(str(_coerce_sandbox_path(path, root)), *args, **kwargs)

    def guarded_os_rmdir(path, *args, **kwargs):
        return original_os_rmdir(str(_coerce_sandbox_path(path, root)), *args, **kwargs)

    def guarded_os_rename(src, dst, *args, **kwargs):
        return original_os_rename(
            str(_coerce_sandbox_path(src, root)),
            str(_coerce_sandbox_path(dst, root)),
            *args,
            **kwargs,
        )

    def guarded_os_replace(src, dst, *args, **kwargs):
        return original_os_replace(
            str(_coerce_sandbox_path(src, root)),
            str(_coerce_sandbox_path(dst, root)),
            *args,
            **kwargs,
        )

    def guarded_os_chdir(path):
        return original_os_chdir(str(_coerce_sandbox_path(path, root)))

    def guarded_os_symlink(src, dst, *args, **kwargs):
        link_path = _coerce_sandbox_path(dst, root)
        _coerce_sandbox_path_from_base(src, link_path.parent, root)
        raise PermissionError("Creating symlinks is disabled inside the code sandbox.")

    def guarded_os_link(src, dst, *args, **kwargs):
        _coerce_sandbox_path(src, root)
        _coerce_sandbox_path(dst, root)
        raise PermissionError("Creating hard links is disabled inside the code sandbox.")

    _patch_attr(os, "makedirs", guarded_os_makedirs)
    _patch_attr(os, "mkdir", guarded_os_mkdir)
    _patch_attr(os, "open", guarded_os_open)
    _patch_attr(os, "remove", guarded_os_remove)
    _patch_attr(os, "unlink", guarded_os_unlink)
    _patch_attr(os, "rmdir", guarded_os_rmdir)
    _patch_attr(os, "rename", guarded_os_rename)
    _patch_attr(os, "replace", guarded_os_replace)
    _patch_attr(os, "chdir", guarded_os_chdir)
    if original_os_symlink is not None:
        _patch_attr(os, "symlink", guarded_os_symlink)
    if original_os_link is not None:
        _patch_attr(os, "link", guarded_os_link)

    original_shutil_copy = shutil.copy
    original_shutil_copy2 = shutil.copy2
    original_shutil_copyfile = shutil.copyfile
    original_shutil_copytree = shutil.copytree
    original_shutil_move = shutil.move
    original_shutil_rmtree = shutil.rmtree

    def guarded_shutil_copy(src, dst, *args, **kwargs):
        return original_shutil_copy(src, str(_coerce_sandbox_path(dst, root)), *args, **kwargs)

    def guarded_shutil_copy2(src, dst, *args, **kwargs):
        return original_shutil_copy2(src, str(_coerce_sandbox_path(dst, root)), *args, **kwargs)

    def guarded_shutil_copyfile(src, dst, *args, **kwargs):
        return original_shutil_copyfile(src, str(_coerce_sandbox_path(dst, root)), *args, **kwargs)

    def guarded_shutil_copytree(src, dst, *args, **kwargs):
        return original_shutil_copytree(src, str(_coerce_sandbox_path(dst, root)), *args, **kwargs)

    def guarded_shutil_move(src, dst, *args, **kwargs):
        return original_shutil_move(
            str(_coerce_sandbox_path(src, root)),
            str(_coerce_sandbox_path(dst, root)),
            *args,
            **kwargs,
        )

    def guarded_shutil_rmtree(path, *args, **kwargs):
        return original_shutil_rmtree(str(_coerce_sandbox_path(path, root)), *args, **kwargs)

    _patch_attr(shutil, "copy", guarded_shutil_copy)
    _patch_attr(shutil, "copy2", guarded_shutil_copy2)
    _patch_attr(shutil, "copyfile", guarded_shutil_copyfile)
    _patch_attr(shutil, "copytree", guarded_shutil_copytree)
    _patch_attr(shutil, "move", guarded_shutil_move)
    _patch_attr(shutil, "rmtree", guarded_shutil_rmtree)

    original_tempfile_mkstemp = tempfile.mkstemp
    original_tempfile_mkdtemp = tempfile.mkdtemp
    original_tempfile_mktemp = tempfile.mktemp
    original_tempfile_named = tempfile.NamedTemporaryFile
    original_tempfile_tempfile = tempfile.TemporaryFile
    original_tempfile_spooled = tempfile.SpooledTemporaryFile
    original_tempfile_tempdir_ctx = tempfile.TemporaryDirectory

    def guarded_tempfile_mkstemp(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_mkstemp(*args, **kwargs)

    def guarded_tempfile_mkdtemp(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_mkdtemp(*args, **kwargs)

    def guarded_tempfile_mktemp(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_mktemp(*args, **kwargs)

    def guarded_tempfile_named(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_named(*args, **kwargs)

    def guarded_tempfile_tempfile(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_tempfile(*args, **kwargs)

    def guarded_tempfile_spooled(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_spooled(*args, **kwargs)

    def guarded_tempfile_tempdir_ctx(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["dir"] = _sandboxed_dir(kwargs.get("dir"))
        return original_tempfile_tempdir_ctx(*args, **kwargs)

    _patch_attr(tempfile, "tempdir", str(root))
    _patch_attr(tempfile, "mkstemp", guarded_tempfile_mkstemp)
    _patch_attr(tempfile, "mkdtemp", guarded_tempfile_mkdtemp)
    _patch_attr(tempfile, "mktemp", guarded_tempfile_mktemp)
    _patch_attr(tempfile, "NamedTemporaryFile", guarded_tempfile_named)
    _patch_attr(tempfile, "TemporaryFile", guarded_tempfile_tempfile)
    _patch_attr(tempfile, "SpooledTemporaryFile", guarded_tempfile_spooled)
    _patch_attr(tempfile, "TemporaryDirectory", guarded_tempfile_tempdir_ctx)
    mpl_config_dir = root / ".matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    _patch_env("TMP", str(root))
    _patch_env("TEMP", str(root))
    _patch_env("TMPDIR", str(root))
    _patch_env("MPLCONFIGDIR", str(mpl_config_dir))

    for attr_name in (
        "Popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "getoutput",
        "getstatusoutput",
    ):
        if hasattr(subprocess, attr_name):
            _patch_attr(subprocess, attr_name, _block_external_process)

    for attr_name in (
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "startfile",
        "fork",
        "forkpty",
        "posix_spawn",
        "posix_spawnp",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
    ):
        if hasattr(os, attr_name):
            _patch_attr(os, attr_name, _block_external_process)

    try:
        import rasterio  # type: ignore
    except Exception:
        rasterio = None
    if rasterio is not None:
        original_rasterio_open = rasterio.open

        def guarded_rasterio_open(path, mode="r", *args, **kwargs):
            if isinstance(path, (str, Path)) and _is_write_mode(str(mode)):
                path = str(_coerce_sandbox_path(path, root))
            return original_rasterio_open(path, mode, *args, **kwargs)

        _patch_attr(rasterio, "open", guarded_rasterio_open)

    try:
        import cv2  # type: ignore
    except Exception:
        cv2 = None
    if cv2 is not None and hasattr(cv2, "imwrite"):
        original_cv2_imwrite = cv2.imwrite

        def guarded_cv2_imwrite(filename, img, *args, **kwargs):
            return original_cv2_imwrite(str(_coerce_sandbox_path(filename, root)), img, *args, **kwargs)

        _patch_attr(cv2, "imwrite", guarded_cv2_imwrite)

    try:
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.figure import Figure  # type: ignore
    except Exception:
        plt = None
        Figure = None
    if plt is not None and hasattr(plt, "savefig"):
        original_plt_savefig = plt.savefig

        def guarded_plt_savefig(fname, *args, **kwargs):
            return original_plt_savefig(_guard_output_path(fname), *args, **kwargs)

        _patch_attr(plt, "savefig", guarded_plt_savefig)
    if Figure is not None and hasattr(Figure, "savefig"):
        original_figure_savefig = Figure.savefig

        def guarded_figure_savefig(self, fname, *args, **kwargs):
            return original_figure_savefig(self, _guard_output_path(fname), *args, **kwargs)

        _patch_attr(Figure, "savefig", guarded_figure_savefig)

    try:
        from PIL import Image as PILImage  # type: ignore
    except Exception:
        PILImage = None
    if PILImage is not None and hasattr(PILImage.Image, "save"):
        original_pil_save = PILImage.Image.save

        def guarded_pil_save(self, fp, *args, **kwargs):
            return original_pil_save(self, _guard_output_path(fp), *args, **kwargs)

        _patch_attr(PILImage.Image, "save", guarded_pil_save)

    try:
        from osgeo import gdal  # type: ignore
    except Exception:
        gdal = None
    if gdal is not None and hasattr(gdal, "GetDriverByName"):
        original_gdal_get_driver = gdal.GetDriverByName

        class _GuardedGdalDriver:
            def __init__(self, driver):
                self._driver = driver

            def Create(self, filename, *args, **kwargs):
                return self._driver.Create(str(_coerce_sandbox_path(filename, root)), *args, **kwargs)

            def CreateCopy(self, filename, *args, **kwargs):
                return self._driver.CreateCopy(str(_coerce_sandbox_path(filename, root)), *args, **kwargs)

            def CreateMultiDimensional(self, filename, *args, **kwargs):
                return self._driver.CreateMultiDimensional(
                    str(_coerce_sandbox_path(filename, root)),
                    *args,
                    **kwargs,
                )

            def __getattr__(self, name):
                return getattr(self._driver, name)

        def guarded_gdal_get_driver(*args, **kwargs):
            driver = original_gdal_get_driver(*args, **kwargs)
            if driver is None:
                return None
            return _GuardedGdalDriver(driver)

        _patch_attr(gdal, "GetDriverByName", guarded_gdal_get_driver)

        def _patch_gdal_output_func(attr_name):
            if not hasattr(gdal, attr_name):
                return
            original = getattr(gdal, attr_name)

            def guarded(dest, *args, __original=original, **kwargs):
                guarded_args = [_guard_output_path(dest)]
                # Also guard the source argument (second positional) so that
                # relative paths created by guarded driver.Create resolve
                # to the same sandbox directory.
                if args:
                    guarded_args.append(_guard_output_path(args[0]))
                    guarded_args.extend(args[1:])
                return __original(*guarded_args, **kwargs)

            _patch_attr(gdal, attr_name, guarded)

        for attr_name in (
            "Translate",
            "Warp",
            "VectorTranslate",
            "BuildVRT",
            "DEMProcessing",
            "Grid",
            "Nearblack",
            "MultiDimTranslate",
        ):
            _patch_gdal_output_func(attr_name)

        # Guard gdal.Open so relative paths resolve against the sandbox root,
        # matching where guarded driver.Create / gdal.Warp write files.
        if hasattr(gdal, "Open"):
            _original_gdal_open = gdal.Open

            def _guarded_gdal_open(filename, *args, **kwargs):
                if isinstance(filename, (str, Path)):
                    p = Path(filename)
                    if not p.is_absolute():
                        candidate = (root / p).resolve(strict=False)
                        if candidate.exists():
                            filename = str(candidate)
                return _original_gdal_open(filename, *args, **kwargs)

            _patch_attr(gdal, "Open", _guarded_gdal_open)

    try:
        yield
    finally:
        for name, original in reversed(list(env_patches.items())):
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original
        for obj, attr_name, original in reversed(patches):
            setattr(obj, attr_name, original)


class EarthAgentNamespace:
    """
    Namespace object provided to LLM code.
    LLM code calls EO tools through earth_agent.call(kit, tool_name, **kwargs).
    """

    def __init__(self, temp_dir: Path):
        self._temp_dir = temp_dir
        self._runtime_call_audit: list[dict[str, object]] = []
        self._runtime_call_history_path = temp_dir / RUNTIME_CALL_HISTORY_FILE_NAME

    def call(self, kit: str, tool_name: str, **kwargs):
        """Call an EO tool function in the specified kit."""
        from tool_registry import get_tool_function
        kwargs = _sanitize_tool_kwargs(kwargs, self._temp_dir)
        resolved_kwargs = _json_safe_value(kwargs)
        runtime_signature = _build_runtime_call_signature(kit, tool_name, resolved_kwargs)
        tool_stdout_text = ""
        tool_stderr_text = ""
        input_paths = _resolve_runtime_audit_paths(
            [
                path
                for key, value in kwargs.items()
                if key not in _TOOL_OUTPUT_ARG_NAMES
                for path in _extract_path_strings_from_value(value)
            ],
            self._temp_dir,
        )
        output_arg_paths = _resolve_runtime_audit_paths(
            [
                path
                for key, value in kwargs.items()
                if key in _TOOL_OUTPUT_ARG_NAMES
                for path in _extract_path_strings_from_value(value)
            ],
            self._temp_dir,
        )
        tool_stdout_buf: io.StringIO | None = None
        tool_stderr_buf: io.StringIO | None = None
        try:
            _validate_tool_input_path_policy(kwargs, self._temp_dir)
            call_history = _load_runtime_call_history(self._runtime_call_history_path)
            previous_call = call_history.get(runtime_signature)
            repeated_call_allowed = previous_call is not None and _allow_repeated_earth_calls()
            if previous_call is not None and not repeated_call_allowed:
                audit_record = {
                    "kit": str(kit),
                    "tool_name": str(tool_name),
                    "status": "blocked_repeated_call",
                    "resolved_kwargs": resolved_kwargs,
                    "input_paths": input_paths,
                    "output_arg_paths": output_arg_paths,
                    "returned_paths": [],
                    "runtime_signature": runtime_signature,
                    "previous_call": previous_call,
                }
                self._runtime_call_audit.append(audit_record)
                previous_index = previous_call.get("call_index")
                previous_note = (
                    f" Previous successful runtime call index: {previous_index}."
                    if previous_index is not None
                    else ""
                )
                raise RepeatedEarthAgentCallError(
                    "Repeated earth_agent.call with identical runtime arguments was blocked."
                    f"{previous_note} Change output_path or another tool argument, or reuse the previous result."
                )
            fn = get_tool_function(kit, tool_name, self._temp_dir)
            # Tool-internal stdout/stderr is audit-only and must never leak into
            # the model-facing Observation stream.
            tool_stdout_buf = io.StringIO()
            tool_stderr_buf = io.StringIO()
            with _capture_tool_internal_stdio(tool_stdout_buf, tool_stderr_buf):
                result = fn(**kwargs)
            tool_stdout_text = _normalize_redaction_warning_position(tool_stdout_buf.getvalue())
            tool_stderr_text = _normalize_redaction_warning_position(tool_stderr_buf.getvalue())
            result = _sanitize_tool_return(result, self._temp_dir)
            returned_paths = _resolve_runtime_audit_paths(
                _extract_path_strings_from_value(result),
                self._temp_dir,
            )
            audit_record = {
                "kit": str(kit),
                "tool_name": str(tool_name),
                "status": "ok",
                "resolved_kwargs": resolved_kwargs,
                "input_paths": input_paths,
                "output_arg_paths": output_arg_paths,
                "returned_paths": returned_paths,
                "runtime_signature": runtime_signature,
            }
            if repeated_call_allowed:
                audit_record["repeated_call_allowed"] = True
                audit_record["previous_call"] = previous_call
            audit_record.update(_build_tool_stdio_audit(tool_stdout_text, tool_stderr_text))
            self._runtime_call_audit.append(audit_record)
            call_history[runtime_signature] = {
                "kit": str(kit),
                "tool_name": str(tool_name),
                "resolved_kwargs": resolved_kwargs,
                "input_paths": input_paths,
                "output_arg_paths": output_arg_paths,
                "returned_paths": returned_paths,
                "call_index": len(call_history) + 1,
            }
            _save_runtime_call_history(self._runtime_call_history_path, call_history)
            return result
        except Exception as exc:
            if tool_stdout_buf is not None:
                tool_stdout_text = _normalize_redaction_warning_position(tool_stdout_buf.getvalue())
            if tool_stderr_buf is not None:
                tool_stderr_text = _normalize_redaction_warning_position(tool_stderr_buf.getvalue())
            audit_record = {
                "kit": str(kit),
                "tool_name": str(tool_name),
                "status": "error",
                "resolved_kwargs": resolved_kwargs,
                "input_paths": input_paths,
                "output_arg_paths": output_arg_paths,
                "returned_paths": [],
                "runtime_signature": runtime_signature,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if isinstance(exc, RepeatedEarthAgentCallError):
                audit_record["status"] = "blocked_repeated_call"
            audit_record.update(_build_tool_stdio_audit(tool_stdout_text, tool_stderr_text))
            if not isinstance(exc, RepeatedEarthAgentCallError):
                self._runtime_call_audit.append(audit_record)
            raise

    def doc(self, kit: str, tool_name: str) -> str:
        """View detailed parameter documentation for a tool."""
        from tool_registry import get_tool_description
        return get_tool_description(kit, tool_name)

    def tools(self, kit: str) -> list:
        """List all available tool names in a kit, equivalent to read_skill."""
        from tool_registry import list_tools
        return list_tools(kit)

    def skill(self, kit: str) -> str:
        """Read the kit Skill documentation in Markdown format."""
        if kit not in _KIT_SKILL_MAP:
            valid = list(_KIT_SKILL_MAP.keys())
            return f"Error: Unknown kit '{kit}', available: {valid}"
        skill_path = SKILLS_AGENT_DIR / ".claude" / "skills" / _KIT_SKILL_MAP[kit] / "SKILL.md"
        if not skill_path.exists():
            return f"Error: Skill documentation not found: {skill_path}"
        return skill_path.read_text(encoding="utf-8")

    def filelist(self, dir_path: str) -> list:
        """Return a list of complete file paths in the specified directory."""
        path = Path(dir_path)
        if path.is_dir():
            return sorted([
                str(path / f) for f in os.listdir(path)
                if not f.startswith(".")
            ])
        # Compatibility fallback: prefix matching.
        parent = path.parent
        if parent.is_dir():
            prefix = path.name
            matched = sorted([
                str(child) for child in parent.iterdir()
                if child.is_file()
                and not child.name.startswith(".")
                and (child.name.startswith(prefix) or f"_{prefix}_" in child.name)
            ])
            if matched:
                return matched
        return []

    def pop_runtime_call_audit(self) -> list[dict[str, object]]:
        records = list(self._runtime_call_audit)
        self._runtime_call_audit.clear()
        return records


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Code execution timed out")


def create_namespace(temp_dir: Path) -> dict:
    """
    Create a reusable execution namespace.
    Variables can persist across code blocks within the same question.
    """
    ea = EarthAgentNamespace(temp_dir)
    return {
        "earth_agent": ea,
        "temp_dir": str(temp_dir),
        "os": os,
        "re": re,
        "__builtins__": __builtins__,
    }


def execute_code(code: str, temp_dir: Path, timeout: int = 120,
                 exec_globals: dict = None) -> dict:
    """
    Execute LLM-generated Python code in a controlled environment.

    Args:
        code: Python code string.
        temp_dir: Temporary output directory passed to EarthAgentNamespace.
        timeout: Timeout in seconds. Defaults to 120.
        exec_globals: Optional persistent namespace shared across code blocks.

    Returns:
        {"stdout": str, "stderr": str, "error": str|None}
    """
    if exec_globals is None:
        exec_globals = create_namespace(temp_dir)

    old_cwd = os.getcwd()
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    # Set timeout signal.
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)

    try:
        os.chdir(OPENCLAW_DIR)
        with _sandbox_file_writes(temp_dir), redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, exec_globals)
        return {
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "error": None,
        }
    except _TimeoutError as e:
        return {
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "error": f"TimeoutError: code execution exceeded {timeout} seconds",
        }
    except Exception as e:
        return {
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        }
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        os.chdir(old_cwd)

_SESSION_RESERVED_NAMES = {"earth_agent", "temp_dir", "__builtins__"}


@dataclass
class SubprocessExecutionSession:
    temp_dir: Path
    work_dir: Path
    state_path: Path


def _build_exec_globals(temp_dir: Path) -> dict:
    ea = EarthAgentNamespace(temp_dir)
    return {
        "earth_agent": ea,
        "temp_dir": str(temp_dir),
        "os": os,
        "re": re,
        "__builtins__": __builtins__,
    }


def _resolve_import_reference(module_name: str, qualname: str):
    module = importlib.import_module(module_name)
    value = module
    for part in qualname.split("."):
        value = getattr(value, part)
    return value


_SESSION_STATE_NORMALIZATION_UNSUPPORTED = object()


def _can_pickle_session_value(value: Any) -> bool:
    try:
        pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return False
    return True


def _normalize_session_value_for_pickle(
    value: Any,
    memo: dict[int, Any] | None = None,
) -> Any:
    if memo is None:
        memo = {}

    if isinstance(value, (str, bytes, bytearray, int, float, bool, type(None))):
        return value

    value_id = id(value)
    if value_id in memo:
        return memo[value_id]

    if isinstance(value, defaultdict):
        placeholder: dict[Any, Any] = {}
        memo[value_id] = placeholder
        for key, item in value.items():
            normalized_key = _normalize_session_value_for_pickle(key, memo)
            normalized_item = _normalize_session_value_for_pickle(item, memo)
            if (
                normalized_key is _SESSION_STATE_NORMALIZATION_UNSUPPORTED
                or normalized_item is _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            ):
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            try:
                placeholder[normalized_key] = normalized_item
            except Exception:
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        return placeholder

    if isinstance(value, dict):
        placeholder: dict[Any, Any] = {}
        memo[value_id] = placeholder
        for key, item in value.items():
            normalized_key = _normalize_session_value_for_pickle(key, memo)
            normalized_item = _normalize_session_value_for_pickle(item, memo)
            if (
                normalized_key is _SESSION_STATE_NORMALIZATION_UNSUPPORTED
                or normalized_item is _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            ):
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            try:
                placeholder[normalized_key] = normalized_item
            except Exception:
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        return placeholder

    if isinstance(value, list):
        placeholder: list[Any] = []
        memo[value_id] = placeholder
        for item in value:
            normalized_item = _normalize_session_value_for_pickle(item, memo)
            if normalized_item is _SESSION_STATE_NORMALIZATION_UNSUPPORTED:
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            placeholder.append(normalized_item)
        return placeholder

    if isinstance(value, tuple):
        memo[value_id] = _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        items: list[Any] = []
        for item in value:
            normalized_item = _normalize_session_value_for_pickle(item, memo)
            if normalized_item is _SESSION_STATE_NORMALIZATION_UNSUPPORTED:
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            items.append(normalized_item)
        normalized_tuple = tuple(items)
        memo[value_id] = normalized_tuple
        return normalized_tuple

    if isinstance(value, set):
        memo[value_id] = _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        items: list[Any] = []
        for item in value:
            normalized_item = _normalize_session_value_for_pickle(item, memo)
            if normalized_item is _SESSION_STATE_NORMALIZATION_UNSUPPORTED:
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            items.append(normalized_item)
        try:
            normalized_set = set(items)
        except Exception:
            memo.pop(value_id, None)
            return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        memo[value_id] = normalized_set
        return normalized_set

    if isinstance(value, frozenset):
        memo[value_id] = _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        items: list[Any] = []
        for item in value:
            normalized_item = _normalize_session_value_for_pickle(item, memo)
            if normalized_item is _SESSION_STATE_NORMALIZATION_UNSUPPORTED:
                memo.pop(value_id, None)
                return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
            items.append(normalized_item)
        try:
            normalized_frozenset = frozenset(items)
        except Exception:
            memo.pop(value_id, None)
            return _SESSION_STATE_NORMALIZATION_UNSUPPORTED
        memo[value_id] = normalized_frozenset
        return normalized_frozenset

    if _can_pickle_session_value(value):
        memo[value_id] = value
        return value

    return _SESSION_STATE_NORMALIZATION_UNSUPPORTED


def _extract_session_state(
    exec_globals: dict[str, Any]
) -> tuple[dict[str, Any], list[str], list[str]]:
    values: dict[str, Any] = {}
    modules: dict[str, str] = {}
    import_refs: dict[str, tuple[str, str]] = {}
    skipped: list[str] = []
    normalized: list[str] = []

    for name, value in exec_globals.items():
        if name in _SESSION_RESERVED_NAMES or name.startswith("__"):
            continue

        if inspect.ismodule(value):
            module_name = getattr(value, "__name__", None)
            if module_name:
                modules[name] = module_name
                continue

        module_name = getattr(value, "__module__", None)
        qualname = getattr(value, "__qualname__", None)
        if (
            isinstance(module_name, str)
            and isinstance(qualname, str)
            and module_name != "__main__"
            and "<locals>" not in qualname
        ):
            try:
                if _resolve_import_reference(module_name, qualname) is value:
                    import_refs[name] = (module_name, qualname)
                    continue
            except Exception:
                pass

        if _can_pickle_session_value(value):
            values[name] = value
            continue

        normalized_value = _normalize_session_value_for_pickle(value)
        if normalized_value is _SESSION_STATE_NORMALIZATION_UNSUPPORTED:
            skipped.append(name)
            continue
        if not _can_pickle_session_value(normalized_value):
            skipped.append(name)
            continue
        values[name] = normalized_value
        normalized.append(name)

    return {
        "values": values,
        "modules": modules,
        "import_refs": import_refs,
    }, skipped, normalized


def _load_session_state(exec_globals: dict[str, Any], state_path: Path) -> list[str]:
    if not state_path.exists():
        return []

    with state_path.open("rb") as f:
        payload = pickle.load(f)

    skipped: list[str] = []
    for name, value in payload.get("values", {}).items():
        exec_globals[name] = value

    for name, module_name in payload.get("modules", {}).items():
        try:
            exec_globals[name] = importlib.import_module(module_name)
        except Exception:
            skipped.append(name)

    for name, ref in payload.get("import_refs", {}).items():
        try:
            module_name, qualname = ref
            exec_globals[name] = _resolve_import_reference(module_name, qualname)
        except Exception:
            skipped.append(name)

    return skipped


def _save_session_state(
    state_path: Path,
    exec_globals: dict[str, Any],
) -> tuple[list[str], list[str]]:
    payload, skipped, normalized = _extract_session_state(exec_globals)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(state_path)
    return skipped, normalized


def create_namespace(temp_dir: Path) -> SubprocessExecutionSession:
    """
    Create a reusable execution session.
    By default, code runs in an isolated subprocess and serializable state is saved in the per-question output directory.
    """
    resolved_temp_dir = Path(temp_dir).expanduser().resolve(strict=False)
    resolved_temp_dir.mkdir(parents=True, exist_ok=True)
    return SubprocessExecutionSession(
        temp_dir=resolved_temp_dir,
        work_dir=OPENCLAW_DIR.resolve(strict=False),
        state_path=resolved_temp_dir / STATE_FILE_NAME,
    )


def _execute_code_legacy(code: str, temp_dir: Path, timeout: int, exec_globals: dict) -> dict:
    old_cwd = os.getcwd()
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    old_handler = None
    supports_sigalrm = hasattr(signal, "SIGALRM")

    if supports_sigalrm:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout)

    try:
        os.chdir(OPENCLAW_DIR)
        with _sandbox_file_writes(temp_dir), redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, exec_globals)
        runtime_call_audit = []
        earth_agent = exec_globals.get("earth_agent")
        if isinstance(earth_agent, EarthAgentNamespace):
            runtime_call_audit = earth_agent.pop_runtime_call_audit()
        stdout_text = _sanitize_observation_text(stdout_buf.getvalue(), temp_dir)
        if not stdout_text:
            stdout_text = _CODE_EXEC_SUCCESS_MESSAGE
        return {
            "stdout": stdout_text,
            "stderr": _sanitize_observation_text(stderr_buf.getvalue(), temp_dir),
            "error": None,
            "earth_agent_runtime_calls": runtime_call_audit,
        }
    except _TimeoutError:
        runtime_call_audit = []
        earth_agent = exec_globals.get("earth_agent")
        if isinstance(earth_agent, EarthAgentNamespace):
            runtime_call_audit = earth_agent.pop_runtime_call_audit()
        return {
            "stdout": _sanitize_observation_text(stdout_buf.getvalue(), temp_dir),
            "stderr": _sanitize_observation_text(stderr_buf.getvalue(), temp_dir),
            "error": f"TimeoutError: code execution exceeded {timeout} seconds",
            "earth_agent_runtime_calls": runtime_call_audit,
        }
    except Exception as e:
        runtime_call_audit = []
        earth_agent = exec_globals.get("earth_agent")
        if isinstance(earth_agent, EarthAgentNamespace):
            runtime_call_audit = earth_agent.pop_runtime_call_audit()
        return {
            "stdout": _sanitize_observation_text(stdout_buf.getvalue(), temp_dir),
            "stderr": _sanitize_observation_text(stderr_buf.getvalue(), temp_dir),
            "error": _sanitize_observation_text(f"{type(e).__name__}: {e}\n{traceback.format_exc()}", temp_dir),
            "earth_agent_runtime_calls": runtime_call_audit,
        }
    finally:
        if supports_sigalrm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
        os.chdir(old_cwd)


def _execute_code_subprocess(
    code: str,
    session: SubprocessExecutionSession,
    timeout: int,
) -> dict:
    cmd = [
        sys.executable,
        str(CODE_EXECUTOR_WORKER),
        "--temp-dir",
        str(session.temp_dir),
        "--state-path",
        str(session.state_path),
        "--work-dir",
        str(session.work_dir),
    ]

    try:
        completed = subprocess.run(
            cmd,
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=str(session.work_dir),
        )
    except subprocess.TimeoutExpired as e:
        return {
            "stdout": _sanitize_observation_text(e.stdout or "", session.temp_dir),
            "stderr": _sanitize_observation_text(e.stderr or "", session.temp_dir),
            "error": f"TimeoutError: code execution exceeded {timeout} seconds",
            "earth_agent_runtime_calls": [],
        }
    except Exception as e:
        return {
            "stdout": "",
            "stderr": "",
            "error": _sanitize_observation_text(f"{type(e).__name__}: {e}\n{traceback.format_exc()}", session.temp_dir),
            "earth_agent_runtime_calls": [],
        }

    stdout_text = completed.stdout or ""
    stderr_text = completed.stderr or ""

    try:
        payload = json.loads(stdout_text) if stdout_text.strip() else {}
    except json.JSONDecodeError:
        payload = {}

    if payload:
        payload.setdefault("stdout", "")
        payload.setdefault("stderr", "")
        payload.setdefault("error", None)
        payload.setdefault("earth_agent_runtime_calls", [])
        if stderr_text:
            payload["stderr"] = f"{payload['stderr']}\n{stderr_text}".strip()
        payload["stdout"] = _sanitize_observation_text(payload.get("stdout"), session.temp_dir)
        payload["stderr"] = _sanitize_observation_text(payload.get("stderr"), session.temp_dir)
        if payload.get("error") is not None:
            payload["error"] = _sanitize_observation_text(payload.get("error"), session.temp_dir)
        return payload

    return {
        "stdout": "",
        "stderr": _sanitize_observation_text(stderr_text, session.temp_dir),
        "error": (
            _sanitize_observation_text(
                "RuntimeError: code executor worker returned an invalid response.\n"
                f"exit_code={completed.returncode}\nstdout={stdout_text}\nstderr={stderr_text}",
                session.temp_dir,
            )
        ),
        "earth_agent_runtime_calls": [],
    }


def execute_code(code: str, temp_dir: Path, timeout: int = 120,
                 exec_globals: Any = None) -> dict:
    """
    Execute LLM-generated Python code in a controlled environment.
    By default, this uses an isolated subprocess so the main process does not execute model code directly.
    """
    if exec_globals is None:
        exec_globals = create_namespace(temp_dir)

    if isinstance(exec_globals, SubprocessExecutionSession):
        return _execute_code_subprocess(code, exec_globals, timeout)

    return _execute_code_legacy(code, temp_dir, timeout, exec_globals)


if __name__ == "__main__":
    # Simple smoke test.
    result = execute_code('''
tools = earth_agent.tools("statistics")
print("Statistics kit tools:", tools)
''', Path("/tmp/test_code_executor"))
    print(result)
