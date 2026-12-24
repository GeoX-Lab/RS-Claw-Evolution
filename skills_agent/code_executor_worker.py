from __future__ import annotations

import argparse
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from code_executor import (
    _CODE_EXEC_SUCCESS_MESSAGE,
    _build_exec_globals,
    _load_session_state,
    _sanitize_observation_text,
    _save_session_state,
    _sandbox_file_writes,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--temp-dir", required=True)
    parser.add_argument("--state-path", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()

    temp_dir = Path(args.temp_dir).expanduser().resolve(strict=False)
    state_path = Path(args.state_path).expanduser().resolve(strict=False)
    work_dir = Path(args.work_dir).expanduser().resolve(strict=False)
    temp_dir.mkdir(parents=True, exist_ok=True)

    code = sys.stdin.read()
    exec_globals = _build_exec_globals(temp_dir)

    skipped_on_load: list[str] = []
    if state_path.exists():
        try:
            skipped_on_load = _load_session_state(exec_globals, state_path)
        except Exception:
            skipped_on_load = ["<state_load_failed>"]

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    error_text = None
    skipped_on_save: list[str] = []
    normalized_on_save: list[str] = []
    old_cwd = os.getcwd()
    runtime_call_audit: list[dict[str, object]] = []

    try:
        os.chdir(work_dir)
        with _sandbox_file_writes(temp_dir), redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, exec_globals)
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        os.chdir(old_cwd)

    state_save_error = None
    try:
        skipped_on_save, normalized_on_save = _save_session_state(state_path, exec_globals)
    except Exception as exc:
        state_save_error = f"StateSaveError: {exc}\n{traceback.format_exc()}"
        if error_text is None:
            error_text = state_save_error

    warning_lines: list[str] = []
    if skipped_on_load:
        warning_lines.append(
            "State restore skipped names: " + ", ".join(sorted(skipped_on_load))
        )
    if normalized_on_save:
        warning_lines.append(
            "State persistence auto-normalized names: "
            + ", ".join(sorted(normalized_on_save))
        )
    if skipped_on_save:
        warning_lines.append(
            "State persistence skipped names: " + ", ".join(sorted(skipped_on_save))
        )
    if state_save_error and error_text != state_save_error:
        warning_lines.append(state_save_error)
    if warning_lines:
        existing = stderr_buf.getvalue()
        joined = "\n".join(warning_lines)
        stderr_buf = io.StringIO(f"{existing}\n{joined}".strip() + "\n")

    earth_agent = exec_globals.get("earth_agent")
    if hasattr(earth_agent, "pop_runtime_call_audit"):
        try:
            runtime_call_audit = earth_agent.pop_runtime_call_audit()
        except Exception:
            runtime_call_audit = []

    stdout_text = _sanitize_observation_text(stdout_buf.getvalue(), temp_dir)
    if error_text is None and not stdout_text:
        stdout_text = _CODE_EXEC_SUCCESS_MESSAGE

    payload = {
        "stdout": stdout_text,
        "stderr": _sanitize_observation_text(stderr_buf.getvalue(), temp_dir),
        "error": _sanitize_observation_text(error_text, temp_dir) if error_text is not None else None,
        "earth_agent_runtime_calls": runtime_call_audit,
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
