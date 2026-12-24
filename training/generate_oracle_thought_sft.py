#!/usr/bin/env python3
"""Generate SFT data by adding 32B-written Thoughts to oracle actions.

Input files are oracle observed trajectories such as:

    q3.oracle_trajectory.observed.json

Each trajectory already contains the perfect action for every turn and the real
environment observation returned after that action. This script asks a 32B
teacher to generate only the Thought text that should precede each fixed oracle
action. At turn t, the teacher sees only:

- the original task
- generated Thoughts and oracle actions from turns < t
- environment observations from turns < t
- the current fixed oracle action

It never sees future observations or future actions.

The output is a slime-compatible SFT JSONL/Parquet file with a `messages`
column matching the format produced by skills_agent/convert_rollout_to_sft.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_AGENT_DIR = REPO_ROOT / "skills_agent"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SKILLS_AGENT_DIR))

from system_prompt import build_system_prompt  # noqa: E402


OBSERVED_RE = re.compile(r"q(?P<qid>\d+)\.oracle_trajectory\.observed\.json$")
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n.*?```", re.IGNORECASE | re.DOTALL)
ANSWER_RE = re.compile(r"<Answer>\s*([A-Za-z])\s*</Answer>", re.IGNORECASE)


@dataclass
class QuestionSpec:
    question_id: str
    question_text: str
    data_dir: str
    choices: list[str]
    gt_answer: Any


@dataclass
class GeneratedTurn:
    assistant_content: str
    observation: str
    feedback_content: str
    expects_observation: bool


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required to write parquet; use --jsonl-only to skip parquet.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _format_choices(choices: Any) -> str:
    if not isinstance(choices, list) or not choices:
        return ""
    return "\n".join(f"{chr(ord('A') + idx)}.{choice}" for idx, choice in enumerate(choices))


def _select_eval_entry(entries: list[dict[str, Any]], variant: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if not entries:
        return {}, {}
    if variant == "if":
        return entries[0], entries[min(1, len(entries) - 1)]
    if variant == "first":
        return entries[0], entries[0]
    if variant.startswith("index:"):
        idx = max(0, min(len(entries) - 1, int(variant.split(":", 1)[1])))
        return entries[idx], entries[idx]

    # Match run_agent.py's default Autonomous Planning selection.
    first_type = str(entries[0].get("type") or "").strip().lower()
    selected = 1 if first_type == "instruction following" and len(entries) > 1 else 0
    return entries[selected], entries[0]


def load_question_specs(dataset_path: Path, *, variant: str) -> dict[str, QuestionSpec]:
    payload = _load_json(dataset_path)
    if isinstance(payload, list):
        iterable = [(str(item.get("question_id", idx + 1)), item) for idx, item in enumerate(payload)]
    elif isinstance(payload, dict):
        iterable = [(str(key), value) for key, value in payload.items()]
    else:
        raise ValueError(f"Unsupported dataset format: {dataset_path}")

    specs: dict[str, QuestionSpec] = {}
    for qid, info in iterable:
        if not isinstance(info, dict):
            continue
        eval_entries = info.get("evaluation")
        if not isinstance(eval_entries, list) or not eval_entries:
            continue
        selected, fallback = _select_eval_entry(eval_entries, variant)
        question_text = str(selected.get("question") or fallback.get("question") or "").strip()
        data_dir = str(selected.get("data") or fallback.get("data") or info.get("data") or "").strip()
        gt_answer = selected.get("gt_answer") or fallback.get("gt_answer")
        choices = info.get("choices") if isinstance(info.get("choices"), list) else []
        specs[qid] = QuestionSpec(
            question_id=qid,
            question_text=question_text,
            data_dir=data_dir,
            choices=[str(choice) for choice in choices],
            gt_answer=gt_answer,
        )
    return specs


def iter_observed_paths(observed_dir: Path, *, question_ids: set[str] | None = None) -> list[Path]:
    paths: list[tuple[int, Path]] = []
    for path in observed_dir.glob("q*.oracle_trajectory.observed.json"):
        match = OBSERVED_RE.fullmatch(path.name)
        if not match:
            continue
        qid = match.group("qid")
        if question_ids is not None and qid not in question_ids:
            continue
        paths.append((int(qid), path))
    return [path for _, path in sorted(paths, key=lambda item: item[0])]


def truncate_middle(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    keep_head = max_chars // 2
    keep_tail = max_chars - keep_head
    return text[:keep_head] + f"\n...[truncated {len(text) - max_chars} chars]...\n" + text[-keep_tail:]


def build_initial_messages(system_prompt: str, spec: QuestionSpec) -> list[dict[str, Any]]:
    question_text = spec.question_text
    if spec.data_dir and spec.data_dir not in question_text:
        # Keep distribution aligned with convert_rollout_to_sft.py / run_agent logs.
        question_text = f"{question_text}{spec.data_dir}"
    choices_text = _format_choices(spec.choices)
    if choices_text:
        question_text = f"{question_text}\n\n{choices_text}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question_text}"},
    ]


def normalize_action(content: Any) -> str:
    text = str(content or "").strip()
    if not text:
        return ""
    return text


def observation_to_user(turn: dict[str, Any], *, max_chars: int) -> str:
    feedback = str(turn.get("feedback_content") or "").strip()
    if not feedback:
        observation = str(turn.get("observation") or "")
        feedback = f"Code execution output:\n{observation}"
    return truncate_middle(feedback, max_chars)


def render_history_for_teacher(history: list[GeneratedTurn]) -> str:
    if not history:
        return "(No previous turns. This is the first assistant turn.)"
    blocks: list[str] = []
    for idx, item in enumerate(history, start=1):
        blocks.append(f"Turn {idx} assistant output:\n{item.assistant_content}")
        if item.expects_observation:
            blocks.append(f"Turn {idx} environment observation:\n{item.feedback_content}")
    return "\n\n---\n\n".join(blocks)


def render_full_oracle_history_for_teacher(turns: list[dict[str, Any]], *, max_chars: int) -> str:
    """Render the complete fixed trajectory for first-turn plan generation."""
    blocks: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        action = normalize_action(turn.get("content"))
        kind = str(turn.get("kind") or "assistant").strip() or "assistant"
        blocks.append(f"Turn {idx} fixed oracle action ({kind}):\n{action}")
        if bool(turn.get("expects_observation", False)):
            feedback = observation_to_user(turn, max_chars=max_chars)
            blocks.append(f"Turn {idx} environment observation:\n{feedback}")
    return "\n\n---\n\n".join(blocks) if blocks else "(No complete oracle trajectory was provided.)"


def teacher_system_prompt() -> str:
    return (
        "You are a careful CodeAct Thought writer for Earth-observation tool-use trajectories. "
        "You do not write or modify code. You only write the Thought text that should appear "
        "before a fixed oracle action."
    )


def build_teacher_user_prompt(
    *,
    spec: QuestionSpec,
    history: list[GeneratedTurn],
    current_action: str,
    turn_index: int,
    total_turns: int,
    first_turn_full_history: str = "",
) -> str:
    first_turn = turn_index == 0
    final_turn = bool(ANSWER_RE.search(current_action)) and "```" not in current_action
    if first_turn:
        required_labels = "**[Plan]** and **[Next]**"
        label_rule = (
            "Because this is the first turn, output exactly two lines after no heading: "
            "`**[Plan]**: ...` and `**[Next]**: ...`."
        )
    else:
        required_labels = "**[Diagnosis]** and **[Next]**"
        label_rule = (
            "Because this is not the first turn, output exactly two lines after no heading: "
            "`**[Diagnosis]**: ...` and `**[Next]**: ...`."
        )
    final_rule = (
        "This is the final-answer action. The Diagnosis must explicitly mention the computed result "
        "and why the answer option is ready."
        if final_turn
        else "This is an execution action. The Next line must state the exact code/tool logic in the fixed action."
    )
    choices_text = _format_choices(spec.choices)
    first_turn_full_history = str(first_turn_full_history or "").strip()
    full_history_block = ""
    history_rule = "You may use only the previous history above plus the current fixed action. Do not refer to future observations or future actions."
    if first_turn and first_turn_full_history:
        full_history_block = f"""
Complete oracle trajectory preview for first-turn planning only:
{first_turn_full_history}
"""
        history_rule = (
            "For this first planning turn only, you may use the complete oracle trajectory preview above "
            "to write a better high-level plan. Still keep the output to exactly the required Thought lines, "
            "and do not copy future code, observations, or final answers into the plan."
        )
    return f"""Write the Thought text for one fixed oracle action in a multi-turn EO CodeAct trajectory.

Original task:
Question: {spec.question_text}
Data directory: {spec.data_dir}
Choices:
{choices_text}

Available history for this generation step:
{render_history_for_teacher(history)}
{full_history_block}

Current fixed oracle action for turn {turn_index + 1}/{total_turns}:
{current_action}

Rules:
- {history_rule}
- Do not change, restate, wrap, or copy the code block / answer. The script will append the fixed action after your Thought.
- Output Thought content only. Do not output `Thought:`, `Action:`, code fences, bullet lists, JSON, or the final answer.
- Follow the same rhythm as the system prompt in skills_agent/system_prompt.py.
- Required labels: {required_labels}.
- {label_rule}
- Keep each line concise but specific. Avoid generic filler.
- {final_rule}
"""


def clean_teacher_text(text: str, *, first_turn: bool) -> str:
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^```(?:text|markdown)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = re.sub(r"^\s*\**Thought\**\s*:?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\n\s*\**Action\**\s*:.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    cleaned = CODE_BLOCK_RE.sub("", cleaned).strip()
    cleaned = ANSWER_RE.sub("", cleaned).strip()

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    compact = "\n".join(lines)
    if first_turn:
        compact = re.sub(r"(?<!\*)\[Plan\](?!\*)", "**[Plan]**", compact)
    else:
        compact = re.sub(r"(?<!\*)\[Diagnosis\](?!\*)", "**[Diagnosis]**", compact)
    compact = re.sub(r"(?<!\*)\[Next\](?!\*)", "**[Next]**", compact)
    return compact.strip()


def valid_thought(text: str, *, first_turn: bool) -> bool:
    if not text or "```" in text or "<Answer>" in text:
        return False
    if "**[Next]**" not in text:
        return False
    if first_turn:
        return "**[Plan]**" in text
    return "**[Diagnosis]**" in text


async def call_teacher(
    client: Any,
    *,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    enable_thinking: bool,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": teacher_system_prompt()},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }
    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}}
    response = await client.chat.completions.create(**kwargs)
    if not response.choices:
        return ""
    msg = response.choices[0].message
    return str(msg.content or "")


def heuristic_thought(*, current_action: str, first_turn: bool, final_turn: bool) -> str:
    """Local dry-run fallback for validating data plumbing without a teacher."""
    if first_turn:
        return (
            "**[Plan]**: Inspect the files first, then follow the oracle tool sequence to compute the needed EO evidence and answer.\n"
            "**[Next]**: Call `earth_agent.filelist` to get the directory contents and a compact filename sample."
        )
    if final_turn:
        answer = ANSWER_RE.search(current_action)
        label = answer.group(1) if answer else "the selected option"
        return (
            f"**[Diagnosis]**: The oracle computation is complete and supports option {label}.\n"
            "**[Next]**: Output the final answer."
        )
    tool_match = re.search(r"earth_agent\.(filelist|skill|doc|call)\((.*?)\)", current_action, re.DOTALL)
    if tool_match:
        action = f"earth_agent.{tool_match.group(1)}"
    else:
        action = "the next oracle code block"
    return (
        "**[Diagnosis]**: The previous observation provides the required state for the next oracle step.\n"
        f"**[Next]**: Execute {action} with the fixed oracle logic."
    )


async def generate_turn_thought(
    client: Any,
    args: argparse.Namespace,
    *,
    spec: QuestionSpec,
    history: list[GeneratedTurn],
    current_action: str,
    turn_index: int,
    total_turns: int,
    first_turn_full_history: str = "",
) -> str:
    first_turn = turn_index == 0
    final_turn = bool(ANSWER_RE.search(current_action)) and "```" not in current_action
    if args.dry_run:
        return heuristic_thought(current_action=current_action, first_turn=first_turn, final_turn=final_turn)

    prompt = build_teacher_user_prompt(
        spec=spec,
        history=history,
        current_action=current_action,
        turn_index=turn_index,
        total_turns=total_turns,
        first_turn_full_history=first_turn_full_history,
    )
    last_text = ""
    for attempt in range(1, args.max_retries + 1):
        raw = await call_teacher(
            client,
            model=args.model,
            prompt=prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            timeout=args.request_timeout,
            enable_thinking=args.enable_thinking,
        )
        last_text = clean_teacher_text(raw, first_turn=first_turn)
        if valid_thought(last_text, first_turn=first_turn):
            return last_text
        prompt += (
            "\n\nThe previous response was invalid because it did not follow the required labels "
            "or included action/code text. Try again and output only the two Thought lines."
        )
    raise RuntimeError(f"teacher failed to produce a valid Thought after {args.max_retries} retries: {last_text!r}")


def assistant_content_from_parts(thought: str, action: str) -> str:
    return f"Thought:\n{thought.strip()}\n{action.strip()}".strip()


async def generate_sample(
    client: Any,
    args: argparse.Namespace,
    *,
    observed_path: Path,
    spec: QuestionSpec,
    sample_index: int,
    system_prompt: str,
) -> dict[str, Any]:
    observed = _load_json(observed_path)
    turns = observed.get("assistant_turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"No assistant_turns in {observed_path}")

    messages = build_initial_messages(system_prompt, spec)
    history: list[GeneratedTurn] = []
    generated_turns: list[dict[str, Any]] = []
    first_turn_full_history = (
        render_full_oracle_history_for_teacher(turns, max_chars=args.truncate_observation_chars)
        if args.first_turn_full_history
        else ""
    )

    for turn_index, turn in enumerate(turns):
        action = normalize_action(turn.get("content"))
        if not action:
            raise ValueError(f"Empty oracle action in {observed_path} turn {turn_index}")
        thought = await generate_turn_thought(
            client,
            args,
            spec=spec,
            history=history,
            current_action=action,
            turn_index=turn_index,
            total_turns=len(turns),
            first_turn_full_history=first_turn_full_history if turn_index == 0 else "",
        )
        assistant_content = assistant_content_from_parts(thought, action)
        messages.append({"role": "assistant", "content": assistant_content, "step_loss_mask": 1})

        expects_observation = bool(turn.get("expects_observation", False))
        feedback_content = ""
        observation = ""
        if expects_observation:
            feedback_content = observation_to_user(turn, max_chars=args.truncate_observation_chars)
            observation = str(turn.get("observation") or "")
            messages.append({"role": "user", "content": feedback_content})

        history.append(
            GeneratedTurn(
                assistant_content=assistant_content,
                observation=observation,
                feedback_content=feedback_content,
                expects_observation=expects_observation,
            )
        )
        generated_turns.append(
            {
                "turn_index": turn_index,
                "kind": turn.get("kind"),
                "thought": thought,
                "action": action,
                "expects_observation": expects_observation,
            }
        )

    return {
        "messages": messages,
        "metadata": {
            "source_observed": str(observed_path),
            "question_id": spec.question_id,
            "sample_index": sample_index,
            "teacher_model": args.model,
            "teacher_temperature": args.temperature,
            "teacher_top_p": args.top_p,
            "gt_answer": spec.gt_answer,
            "gt_answer_letter": observed.get("gt_answer_letter"),
            "data_dir": spec.data_dir or observed.get("data_dir"),
            "plan_tools": observed.get("plan_tools"),
            "toolkit": observed.get("toolkit"),
            "assistant_turn_count": len(turns),
            "trainable_assistant_turn_count": len(turns),
            "oracle_thought_sft": True,
            "first_turn_full_history": bool(args.first_turn_full_history),
            "generated_turns": generated_turns,
        },
    }


async def generate_for_question(
    client: Any,
    args: argparse.Namespace,
    *,
    observed_path: Path,
    spec: QuestionSpec,
    system_prompt: str,
) -> list[dict[str, Any]]:
    qid = spec.question_id
    q_dir = args.output_dir / "by_question" / f"q{qid}"
    q_jsonl = q_dir / "oracle_thought_sft.jsonl"
    existing = _read_jsonl(q_jsonl) if args.resume else []
    accepted = len(existing)
    if accepted >= args.samples_per_question:
        print(f"[ORACLE-THOUGHT] q{qid}: skip existing {accepted}/{args.samples_per_question}", flush=True)
        return existing[: args.samples_per_question]

    rows = list(existing)
    next_sample_index = accepted
    attempts = 0
    max_attempts = args.max_attempts_per_question or args.samples_per_question * 3
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def one_sample(sample_index: int) -> dict[str, Any] | None:
        async with semaphore:
            try:
                return await generate_sample(
                    client,
                    args,
                    observed_path=observed_path,
                    spec=spec,
                    sample_index=sample_index,
                    system_prompt=system_prompt,
                )
            except Exception as exc:
                print(f"[ORACLE-THOUGHT][WARN] q{qid} sample={sample_index} failed: {exc}", flush=True)
                return None

    while accepted < args.samples_per_question and attempts < max_attempts:
        remaining = args.samples_per_question - accepted
        batch_size = min(max(1, args.concurrency), remaining, max_attempts - attempts)
        sample_indices = list(range(next_sample_index, next_sample_index + batch_size))
        next_sample_index += batch_size
        attempts += batch_size
        results = await asyncio.gather(*(one_sample(idx) for idx in sample_indices))
        new_rows = [row for row in results if row is not None]
        if new_rows:
            _write_jsonl(q_jsonl, new_rows, append=True)
            rows.extend(new_rows)
            accepted = len(rows)
            print(f"[ORACLE-THOUGHT] q{qid}: accepted {accepted}/{args.samples_per_question}", flush=True)

    if accepted < args.samples_per_question:
        raise RuntimeError(f"q{qid}: accepted {accepted}/{args.samples_per_question} after {attempts} attempts")
    return rows[: args.samples_per_question]


def parse_question_ids(raw: str) -> set[str] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    ids: list[str] = []
    for item in text.replace(",", " ").split():
        if "-" in item and not item.startswith("-"):
            start, end = item.split("-", 1)
            ids.extend(str(value) for value in range(int(start), int(end) + 1))
        else:
            ids.append(item)
    return set(ids)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "benchmark" / "train.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--output-parquet", type=Path, default=None)
    parser.add_argument("--jsonl-only", action="store_true")
    parser.add_argument("--question-ids", default="", help="Optional IDs/ranges, e.g. '3 14 18' or '1-10'.")
    parser.add_argument("--question-variant", default="ap", choices=["ap", "if", "first"], help="Question wording to use.")
    parser.add_argument("--samples-per-question", type=int, default=100)
    parser.add_argument("--max-attempts-per-question", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--truncate-observation-chars", type=int, default=12000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Do not call the teacher; generate heuristic Thoughts for plumbing tests.")
    parser.add_argument(
        "--first-turn-full-history",
        action="store_true",
        help="Allow the first Plan-generation turn to inspect the complete oracle action/observation trajectory.",
    )

    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:30000/v1"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "ollama"))
    parser.add_argument("--model", default=os.getenv("ORACLE_THOUGHT_TEACHER_MODEL", "qwen3-32b"))
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--enable-thinking", action="store_true")
    return parser.parse_args()


async def async_main() -> int:
    args = parse_args()
    args.observed_dir = args.observed_dir.expanduser().resolve(strict=False)
    args.dataset = args.dataset.expanduser().resolve(strict=False)
    args.output_dir = args.output_dir.expanduser().resolve(strict=False)
    args.output_jsonl = (
        args.output_jsonl.expanduser().resolve(strict=False)
        if args.output_jsonl
        else args.output_dir / "oracle_thought_sft.jsonl"
    )
    args.output_parquet = (
        args.output_parquet.expanduser().resolve(strict=False)
        if args.output_parquet
        else args.output_dir / "oracle_thought_sft.parquet"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = build_system_prompt(max_turns=args.max_turns)
    question_ids = parse_question_ids(args.question_ids)
    specs = load_question_specs(args.dataset, variant=args.question_variant)
    observed_paths = iter_observed_paths(args.observed_dir, question_ids=question_ids)
    if not observed_paths:
        raise SystemExit(f"No observed oracle trajectories found in {args.observed_dir}")

    client = None
    if not args.dry_run:
        from openai import AsyncOpenAI
        import httpx

        client = AsyncOpenAI(
            api_key=args.api_key,
            base_url=args.base_url,
            http_client=httpx.AsyncClient(proxy=None),
        )

    all_rows: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for observed_path in observed_paths:
        match = OBSERVED_RE.fullmatch(observed_path.name)
        assert match is not None
        qid = match.group("qid")
        spec = specs.get(qid)
        if spec is None:
            skipped[qid] = "missing_dataset_question"
            print(f"[ORACLE-THOUGHT][WARN] q{qid}: missing dataset spec, skipped", flush=True)
            continue
        rows = await generate_for_question(
            client,
            args,
            observed_path=observed_path,
            spec=spec,
            system_prompt=system_prompt,
        )
        all_rows.extend(rows)

    _write_jsonl(args.output_jsonl, all_rows, append=False)
    if not args.jsonl_only:
        _write_parquet(args.output_parquet, all_rows)

    summary = {
        "observed_dir": str(args.observed_dir),
        "dataset": str(args.dataset),
        "output_jsonl": str(args.output_jsonl),
        "output_parquet": None if args.jsonl_only else str(args.output_parquet),
        "samples_per_question": args.samples_per_question,
        "accepted_rows": len(all_rows),
        "question_count": len({str(row.get("metadata", {}).get("question_id")) for row in all_rows}),
        "teacher_model": args.model,
        "base_url": args.base_url,
        "dry_run": bool(args.dry_run),
        "skipped": skipped,
    }
    summary_path = args.output_dir / "oracle_thought_sft.summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
