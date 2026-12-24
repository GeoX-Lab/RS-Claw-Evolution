"""Shared judge prompt helpers for training-time and checkpoint-eval judging."""

from __future__ import annotations

import re
from typing import Any

_BOXED_SCORE_RE = re.compile(r"\\boxed\{\s*([+-]?\d+)\s*\}")


def flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            item_type = str(item.get("type", "") or "").strip().lower()
            if item_type == "text":
                parts.append(str(item.get("text", "") or ""))
            elif "text" in item:
                parts.append(str(item.get("text", "") or ""))
            elif "content" in item:
                parts.append(str(item.get("content", "") or ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if content is None:
        return ""
    return str(content)


def extract_task_and_history(messages: list[dict[str, Any]]) -> tuple[str, str]:
    non_system_messages: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "system":
            continue
        content = flatten_message_content(msg.get("content")).strip()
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


def build_episode_groundedness_prompt(
    messages: list[dict[str, Any]],
    final_response_text: str,
    final_answer: str,
    terminal_feedback: str,
    choices: Any = None,
    max_history_turns: int = 6,
    include_full_history: bool = False,
    ground_truth_code: Any = None,
) -> list[dict[str, str]]:
    if include_full_history or int(max_history_turns) <= 0:
        task_text, history_text = extract_task_and_history(messages)
        history_heading = "Full Interaction History"
    else:
        task_text, history_text = _extract_task_and_recent_history(messages, max_history_turns)
        history_heading = f"Recent Interaction (last {max_history_turns} turns)"
    choices_text = _format_choices_section(choices)
    ground_truth_code_text = _format_ground_truth_code_section(ground_truth_code)
    system = (
    "You are judging whether an agent's externally graded-correct final answer appears grounded in the trajectory.\n"
    "The answer was marked correct by an external evaluator. Your job is NOT to re-grade correctness.\n"
    "Instead, decide whether the trajectory shows real computation, tool-based evidence, or valid reasoning that supports the final answer,\n"
    "or whether the answer looks like a guess unsupported by the prior interaction.\n\n"
    "Scoring rules:\n"
    "- Output \\boxed{1} if the answer is clearly derived from tool outputs or valid reasoning. "
    "- Keep the rationale extremely concise and minimize redundant thinking. Focus only on the core logic gaps or alignments. "
    "Allow for minor numerical differences due to rounding (e.g., 0.1234 rounded to 0.123). "
    "Focus primarily on the numerical values. If the options contain metadata such as dates or text descriptions, prioritize the numerical match; "
    "even if the agent's derived date mismatches the date in the option, it should still be considered grounded as long as the calculated numbers perfectly align. "
    "Ignore other minor discrepancies in non-essential metadata unless they fundamentally break the logic.\n"
    "- Output \\boxed{-1} if the agent chose an option contradicting tool results (e.g., tool outputs 0 but agent selects 2), "
    "if the agent hallucinated non-existent values (e.g., inventing a mean value not found in the file), "
    "or if the agent's calculated result is fundamentally different from the answer but it claimed the result was 'closest' to a specific option to force a match.\n"
    "- Do not use the external correctness signal itself as evidence of grounding.\n"
    "- If a ground-truth code reference is provided, use it only to understand the expected dataflow/tool sequence; "
    "do not mark an episode grounded unless the trajectory itself contains supporting actions, outputs, or reasoning.\n"
    "- Focus on whether the answer is supported by the actual intermediate reasoning, code, or tool outputs.\n\n"
    "Output format rules (strict):\n"
    "- First write a short rationale in 1-3 sentences.\n"
    "- On the FINAL line, output exactly one boxed score token: \\boxed{1} or \\boxed{-1}.\n"
    "- Do not output more than one boxed token.\n"
    "- Do not add any text after the final boxed token.\n\n"
    "Examples:\n"
    "[Example 1]\n"
    "Rationale: The tool output 0.1234 and the agent correctly rounded it to 0.123 to match option B. Although the option mentioned the year 2021 and the agent's text said 2020, the core numerical derivation is completely sound.\n"
    "\\boxed{1}\n\n"
    "[Example 2]\n"
    "Rationale: The agent calculated 292.74 and 300.95 via tool calls, then correctly executed the computation by taking their difference to get the correct answer of 8.22.\n"
    "\\boxed{1}\n\n"
    "[Example 3]\n"
    "Rationale: The agent calculated a linear trend slope of 234.82, but selected option D (267.13) without intermediate justification, indicating a forced match or lucky guess.\n"
    "\\boxed{-1}\n\n"
    "[Example 4]\n"
    "Rationale: The agent calculated a precise result of 20 days but selected the option for 21 days. Because the final choice directly diverges from its own derived value, it is ungrounded.\n"
    "\\boxed{-1}\n"
)
    user = (
        f"## Task\n{task_text}\n\n"
        f"{choices_text}"
        f"{ground_truth_code_text}"
        f"## {history_heading}\n{history_text}\n\n"
        f"## Final Step Response\n{final_response_text}\n\n"
        f"## Final Answer\n{final_answer}\n\n"
        "Follow the format strictly: short rationale first, then exactly one final boxed score token on the last line."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _format_choices_section(choices: Any) -> str:
    if not isinstance(choices, list) or not choices:
        return ""
    lines: list[str] = []
    for idx, choice in enumerate(choices):
        if idx >= 26:
            break
        letter = chr(ord("A") + idx)
        lines.append(f"{letter}. {flatten_message_content(choice).strip()}")
    return "## Choices\n" + "\n".join(lines) + "\n\n"


def _format_ground_truth_code_section(ground_truth_code: Any) -> str:
    text = flatten_message_content(ground_truth_code).strip()
    if not text:
        return ""
    return (
        "## Ground Truth Code Reference\n"
        "Use this as a reference for the expected computation/dataflow only; judge grounding from the trajectory.\n"
        "```python\n"
        f"{text}\n"
        "```\n\n"
    )


def _extract_task_and_recent_history(
    messages: list[dict[str, Any]], max_turns: int
) -> tuple[str, str]:
    non_system: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "system":
            continue
        content = flatten_message_content(msg.get("content")).strip()
        if not content:
            continue
        non_system.append({"role": str(msg.get("role", "unknown")), "content": content})

    if not non_system:
        return "(missing task statement)", "(no recent interaction history)"

    task_text = non_system[0]["content"]
    history_messages = non_system[1:]
    if not history_messages:
        return task_text, "(no recent interaction history beyond the task statement)"

    # Each turn ≈ 2 messages (assistant + user feedback), so keep last max_turns*2 messages
    if max_turns <= 0:
        recent = history_messages
    else:
        recent = history_messages[-max_turns * 2:]
    history_text = "\n\n".join(
        f"[{msg['role'].upper()}]\n{msg['content']}"
        for msg in recent
    )
    return task_text, history_text


def parse_boxed_score(text: str) -> int | None:
    matches = _BOXED_SCORE_RE.findall(text or "")
    if not matches:
        return None
    try:
        value = int(matches[-1])
    except ValueError:
        return None
    if value in (-1, 0, 1):
        return value
    return None
