"""Base OpenAI-compatible rollout server for the RS-Claw-Evolution training loop.

``APIServerBase`` implements the transport layer that ``slime`` talks to: it accepts
chat-completion requests from the agent harness, forwards them to the SGLang router,
buffers per-turn records, and submits finished trajectories as ``Sample`` objects.
Reward computation is left to subclasses (see ``grpo_api_server.py``).
"""

import asyncio
import collections
import copy
import json
import logging
import os
import queue
import re
import threading
import time
from itertools import count
from typing import Any, Union

import httpx
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from slime.utils.processing_utils import load_tokenizer
from slime.utils.types import Sample

_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_CYAN = "\033[36m"
_RESET = "\033[0m"
logger = logging.getLogger(__name__)

_BOXED_RE = re.compile(r"\\boxed\{([-+]?\d)\}")
_HINT_RE = re.compile(r"\[HINT_START\](.*?)\[HINT_END\]", re.DOTALL)

_NON_STANDARD_BODY_KEYS = {
    "session_id",
    "session_done",
    "turn_type",
    "group_id",
    "is_eval",
    "final_reward",
    "terminal_feedback",
    "terminal_feedback_role",
    "answer_format_ok",
    "final_answer",
    "gt_answer_letter",
    "question_id",
    "total_turns",
    "code_exec_count",
    "elapsed_seconds",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "answer_source",
    "plan_tools",
}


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
            logger.warning("[RS-Claw] invalid %s=%r, fallback to %s", name, raw, default)
            value = default
    if minimum is not None and value < minimum:
        logger.warning("[RS-Claw] %s=%s is below minimum %s, clamping", name, value, minimum)
        value = minimum
    return value


def _flatten_message_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return " ".join(parts) if parts else ""
    return str(content) if content is not None else ""


def _normalize_messages_for_template(messages: list[dict]) -> list[dict]:
    out = []
    for msg in messages:
        m = dict(msg)
        if m.get("role") == "developer":
            m["role"] = "system"
        raw = m.get("content")
        if not isinstance(raw, str) and raw is not None:
            m["content"] = _flatten_message_content(raw)
        out.append(m)
    return out


def _extract_logprobs_from_chat_response(choice: dict[str, Any]) -> list[float]:
    logprobs_obj = choice.get("logprobs")
    if not isinstance(logprobs_obj, dict):
        return []
    content = logprobs_obj.get("content")
    if not isinstance(content, list):
        return []
    return [float(item.get("logprob", 0.0)) for item in content if isinstance(item, dict)]


def _build_hint_judge_messages(response_text: str, next_state_text: str, next_state_role: str = "user") -> list[dict]:
    system = (
        "You are a process reward model used for hindsight hint extraction.\n"
        "You are given:\n"
        "1) The assistant response at turn t.\n"
        "2) The next state at turn t+1, along with its **role**.\n\n"
        "## Understanding the next state's role\n"
        "- role='user': A reply from the user (follow-up, correction, new request, etc.).\n"
        "- role='tool': The return value of a tool the assistant invoked. "
        "This content was NOT available before the assistant's action — "
        "it exists BECAUSE the assistant called the tool. "
        "A successful, non-error tool output generally means the assistant's "
        "action was appropriate; do NOT treat it as information the assistant "
        "should have already known.\n\n"
        "Your goal is to decide whether the next state reveals useful hindsight information\n"
        "that could have helped improve the assistant response at turn t.\n\n"
        "Output format rules (strict):\n"
        "- You MUST include exactly one final decision token: \\boxed{1} or \\boxed{-1}.\n"
        "- If and only if decision is \\boxed{1}, provide a concise, information-dense hint in 1-3 sentences,\n"
        "  wrapped between [HINT_START] and [HINT_END].\n"
        "- If decision is \\boxed{-1}, do not provide a hint block.\n"
        "- Hint must be concrete and actionable for improving the previous response."
    )
    user = (
        f"## Assistant response (turn t)\n{response_text}\n\n"
        f"## Next state (turn t+1) [role: {next_state_role}]\n{next_state_text}\n\n"
        "Now output your decision and (if positive) the hint in the required format."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_judge_result(text: str) -> tuple[int | None, str]:
    boxed = _BOXED_RE.findall(text)
    score = int(boxed[-1]) if boxed else None
    if score not in (1, -1):
        score = None
    hint_matches = _HINT_RE.findall(text)
    hint = hint_matches[-1].strip() if hint_matches else ""
    return score, hint


def _select_best_hint(votes: list[dict[str, Any]]) -> dict[str, Any] | None:
    good = [
        v for v in votes
        if v.get("score") == 1 and isinstance(v.get("hint"), str) and len(v["hint"].strip()) > 10
    ]
    if not good:
        return None
    return max(good, key=lambda v: len(v["hint"].strip()))


def _append_hint_to_messages(messages: list[dict], hint: str) -> list[dict]:
    cloned = copy.deepcopy(messages)
    if not cloned:
        return [{"role": "user", "content": f"[user's hint / instruction]\n{hint}"}]

    target_idx = None
    for i in range(len(cloned) - 1, -1, -1):
        if cloned[i].get("role") == "user":
            target_idx = i
            break
    if target_idx is None:
        target_idx = len(cloned) - 1

    content = _flatten_message_content(cloned[target_idx].get("content"))
    suffix = f"\n\n[user's hint / instruction]\n{hint.strip()}"
    cloned[target_idx]["content"] = (content + suffix).strip()
    return cloned


def _build_prm_eval_prompt(response_text: str, next_state_text: str, next_state_role: str = "user") -> list[dict]:
    system = (
        "You are a process reward model (PRM) evaluating an AI assistant.\n"
        "You will see the assistant's output and the subsequent next state.\n"
        "Your task: decide whether the assistant's output **successfully fulfilled** the user's intent "
        "at that step, using the next state as evidence.\n\n"
        "## Understanding the next state's role\n"
        "- role='user': A reply from the user.\n"
        "- role='tool': The return value of a tool the assistant invoked. "
        "This content was NOT available before the assistant's action — "
        "it exists BECAUSE the assistant called the tool. "
        "A successful, non-error tool output means the assistant's action worked correctly "
        "and should be scored positively.\n\n"
        "## Scoring rules\n"
        "- \\boxed{1} (good): The next state shows the task progressed as expected — "
        "e.g. the user moves on, says thanks, the environment confirms success, "
        "or a tool returns a successful, non-error result.\n"
        "- \\boxed{-1} (bad): The next state signals the assistant's output was wrong, "
        "incomplete, or unwanted. **Key negative signals include:**\n"
        "  * The user asks the assistant to **redo, retry, or repeat** the same action "
        "(\"do it again\", \"try again\", \"one more time\").\n"
        "  * The user requests a **correction or modification** to what the assistant just did "
        "(\"change X to Y\", \"no, I meant …\", \"not that, …\", \"please fix …\").\n"
        "  * The user **rephrases or restates** the same request, implying the assistant "
        "did not understand or execute it correctly.\n"
        "  * The environment returns an **error, failure, or unexpected result** caused "
        "by the assistant's action.\n"
        "- \\boxed{0} (neutral): The next state is ambiguous — e.g. the user gives an "
        "unrelated follow-up that neither confirms nor denies success, or there is "
        "insufficient information to judge.\n\n"
        "## Important\n"
        "A change request IS negative feedback — it means the previous output did not "
        "meet the user's need. Do NOT treat it as a neutral new instruction.\n\n"
        "Think step-by-step, then give your final score inside \\boxed{}."
    )
    user = (
        f"## Assistant output\n{response_text}\n\n"
        f"## Next state [role: {next_state_role}]\n{next_state_text}\n\n"
        "First, classify the next state: is it (a) positive progression, "
        "(b) a correction / redo / change request, or (c) ambiguous? "
        "Then assign \\boxed{1}, \\boxed{-1}, or \\boxed{0}."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_prm_eval_score(text: str) -> int | None:
    matches = _BOXED_RE.findall(text)
    if not matches:
        return None
    val = int(matches[-1])
    if val in (1, -1, 0):
        return val
    return None


def _prm_eval_majority_vote(scores: list[int | None]) -> float:
    valid = [s for s in scores if s is not None]
    if not valid:
        return 0.0
    counter = collections.Counter(valid)
    top = counter.most_common(1)[0]
    if list(counter.values()).count(top[1]) > 1:
        return 0.0
    return float(top[0])


async def reward_func(args, sample_or_samples, **kwargs):
    if isinstance(sample_or_samples, list):
        return [{"score": s.reward.get("score", 0.0) if isinstance(s.reward, dict) else 0.0} for s in sample_or_samples]
    s = sample_or_samples
    return {"score": s.reward.get("score", 0.0) if isinstance(s.reward, dict) else 0.0}


async def generate(args, sample: Sample, sampling_params, evaluation: bool = False) -> Sample:
    tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    messages = sample.prompt if isinstance(sample.prompt, list) else [{"role": "user", "content": str(sample.prompt)}]
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    payload = {
        "input_ids": input_ids,
        "sampling_params": sampling_params,
        "return_logprob": True,
    }
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    async with httpx.AsyncClient(timeout=None) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        output = response.json()
    text = output.get("text", "")
    meta = output.get("meta_info", {})
    pairs = meta.get("output_token_logprobs", [])
    if isinstance(pairs, list) and pairs:
        token_ids = [int(p[1]) for p in pairs if isinstance(p, (list, tuple)) and len(p) >= 2]
        logprobs = [float(p[0]) for p in pairs if isinstance(p, (list, tuple)) and len(p) >= 2]
    else:
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        logprobs = [0.0] * len(token_ids)
    sample.tokens = input_ids + token_ids
    sample.response = text
    sample.response_length = len(token_ids)
    sample.rollout_log_probs = logprobs
    sample.loss_mask = [1] * len(token_ids)
    sample.status = Sample.Status.COMPLETED
    return sample


class APIServerBase:
    """OpenAI-compatible rollout server used as the base class of the reward server.

    It owns the HTTP surface (chat-completion requests, streaming, sample submission to
    ``slime``) and the shared helpers (tokenizer handling, prompt truncation, hint
    injection). The task-specific reward logic lives in ``grpo_api_server.py``.
    """

    def __init__(self, args, output_queue: queue.Queue, submission_enabled: threading.Event):
        self.args = args
        self.output_queue = output_queue
        self.submission_enabled = submission_enabled
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.sglang_chat_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/v1/chat/completions"
        self.sglang_health_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/health"
        self.expected_api_key = os.getenv("SGLANG_API_KEY", "")
        self.host = os.getenv("HOST", "0.0.0.0")
        self.port = int(os.getenv("PORT", "30000"))
        self.served_model_name = os.getenv("SERVED_MODEL_NAME", "qwen3-4b")

        self._index_counter = count(0)
        self._group_counter = count(0)
        self._turn_counts: dict[str, int] = {}
        self._pending_turn_data: dict[str, dict[int, dict]] = {}
        self._prm_tasks: dict[str, dict[int, asyncio.Task]] = {}
        self._pending_records: dict[str, dict[str, Any]] = {}
        self._record_lock = threading.Lock()

        self._prm_enabled = getattr(args, "prm_enable", False)
        self._prm_m = int(os.getenv("PRM_M", getattr(args, "prm_m", 3)))
        self._prm_temperature = float(getattr(args, "prm_temperature", 0.6))
        self._prm_max_tokens = int(getattr(args, "prm_max_new_tokens", 4096))
        self._teacher_lp_max_concurrency = int(os.getenv("OPENCLAW_TEACHER_LP_MAX_CONCURRENCY", "3"))
        self._teacher_lp_semaphore = asyncio.Semaphore(max(1, self._teacher_lp_max_concurrency))
        self.distill_topk = int(getattr(args, "distill_topk", 0))
        self._use_topk_distillation = self.distill_topk > 0
        prm_ip = getattr(args, "prm_router_ip", None)
        prm_port = getattr(args, "prm_router_port", None)
        self._prm_url = f"http://{prm_ip}:{prm_port}/generate" if prm_ip and prm_port else ""
        self._prm_tokenizer = None
        if self._prm_enabled:
            prm_path = getattr(args, "prm_model_path", None) or args.hf_checkpoint
            self._prm_tokenizer = load_tokenizer(prm_path, trust_remote_code=True)
            logger.info("[RS-Claw] PRM enabled: url=%s m=%d", self._prm_url, self._prm_m)

        self._record_file = os.getenv("OPENCLAW_RECORD_FILE", "") if os.getenv("OPENCLAW_RECORD_ENABLED", "0") == "1" else ""
        if self._record_file:
            os.makedirs(os.path.dirname(self._record_file), exist_ok=True)
            open(self._record_file, "w").close()
            logger.info("[RS-Claw] record file initialized (cleared): %s", self._record_file)

        self._prm_record_file = os.getenv("OPENCLAW_PRM_RECORD_FILE", "")
        if not self._prm_record_file and self._record_file and self._prm_enabled:
            base, ext = os.path.splitext(self._record_file)
            self._prm_record_file = f"{base}_prm{ext}"
        if self._prm_record_file:
            os.makedirs(os.path.dirname(self._prm_record_file), exist_ok=True)
            open(self._prm_record_file, "w").close()
            logger.info("[RS-Claw] PRM record file initialized (cleared): %s", self._prm_record_file)

        self._eval_mode = os.getenv("OPENCLAW_EVAL_MODE", "0") == "1"
        self._eval_scores: list[float] = []
        self._eval_scores_lock = threading.Lock()
        if self._eval_mode:
            logger.info("[RS-Claw] eval mode enabled: will compute RL-style PRM scores")

        self._chat_context_limit = self._get_chat_context_limit()
        self._chat_prompt_reserve_tokens = max(
            1,
            int(_get_env_float("OPENCLAW_CHAT_PROMPT_RESERVE_TOKENS", 1.0, minimum=1.0)),
        )
        self._chat_context_safety_margin_tokens = max(
            0,
            int(_get_env_float("OPENCLAW_CHAT_CONTEXT_SAFETY_MARGIN_TOKENS", 128.0, minimum=0.0)),
        )
        self._upstream_request_timeout_seconds = _get_env_float(
            "OPENCLAW_UPSTREAM_REQUEST_TIMEOUT_SECONDS",
            900.0,
            minimum=1.0,
        )
        self._prm_context_limit = self._get_prm_context_limit()
        self._prm_prompt_reserve_tokens = max(
            1,
            int(_get_env_float("OPENCLAW_PRM_PROMPT_RESERVE_TOKENS", 32.0, minimum=1.0)),
        )
        self._prm_prompt_head_keep_tokens = max(
            1,
            int(_get_env_float("OPENCLAW_PRM_PROMPT_HEAD_KEEP_TOKENS", 2048.0, minimum=1.0)),
        )
        logger.info(
            "[RS-Claw] chat context protection: context_limit=%s prompt_reserve_tokens=%d safety_margin_tokens=%d",
            self._chat_context_limit,
            self._chat_prompt_reserve_tokens,
            self._chat_context_safety_margin_tokens,
        )
        logger.info(
            "[RS-Claw] upstream request timeout: %.1fs",
            self._upstream_request_timeout_seconds,
        )
        logger.info(
            "[RS-Claw] PRM context protection: context_limit=%s prompt_reserve_tokens=%d head_keep_tokens=%d",
            self._prm_context_limit,
            self._prm_prompt_reserve_tokens,
            self._prm_prompt_head_keep_tokens,
        )

        self._wait_for_submission_resume = _get_env_bool("OPENCLAW_WAIT_FOR_SUBMISSION_RESUME", True)
        self._submission_resume_wait_timeout_seconds = _get_env_float(
            "OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_TIMEOUT_SECONDS",
            600.0,
            minimum=0.0,
        )
        self._submission_resume_wait_poll_seconds = _get_env_float(
            "OPENCLAW_WAIT_FOR_SUBMISSION_RESUME_POLL_SECONDS",
            0.25,
            minimum=0.05,
        )
        logger.info(
            "[RS-Claw] submission pause policy: wait=%s timeout=%.2fs poll=%.2fs",
            self._wait_for_submission_resume,
            self._submission_resume_wait_timeout_seconds,
            self._submission_resume_wait_poll_seconds,
        )

        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.app = self._build_app()

    def _get_chat_context_limit(self) -> int | None:
        for attr in (
            "sglang_context_length",
            "rollout_max_context_len",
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

        model_max_length = getattr(self.tokenizer, "model_max_length", None)
        try:
            if model_max_length is not None:
                ivalue = int(model_max_length)
                if 0 < ivalue < 1_000_000:
                    return ivalue
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _coerce_positive_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            ivalue = int(value)
        except (TypeError, ValueError):
            return None
        return ivalue if ivalue > 0 else None

    def _get_request_chat_context_limit(self, *, is_eval: bool) -> int | None:
        preferred_attr = "eval_max_context_len" if is_eval else "rollout_max_context_len"
        preferred_limit = self._coerce_positive_int(getattr(self.args, preferred_attr, None))

        hard_limit = None
        for attr in (
            "sglang_context_length",
            "context_length",
            "max_seq_len",
            "seq_length",
            "max_position_embeddings",
        ):
            hard_limit = self._coerce_positive_int(getattr(self.args, attr, None))
            if hard_limit is not None:
                break

        if preferred_limit is not None and hard_limit is not None:
            return min(preferred_limit, hard_limit)
        if preferred_limit is not None:
            return preferred_limit
        if hard_limit is not None:
            return hard_limit
        return self._chat_context_limit

    def _get_prm_context_limit(self) -> int | None:
        for env_name in ("OPENCLAW_PRM_CONTEXT_LENGTH", "OPENCLAW_PRM_CONTEXT_LIMIT"):
            raw = os.getenv(env_name)
            if raw is None or not raw.strip():
                continue
            try:
                value = int(raw)
            except ValueError:
                logger.warning("[RS-Claw] invalid %s=%r, ignored", env_name, raw)
                continue
            if value > 0:
                return value

        for attr in (
            "prm_context_length",
            "sglang_context_length",
            "rollout_max_context_len",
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

        if self._prm_tokenizer is not None:
            model_max_length = getattr(self._prm_tokenizer, "model_max_length", None)
            try:
                if model_max_length is not None:
                    ivalue = int(model_max_length)
                    if 0 < ivalue < 1_000_000:
                        return ivalue
            except (TypeError, ValueError):
                pass
        return self._chat_context_limit

    def _tokenize_chat_prompt(self, messages: list[dict[str, Any]], tools: Any) -> tuple[list[dict[str, Any]], list[int]]:
        norm_msgs = _normalize_messages_for_template(messages)
        prompt_ids = self.tokenizer.apply_chat_template(
            norm_msgs,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]
        return norm_msgs, [int(token_id) for token_id in prompt_ids]

    def _truncate_last_message_to_budget(
        self,
        prefix_messages: list[dict[str, Any]],
        message: dict[str, Any],
        tools: Any,
        prompt_budget: int,
    ) -> tuple[list[dict[str, Any]], list[int]] | None:
        content = _flatten_message_content(message.get("content"))
        content_ids = self.tokenizer(content, add_special_tokens=False)["input_ids"]
        if not content_ids:
            return None

        keep_tail = str(message.get("role")) != "system"
        low = 1
        high = len(content_ids)
        best: tuple[list[dict[str, Any]], list[int]] | None = None

        while low <= high:
            mid = (low + high) // 2
            selected_ids = content_ids[-mid:] if keep_tail else content_ids[:mid]
            truncated_content = self.tokenizer.decode(
                selected_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            candidate_message = dict(message)
            candidate_message["content"] = truncated_content
            candidate_messages = prefix_messages + [candidate_message]
            norm_candidate, candidate_prompt_ids = self._tokenize_chat_prompt(candidate_messages, tools)
            if len(candidate_prompt_ids) <= prompt_budget:
                best = (norm_candidate, candidate_prompt_ids)
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _fit_text_prompt_to_context(
        self,
        prompt_text: str,
        tokenizer,
        context_limit: int | None,
        reserve_tokens: int,
        head_keep_tokens: int,
        *,
        label: str,
    ) -> tuple[str, dict[str, Any]]:
        if tokenizer is None or context_limit is None:
            return prompt_text, {"truncated": False, "context_limit": context_limit}

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids)
        original_len = len(prompt_ids)
        budget = max(1, int(context_limit) - int(reserve_tokens))
        if original_len <= budget:
            return prompt_text, {
                "truncated": False,
                "context_limit": int(context_limit),
                "original_prompt_tokens": original_len,
                "final_prompt_tokens": original_len,
                "prompt_budget": budget,
            }

        if budget <= 1:
            raise HTTPException(
                status_code=400,
                detail=f"{label} prompt budget is too small after reserve ({budget} tokens).",
            )

        head_keep = min(max(1, int(head_keep_tokens)), budget - 1)
        tail_keep = max(1, budget - head_keep)
        if head_keep + tail_keep > budget:
            tail_keep = max(1, budget - head_keep)
        if head_keep + tail_keep > original_len:
            head_keep = min(head_keep, original_len)
            tail_keep = max(0, original_len - head_keep)

        kept_ids = prompt_ids[:head_keep]
        if tail_keep > 0:
            kept_ids += prompt_ids[-tail_keep:]

        truncated_text = tokenizer.decode(
            kept_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        info = {
            "truncated": True,
            "context_limit": int(context_limit),
            "original_prompt_tokens": original_len,
            "final_prompt_tokens": len(kept_ids),
            "prompt_budget": budget,
            "head_keep_tokens": head_keep,
            "tail_keep_tokens": tail_keep,
            "strategy": "keep_head_and_tail",
            "label": label,
        }
        logger.warning(
            "[RS-Claw] truncated %s prompt (%d -> %d tokens, budget=%d, head=%d, tail=%d, context_limit=%d)",
            label,
            original_len,
            len(kept_ids),
            budget,
            head_keep,
            tail_keep,
            context_limit,
        )
        return truncated_text, info

    def _prepare_text_generation_request(
        self,
        prompt_text: str,
        tokenizer,
        context_limit: int | None,
        reserve_tokens: int,
        head_keep_tokens: int,
        requested_max_new_tokens: int,
        *,
        label: str,
    ) -> tuple[str, dict[str, Any], int]:
        requested_max_new_tokens = max(0, int(requested_max_new_tokens))
        effective_reserve_tokens = max(int(reserve_tokens), requested_max_new_tokens)
        prompt_text, prompt_info = self._fit_text_prompt_to_context(
            prompt_text,
            tokenizer,
            context_limit,
            effective_reserve_tokens,
            head_keep_tokens,
            label=label,
        )

        effective_max_new_tokens = requested_max_new_tokens
        final_prompt_tokens = prompt_info.get("final_prompt_tokens")
        if final_prompt_tokens is None and tokenizer is not None:
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            final_prompt_tokens = len(prompt_ids) if isinstance(prompt_ids, list) else len(list(prompt_ids))

        if context_limit is not None and final_prompt_tokens is not None:
            remaining_budget = max(0, int(context_limit) - int(final_prompt_tokens))
            effective_max_new_tokens = min(requested_max_new_tokens, remaining_budget)
            if effective_max_new_tokens < requested_max_new_tokens:
                logger.warning(
                    "[RS-Claw] reduced %s max_new_tokens (%d -> %d) to fit context_limit=%d "
                    "with prompt_tokens=%d",
                    label,
                    requested_max_new_tokens,
                    effective_max_new_tokens,
                    context_limit,
                    final_prompt_tokens,
                )

        prompt_info = dict(prompt_info)
        prompt_info["requested_max_new_tokens"] = requested_max_new_tokens
        prompt_info["effective_max_new_tokens"] = effective_max_new_tokens
        prompt_info["effective_reserve_tokens"] = effective_reserve_tokens
        return prompt_text, prompt_info, effective_max_new_tokens

    def _truncate_messages_to_chat_context(
        self,
        messages: list[dict[str, Any]],
        tools: Any,
        *,
        session_id: str,
        turn_type: str,
        is_eval: bool = False,
        requested_completion_tokens: int = 0,
    ) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
        norm_msgs, prompt_ids = self._tokenize_chat_prompt(messages, tools)
        context_limit = self._get_request_chat_context_limit(is_eval=is_eval)
        reserve_tokens = max(self._chat_prompt_reserve_tokens, int(requested_completion_tokens or 0))
        safety_margin_tokens = self._chat_context_safety_margin_tokens
        if context_limit is None:
            return norm_msgs, prompt_ids, {
                "truncated": False,
                "original_prompt_tokens": len(prompt_ids),
                "final_prompt_tokens": len(prompt_ids),
                "context_limit": context_limit,
                "completion_reserve_tokens": reserve_tokens,
                "safety_margin_tokens": safety_margin_tokens,
            }

        prompt_budget = max(1, context_limit - reserve_tokens - safety_margin_tokens)
        if len(prompt_ids) <= prompt_budget:
            return norm_msgs, prompt_ids, {
                "truncated": False,
                "original_prompt_tokens": len(prompt_ids),
                "final_prompt_tokens": len(prompt_ids),
                "context_limit": context_limit,
                "prompt_budget": prompt_budget,
                "completion_reserve_tokens": reserve_tokens,
                "safety_margin_tokens": safety_margin_tokens,
            }

        system_messages = [msg for msg in norm_msgs if msg.get("role") == "system"]
        non_system_messages = [msg for msg in norm_msgs if msg.get("role") != "system"]
        anchor_message = non_system_messages[0] if non_system_messages else None

        if anchor_message is not None:
            protected_prefix = system_messages + [anchor_message]
            _, protected_prefix_ids = self._tokenize_chat_prompt(protected_prefix, tools)
            if len(protected_prefix_ids) > prompt_budget:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Prompt too long: system prompt plus the initial user requirement already exceed "
                        f"the protected prompt budget ({len(protected_prefix_ids)} > {prompt_budget}, "
                        f"context limit {context_limit}). Refusing to truncate the user requirement."
                    ),
                )

            tail_messages = non_system_messages[1:]
            kept_tail: list[dict[str, Any]] = []
            for msg in reversed(tail_messages):
                candidate_tail = [msg] + kept_tail
                candidate_messages = protected_prefix + candidate_tail
                _, candidate_prompt_ids = self._tokenize_chat_prompt(candidate_messages, tools)
                if len(candidate_prompt_ids) <= prompt_budget:
                    kept_tail = candidate_tail

            truncated_messages = protected_prefix + kept_tail
            truncated_norm_msgs, truncated_prompt_ids = self._tokenize_chat_prompt(truncated_messages, tools)
            if kept_tail and len(truncated_norm_msgs) < len(norm_msgs):
                logger.warning(
                    "[RS-Claw] truncated prompt after preserving initial requirement (session=%s turn_type=%s prompt_tokens=%d -> %d, budget=%d, context_limit=%d)",
                    session_id,
                    turn_type,
                    len(prompt_ids),
                    len(truncated_prompt_ids),
                    prompt_budget,
                    context_limit,
                )
                return truncated_norm_msgs, truncated_prompt_ids, {
                    "truncated": True,
                    "original_prompt_tokens": len(prompt_ids),
                    "final_prompt_tokens": len(truncated_prompt_ids),
                    "context_limit": context_limit,
                    "prompt_budget": prompt_budget,
                    "strategy": "drop_history_after_initial_requirement",
                    "dropped_messages": len(norm_msgs) - len(truncated_norm_msgs),
                }

            if tail_messages:
                best = self._truncate_last_message_to_budget(protected_prefix, tail_messages[-1], tools, prompt_budget)
                if best is not None:
                    truncated_norm_msgs, truncated_prompt_ids = best
                    logger.warning(
                        "[RS-Claw] truncated recent history while preserving initial requirement (session=%s turn_type=%s prompt_tokens=%d -> %d, budget=%d, context_limit=%d)",
                        session_id,
                        turn_type,
                        len(prompt_ids),
                        len(truncated_prompt_ids),
                        prompt_budget,
                        context_limit,
                    )
                    return truncated_norm_msgs, truncated_prompt_ids, {
                        "truncated": True,
                        "original_prompt_tokens": len(prompt_ids),
                        "final_prompt_tokens": len(truncated_prompt_ids),
                        "context_limit": context_limit,
                        "prompt_budget": prompt_budget,
                        "strategy": "truncate_recent_history_after_initial_requirement",
                        "dropped_messages": max(0, len(norm_msgs) - len(truncated_norm_msgs)),
                    }

            if len(truncated_norm_msgs) < len(norm_msgs):
                logger.warning(
                    "[RS-Claw] truncated prompt down to protected requirement only (session=%s turn_type=%s prompt_tokens=%d -> %d, budget=%d, context_limit=%d)",
                    session_id,
                    turn_type,
                    len(prompt_ids),
                    len(truncated_prompt_ids),
                    prompt_budget,
                    context_limit,
                )
                return truncated_norm_msgs, truncated_prompt_ids, {
                    "truncated": True,
                    "original_prompt_tokens": len(prompt_ids),
                    "final_prompt_tokens": len(truncated_prompt_ids),
                    "context_limit": context_limit,
                    "prompt_budget": prompt_budget,
                    "strategy": "preserve_initial_requirement_only",
                    "dropped_messages": len(norm_msgs) - len(truncated_norm_msgs),
                }

            return truncated_norm_msgs, truncated_prompt_ids, {
                "truncated": False,
                "original_prompt_tokens": len(prompt_ids),
                "final_prompt_tokens": len(truncated_prompt_ids),
                "context_limit": context_limit,
                "prompt_budget": prompt_budget,
                "strategy": "no_truncation_after_anchor_check",
                "dropped_messages": len(norm_msgs) - len(truncated_norm_msgs),
            }

        if norm_msgs:
            prefix_messages = norm_msgs[:-1]
            last_message = norm_msgs[-1]
            best = self._truncate_last_message_to_budget(prefix_messages, last_message, tools, prompt_budget)
            if best is not None:
                truncated_norm_msgs, truncated_prompt_ids = best
                logger.warning(
                    "[RS-Claw] truncated prompt by shortening last message (session=%s turn_type=%s prompt_tokens=%d -> %d, budget=%d, context_limit=%d)",
                    session_id,
                    turn_type,
                    len(prompt_ids),
                    len(truncated_prompt_ids),
                    prompt_budget,
                    context_limit,
                )
                return truncated_norm_msgs, truncated_prompt_ids, {
                    "truncated": True,
                    "original_prompt_tokens": len(prompt_ids),
                    "final_prompt_tokens": len(truncated_prompt_ids),
                    "context_limit": context_limit,
                    "prompt_budget": prompt_budget,
                    "strategy": "truncate_last_message_no_anchor",
                    "dropped_messages": max(0, len(norm_msgs) - len(truncated_norm_msgs)),
                }

        raise HTTPException(
            status_code=400,
            detail=(
                f"Prompt too long even after truncation attempt: "
                f"{len(prompt_ids)} tokens > budget {prompt_budget} (context limit {context_limit})."
            ),
        )

    async def _wait_until_submission_resumed(self, *, session_id: str, turn_type: str) -> bool:
        if self.submission_enabled.is_set():
            return True
        if not self._wait_for_submission_resume:
            return False

        timeout_seconds = self._submission_resume_wait_timeout_seconds
        timeout = None if timeout_seconds <= 0 else timeout_seconds
        poll_seconds = self._submission_resume_wait_poll_seconds
        started_at = time.monotonic()

        logger.info(
            "[RS-Claw] submission paused; waiting for resume (session=%s turn_type=%s timeout=%s)",
            session_id,
            turn_type,
            "unbounded" if timeout is None else f"{timeout:.2f}s",
        )

        while not self.submission_enabled.is_set():
            waited = time.monotonic() - started_at
            if timeout is not None and waited >= timeout:
                logger.warning(
                    "[RS-Claw] submission wait timed out after %.2fs (session=%s turn_type=%s)",
                    waited,
                    session_id,
                    turn_type,
                )
                return False
            await asyncio.sleep(poll_seconds)

        waited = time.monotonic() - started_at
        logger.info(
            "[RS-Claw] submission resumed after %.2fs (session=%s turn_type=%s)",
            waited,
            session_id,
            turn_type,
        )
        return True

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="RS-Claw GRPO Proxy")
        app.state.owner = self

        @app.get("/healthz")
        async def healthz():
            return {"ok": True}

        @app.post("/v1/chat/completions")
        async def chat_completions(
            request: Request,
            authorization: str | None = Header(default=None),
            x_session_id: str | None = Header(default=None),
            x_turn_type: str | None = Header(default=None),
            x_session_done: str | None = Header(default=None),
        ):
            owner: APIServerBase = request.app.state.owner
            await owner._check_auth(authorization)
            body = await request.json()
            session_id = x_session_id or body.get("session_id") or "unknown"
            turn_type = (x_turn_type or body.get("turn_type") or "side").strip().lower()
            session_done = (
                (x_session_done and x_session_done.strip().lower() in {"1", "true", "yes", "on"})
                or str(body.get("session_done", "")).strip().lower() in {"1", "true", "yes", "on"}
            )
            if not await owner._wait_until_submission_resumed(session_id=session_id, turn_type=turn_type):
                raise HTTPException(
                    status_code=503,
                    detail="submission paused for weight update and did not resume before timeout",
                )

            stream = bool(body.get("stream", False))
            result = await owner._handle_request(
                body, session_id=session_id, turn_type=turn_type, session_done=session_done
            )
            if "response" not in result:
                return JSONResponse(content=owner._build_control_chat_response(result, session_id=session_id))
            if stream:
                return StreamingResponse(owner._stream_response(result), media_type="text/event-stream")
            return JSONResponse(content=result["response"])

        return app

    def _build_control_chat_response(self, result: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        """Return an OpenAI-compatible response for control-only outcomes.

        Some training-side calls, especially duplicate session_done notifications,
        intentionally do not need another model generation.  The Skills Agent
        client still expects a chat-completion shaped payload with a non-empty
        choices list; otherwise it treats the already-recorded session_done as an
        infrastructure failure and retries it forever.
        """
        status = str(result.get("status") or "ok")
        content = json.dumps(result, ensure_ascii=False, sort_keys=True)
        created = int(time.time())
        return {
            "id": f"chatcmpl-control-{session_id}-{created}",
            "object": "chat.completion",
            "created": created,
            "model": self.served_model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": status,
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "session_id": session_id,
            "control_result": result,
        }

    async def _check_auth(self, authorization: str | None):
        if not self.expected_api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        token = authorization.split(" ", 1)[1].strip()
        if token != self.expected_api_key:
            raise HTTPException(status_code=401, detail="invalid api key")

    def _buffer_record(
        self,
        session_id: str,
        turn_num: int,
        messages: list[dict[str, Any]],
        prompt_text: str,
        response_text: str,
        tool_calls: list[dict[str, Any]],
    ):
        if not self._record_file:
            return
        self._pending_records[session_id] = {
            "session_id": session_id,
            "turn": turn_num,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "messages": messages,
            "prompt_text": prompt_text,
            "response_text": response_text,
            "tool_calls": tool_calls or None,
        }

    def _flush_pending_record(self, session_id: str, next_state: dict[str, Any] | None):
        rec = self._pending_records.pop(session_id, None)
        if rec is None:
            return
        rec["next_state"] = next_state
        if self._record_file:
            try:
                with self._record_lock:
                    with open(self._record_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError as e:
                logger.warning("[RS-Claw] failed to write record: %s", e)

    def _append_prm_record(self, record: dict[str, Any]):
        if not self._prm_record_file:
            return
        try:
            with self._record_lock:
                with open(self._prm_record_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.warning("[RS-Claw] failed to write PRM record: %s", e)

    async def _query_judge_once(self, judge_prompt: str, vote_id: int) -> dict[str, Any]:
        if not self._prm_url:
            return {"vote_id": vote_id, "score": None, "hint": "", "raw": ""}
        judge_prompt, prompt_info, effective_max_new_tokens = self._prepare_text_generation_request(
            judge_prompt,
            self._prm_tokenizer or self.tokenizer,
            self._prm_context_limit,
            self._prm_prompt_reserve_tokens,
            self._prm_prompt_head_keep_tokens,
            self._prm_max_tokens,
            label=f"hint_judge_vote_{vote_id}",
        )
        if effective_max_new_tokens <= 0:
            logger.warning(
                "[RS-Claw] judge query skipped (vote %d): no completion budget left after truncation",
                vote_id,
            )
            return {"vote_id": vote_id, "score": None, "hint": "", "raw": "", "prompt_info": prompt_info}
        payload = {
            "text": judge_prompt,
            "sampling_params": {
                "temperature": self._prm_temperature,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": effective_max_new_tokens,
                "skip_special_tokens": False,
                "no_stop_trim": True,
                "spaces_between_special_tokens": False,
            },
            "return_logprob": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self._upstream_request_timeout_seconds) as client:
                resp = await client.post(self._prm_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw = data.get("text", data) if isinstance(data, dict) else str(data)
            if isinstance(raw, list):
                raw = raw[0] if raw else ""
            raw = str(raw)
            score, hint = _parse_judge_result(raw)
            return {"vote_id": vote_id, "score": score, "hint": hint, "raw": raw, "prompt_info": prompt_info}
        except Exception as e:
            logger.warning("[RS-Claw] judge query failed (vote %d): %s", vote_id, e)
            return {"vote_id": vote_id, "score": None, "hint": "", "raw": "", "prompt_info": prompt_info}

    async def _query_prm_eval_once(
        self, prompt_text: str, vote_id: int, return_raw: bool = False,
    ) -> Union[int | None, tuple[int | None, str]]:
        if not self._prm_url:
            return (None, "") if return_raw else None
        prompt_text, _, effective_max_new_tokens = self._prepare_text_generation_request(
            prompt_text,
            self._prm_tokenizer or self.tokenizer,
            self._prm_context_limit,
            self._prm_prompt_reserve_tokens,
            self._prm_prompt_head_keep_tokens,
            self._prm_max_tokens,
            label=f"prm_eval_vote_{vote_id}",
        )
        if effective_max_new_tokens <= 0:
            logger.warning(
                "[RS-Claw] PRM eval skipped (vote %d): no completion budget left after truncation",
                vote_id,
            )
            return (None, "") if return_raw else None
        payload = {
            "text": prompt_text,
            "sampling_params": {
                "temperature": self._prm_temperature,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": effective_max_new_tokens,
                "skip_special_tokens": False,
                "no_stop_trim": True,
                "spaces_between_special_tokens": False,
            },
            "return_logprob": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self._upstream_request_timeout_seconds) as client:
                resp = await client.post(self._prm_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw = data.get("text", data) if isinstance(data, dict) else str(data)
            if isinstance(raw, list):
                raw = raw[0] if raw else ""
            raw_str = str(raw)
            score = _parse_prm_eval_score(raw_str)
            return (score, raw_str) if return_raw else score
        except Exception as e:
            logger.warning("[RS-Claw] PRM eval query failed (vote %d): %s", vote_id, e)
            return (None, "") if return_raw else None

    async def _compute_teacher_log_probs(self, input_ids: list[int], response_len: int) -> list[float]:
        start_len = max(0, len(input_ids) - response_len)
        payload = {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "logprob_start_len": start_len,
        }
        async with self._teacher_lp_semaphore:
            async with httpx.AsyncClient(timeout=self._upstream_request_timeout_seconds) as client:
                resp = await client.post(self._prm_url, json=payload)
                resp.raise_for_status()
                result = resp.json()

        meta = result.get("meta_info", {}) if isinstance(result, dict) else {}
        inp = meta.get("input_token_logprobs")
        if not isinstance(inp, list):
            return [0.0] * response_len

        all_lp = []
        for item in inp:
            if isinstance(item, (list, tuple)) and len(item) >= 1:
                val = item[0]
                all_lp.append(float(val) if val is not None else 0.0)
            elif isinstance(item, dict) and "logprob" in item:
                val = item["logprob"]
                all_lp.append(float(val) if val is not None else 0.0)
            else:
                all_lp.append(0.0)
        if len(all_lp) > 1:
            all_lp = all_lp[1:]
        if len(all_lp) >= response_len:
            return all_lp[-response_len:]
        return [0.0] * (response_len - len(all_lp)) + all_lp

    async def _compute_teacher_topk_logprobs(
        self, input_ids: list[int], response_len: int
    ) -> tuple[list[list[float]], list[list[int]]]:
        """Compute teacher's top-K log-probs and token indices for response tokens.

        Returns:
            (logprobs, indices) where each is a list of length response_len,
            with each element being a list of length K.
        """
        K = self.distill_topk
        start_len = max(0, len(input_ids) - response_len)
        payload = {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 0,
                "skip_special_tokens": False,
            },
            "return_logprob": True,
            "logprob_start_len": start_len,
            "top_logprobs_num": K,
        }
        async with self._teacher_lp_semaphore:
            async with httpx.AsyncClient(timeout=self._upstream_request_timeout_seconds) as client:
                resp = await client.post(self._prm_url, json=payload)
                resp.raise_for_status()
                result = resp.json()

        meta = result.get("meta_info", {}) if isinstance(result, dict) else {}
        inp_top = meta.get("input_top_logprobs")

        if not isinstance(inp_top, list):
            return [[0.0] * K] * response_len, [list(range(K))] * response_len

        all_logprobs: list[list[float]] = []
        all_indices: list[list[int]] = []
        for pos_data in inp_top:
            if isinstance(pos_data, (list, tuple)):
                row_lp = []
                row_idx = []
                for entry in pos_data:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        row_lp.append(float(entry[0]) if entry[0] is not None else 0.0)
                        row_idx.append(int(entry[1]))
                    elif isinstance(entry, dict):
                        row_lp.append(float(entry.get("logprob", 0.0)))
                        row_idx.append(int(entry.get("token_id", 0)))
                    else:
                        row_lp.append(0.0)
                        row_idx.append(0)
                while len(row_lp) < K:
                    row_lp.append(0.0)
                    row_idx.append(0)
                all_logprobs.append(row_lp[:K])
                all_indices.append(row_idx[:K])
            else:
                all_logprobs.append([0.0] * K)
                all_indices.append(list(range(K)))

        if len(all_logprobs) > 1:
            all_logprobs = all_logprobs[1:]
            all_indices = all_indices[1:]

        if len(all_logprobs) >= response_len:
            return all_logprobs[-response_len:], all_indices[-response_len:]
        pad_len = response_len - len(all_logprobs)
        return (
            [[0.0] * K] * pad_len + all_logprobs,
            [list(range(K))] * pad_len + all_indices,
        )

    async def _distill_evaluate(self, session_id: str, turn_num: int, turn_data: dict[str, Any], next_state: dict[str, Any]) -> dict[str, Any]:
        next_state_text = _flatten_message_content(next_state.get("content")) if next_state else ""
        next_state_role = next_state.get("role", "user") if next_state else "user"
        judge_msgs = _build_hint_judge_messages(turn_data["response_text"], next_state_text, next_state_role)
        if self._prm_tokenizer:
            judge_prompt = self._prm_tokenizer.apply_chat_template(judge_msgs, tokenize=False, add_generation_prompt=True)
        else:
            judge_prompt = "\n".join(m["content"] for m in judge_msgs)

        votes = await asyncio.gather(*[self._query_judge_once(judge_prompt, i) for i in range(self._prm_m)])

        if self._eval_mode:
            eval_msgs = _build_prm_eval_prompt(turn_data["response_text"], next_state_text, next_state_role)
            if self._prm_tokenizer:
                eval_prompt = self._prm_tokenizer.apply_chat_template(
                    eval_msgs, tokenize=False, add_generation_prompt=True,
                )
            else:
                eval_prompt = "\n".join(m["content"] for m in eval_msgs)
            async with self._teacher_lp_semaphore:
                eval_raw = await asyncio.gather(
                    *[self._query_prm_eval_once(eval_prompt, i) for i in range(self._prm_m)]
                )
            eval_score = _prm_eval_majority_vote(eval_raw)
            logger.info(
                "%s[RS-Claw] PRM eval session=%s turn=%d eval_votes=%s → eval_score=%.1f%s",
                _CYAN, session_id, turn_num,
                [s if s is not None else "fail" for s in eval_raw],
                eval_score, _RESET,
            )
        else:
            eval_score = None

        selected = _select_best_hint(votes)
        votes_display = [v.get("score", "fail") for v in votes]

        if selected is None:
            logger.info(
                "%s[RS-Claw] session=%s turn=%d no valid hint (votes=%s), sample dropped%s",
                _CYAN,
                session_id,
                turn_num,
                votes_display,
                _RESET,
            )
            self._append_prm_record(
                {
                    "session_id": session_id,
                    "turn": turn_num,
                    "accepted": False,
                    "hint": "",
                    "votes": votes,
                }
            )
            return {"accepted": False, "teacher_log_probs": None, "hint": "", "votes": votes, "eval_score": eval_score}

        hint = selected["hint"].strip()
        enhanced_messages = _append_hint_to_messages(turn_data["messages"], hint)
        norm_enhanced = _normalize_messages_for_template(enhanced_messages)
        enhanced_prompt_text = self.tokenizer.apply_chat_template(
            norm_enhanced,
            tools=turn_data.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
        )

        enhanced_full_text = enhanced_prompt_text + turn_data["response_text"]
        enhanced_ids = self.tokenizer(enhanced_full_text, add_special_tokens=False)["input_ids"]
        response_len = len(turn_data["response_ids"])
        teacher_log_probs = await self._compute_teacher_log_probs(enhanced_ids, response_len)

        result: dict[str, Any] = {
            "accepted": True,
            "teacher_log_probs": teacher_log_probs,
            "hint": hint,
            "votes": votes,
            "eval_score": eval_score,
        }

        if self._use_topk_distillation:
            topk_lp, topk_idx = await self._compute_teacher_topk_logprobs(enhanced_ids, response_len)
            result["teacher_topk_log_probs"] = topk_lp
            result["teacher_topk_indices"] = topk_idx

        logger.info(
            "%s[RS-Claw] session=%s turn=%d accepted hint_len=%d votes=%s%s",
            _CYAN,
            session_id,
            turn_num,
            len(hint),
            votes_display,
            _RESET,
        )
        self._append_prm_record(
            {
                "session_id": session_id,
                "turn": turn_num,
                "accepted": True,
                "hint": hint,
                "hint_len": len(hint),
                "votes": votes,
                "teacher_logprob_len": len(teacher_log_probs),
            }
        )
        return result

    def _fire_distill_task(self, session_id: str, turn_num: int, turn_data: dict[str, Any], next_state: dict[str, Any]):
        if not self._prm_enabled or not next_state:
            return
        task = asyncio.create_task(self._distill_evaluate(session_id, turn_num, turn_data, next_state))
        task.add_done_callback(self._task_done_cb)
        task.add_done_callback(lambda _t: self._maybe_submit_ready_samples(session_id))
        self._prm_tasks.setdefault(session_id, {})[turn_num] = task
        turn_data["has_next_state"] = True

    def _requested_completion_tokens_from_body(self, body: dict[str, Any]) -> int:
        for key in ("max_tokens", "max_completion_tokens", "max_new_tokens"):
            value = body.get(key)
            if value is None:
                continue
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                continue
            if ivalue > 0:
                return ivalue
        return self._chat_prompt_reserve_tokens

    async def _handle_request(
        self,
        body: dict[str, Any],
        session_id: str,
        turn_type: str,
        session_done: bool,
    ) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")

        tools = body.get("tools")
        is_eval = bool(body.get("is_eval", False))
        requested_completion_tokens = self._requested_completion_tokens_from_body(body)
        messages, _, truncation_info = self._truncate_messages_to_chat_context(
            messages,
            tools,
            session_id=session_id,
            turn_type=turn_type,
            is_eval=is_eval,
            requested_completion_tokens=requested_completion_tokens,
        )
        forward_body = {k: v for k, v in body.items() if k not in _NON_STANDARD_BODY_KEYS}
        forward_body["messages"] = messages
        forward_body["stream"] = False
        forward_body.pop("stream_options", None)
        forward_body["logprobs"] = True
        forward_body["top_logprobs"] = 1
        if "model" not in forward_body:
            forward_body["model"] = self.served_model_name

        async with httpx.AsyncClient(timeout=self._upstream_request_timeout_seconds) as client:
            sglang_resp = await client.post(self.sglang_chat_url, json=forward_body)
            if sglang_resp.status_code != 200:
                logger.error("[RS-Claw] SGLang returned %d: %s", sglang_resp.status_code, sglang_resp.text[:1000])
                detail = sglang_resp.text[:1000]
                try:
                    payload = sglang_resp.json()
                except Exception:
                    payload = None
                if isinstance(payload, dict):
                    detail = str(payload.get("message") or payload.get("detail") or detail)
                raise HTTPException(status_code=sglang_resp.status_code, detail=detail)
            output = sglang_resp.json()
            if truncation_info.get("truncated"):
                output["prompt_truncation"] = truncation_info

        choice = output.get("choices", [{}])[0]
        assistant_msg = choice.get("message", {})
        tool_calls = assistant_msg.get("tool_calls") or []
        content = assistant_msg.get("content") or ""
        reasoning = assistant_msg.get("reasoning_content") or ""
        logger.info(
            "%s[RS-Claw] [%s] session=%s prompt_msgs=%d%s",
            _YELLOW,
            turn_type,
            session_id,
            len(messages),
            _RESET,
        )
        logger.info(
            "%s[RS-Claw] [%s] session=%s thinking=%d chars, response:\n%s%s",
            _RED,
            turn_type,
            session_id,
            len(reasoning),
            content,
            _RESET,
        )
        if tool_calls:
            logger.info("[RS-Claw] tool_calls: %s", str(tool_calls)[:500])

        if turn_type == "main":
            prev_turn_num = self._turn_counts.get(session_id, 0)
            if prev_turn_num > 0 and messages:
                self._flush_pending_record(session_id, messages[-1])
                prev_turn_data = self._pending_turn_data.get(session_id, {}).get(prev_turn_num)
                if prev_turn_data is not None:
                    self._fire_distill_task(session_id, prev_turn_num, prev_turn_data, messages[-1])

            response_msg = dict(assistant_msg)
            if response_msg.get("content") is None:
                response_msg["content"] = ""
            norm_msgs = _normalize_messages_for_template(messages)
            norm_resp = _normalize_messages_for_template([response_msg])[0]
            full_norm = norm_msgs + [norm_resp]

            prompt_text = self.tokenizer.apply_chat_template(
                norm_msgs, tools=tools, tokenize=False, add_generation_prompt=True
            )
            full_text = self.tokenizer.apply_chat_template(
                full_norm, tools=tools, tokenize=False, add_generation_prompt=False
            )
            response_text = full_text[len(prompt_text):] if full_text.startswith(prompt_text) else full_text
            prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            response_ids = self.tokenizer(response_text, add_special_tokens=False)["input_ids"]

            if not response_ids and not response_text.strip():
                logger.info("[RS-Claw] MAIN session=%s -> empty response, skipping", session_id)
                output["session_id"] = session_id
                return {"response": output}

            response_logprobs = _extract_logprobs_from_chat_response(choice)
            if len(response_logprobs) > len(response_ids):
                response_logprobs = response_logprobs[: len(response_ids)]
            elif len(response_logprobs) < len(response_ids):
                response_logprobs = response_logprobs + [0.0] * (len(response_ids) - len(response_logprobs))

            self._turn_counts[session_id] = prev_turn_num + 1
            turn_num = self._turn_counts[session_id]
            turn_data = {
                "prompt_ids": prompt_ids,
                "response_ids": response_ids,
                "response_logprobs": response_logprobs,
                "prompt_text": prompt_text,
                "response_text": response_text,
                "response_finish_reason": choice.get("finish_reason"),
                "prompt_truncation": copy.deepcopy(output.get("prompt_truncation")),
                "messages": messages,
                "tools": tools,
                "has_next_state": False,
            }
            self._pending_turn_data.setdefault(session_id, {})[turn_num] = turn_data
            self._buffer_record(session_id, turn_num, messages, prompt_text, response_text, tool_calls)
            logger.info(
                "[RS-Claw] MAIN session=%s turn=%d prompt_tokens=%d response_tokens=%d",
                session_id,
                turn_num,
                len(prompt_ids),
                len(response_ids),
            )
            self._maybe_submit_ready_samples(session_id)
        else:
            logger.info("[RS-Claw] SIDE session=%s -> skipped (no training data)", session_id)

        if session_done:
            self._flush_pending_record(session_id, None)
            self._maybe_submit_ready_samples(session_id, force_drop_without_next_state=True)
            self._turn_counts.pop(session_id, None)
            logger.info("[RS-Claw] session=%s done -> cleaned up", session_id)

        output["session_id"] = session_id
        return {"response": output}

    def _maybe_submit_ready_samples(self, session_id: str, force_drop_without_next_state: bool = False):
        prm_tasks = self._prm_tasks.get(session_id, {})
        pending = self._pending_turn_data.get(session_id, {})
        for turn_num in sorted(list(pending.keys())):
            td = pending[turn_num]
            task = prm_tasks.get(turn_num)

            if task is None:
                if force_drop_without_next_state:
                    pending.pop(turn_num, None)
                    if self._eval_mode:
                        with self._eval_scores_lock:
                            self._eval_scores.append(0.0)
                    logger.info(
                        "[RS-Claw] dropped session=%s turn=%d (no next_state -> no hint teacher)",
                        session_id,
                        turn_num,
                    )
                continue
            if not task.done():
                continue

            pending.pop(turn_num, None)
            prm_tasks.pop(turn_num, None)
            try:
                distill_result = task.result()
            except Exception as e:
                logger.warning("[RS-Claw] distill task failed session=%s turn=%d: %s", session_id, turn_num, e)
                if self._eval_mode:
                    with self._eval_scores_lock:
                        self._eval_scores.append(0.0)
                continue

            if self._eval_mode:
                es = distill_result.get("eval_score")
                if es is not None:
                    with self._eval_scores_lock:
                        self._eval_scores.append(es)

            if not distill_result.get("accepted"):
                continue
            self._safe_create_task(self._submit_turn_sample(td, session_id, distill_result))

    async def _submit_turn_sample(self, turn_data: dict[str, Any], session_id: str, distill_result: dict[str, Any]):
        prompt_ids = turn_data["prompt_ids"]
        response_ids = turn_data["response_ids"]

        teacher_log_probs = distill_result.get("teacher_log_probs") or []
        if len(teacher_log_probs) > len(response_ids):
            teacher_log_probs = teacher_log_probs[: len(response_ids)]
        elif len(teacher_log_probs) < len(response_ids):
            teacher_log_probs = teacher_log_probs + [0.0] * (len(response_ids) - len(teacher_log_probs))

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
            sample.teacher_topk_log_probs = torch.tensor(topk_lp, dtype=torch.float32)  # [T, K]
            sample.teacher_topk_indices = torch.tensor(topk_idx, dtype=torch.long)  # [T, K]

        sample.status = Sample.Status.COMPLETED
        sample.index = next(self._index_counter)
        sample.group_index = next(self._group_counter)
        sample.reward = {"score": 1.0}

        logger.info(
            "[RS-Claw] submitted sample session=%s index=%d prompt_len=%d response_len=%d hint_len=%d",
            session_id,
            sample.index,
            len(prompt_ids),
            len(response_ids),
            len(distill_result.get("hint", "")),
        )
        await asyncio.to_thread(self.output_queue.put, (sample.group_index, [sample]))

    def drain_eval_scores(self) -> list[float]:
        with self._eval_scores_lock:
            scores = list(self._eval_scores)
            self._eval_scores.clear()
            return scores

    def reset_eval_scores(self):
        with self._eval_scores_lock:
            self._eval_scores.clear()

    def purge_record_files(self):
        for path, label in [
            (self._record_file, "record"),
            (self._prm_record_file, "PRM record"),
        ]:
            if not path:
                continue
            try:
                with self._record_lock:
                    open(path, "w").close()
                logger.info("[RS-Claw] %s file purged: %s", label, path)
            except OSError as e:
                logger.warning("[RS-Claw] failed to purge %s file: %s", label, e)

    def _safe_create_task(self, coro):
        task = asyncio.create_task(coro)
        task.add_done_callback(self._task_done_cb)

    @staticmethod
    def _task_done_cb(task: asyncio.Task):
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("[RS-Claw] background task failed: %s", exc, exc_info=exc)

    async def _stream_response(self, result: dict[str, Any]):
        payload = result["response"]
        choice = payload.get("choices", [{}])[0]
        message = choice.get("message", {})
        delta = {"role": "assistant", "content": message.get("content", "") or ""}
        if message.get("tool_calls"):
            delta["tool_calls"] = message["tool_calls"]
        chunk_base = {
            "id": payload.get("id", ""),
            "object": "chat.completion.chunk",
            "created": payload.get("created", int(time.time())),
            "model": payload.get("model", ""),
            "session_id": payload.get("session_id", ""),
        }
        first = {**chunk_base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        final = {
            **chunk_base,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
        }
        yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="info")
        self._server = uvicorn.Server(config=config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        self._readiness_thread = threading.Thread(target=self._wait_for_sglang_ready, daemon=True)
        self._readiness_thread.start()

    def _wait_for_sglang_ready(self):
        while True:
            try:
                r = httpx.get(self.sglang_health_url, timeout=5)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(3)
        logger.info("[RS-Claw] policy server ready")

        if self._prm_enabled and self._prm_url:
            prm_health = self._prm_url.rsplit("/", 1)[0] + "/health"
            while True:
                try:
                    r = httpx.get(prm_health, timeout=5)
                    if r.status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(3)
            logger.info("[RS-Claw] PRM/teacher server ready")

        time.sleep(8)
        banner = (
            f"\n{'=' * 70}\n"
            f"  [RS-Claw] model is ready\n"
            f"  proxy {self.host}:{self.port} -> SGLang {self.args.sglang_router_ip}:{self.args.sglang_router_port}\n"
            f"  PRM/teacher {self._prm_url} (m={self._prm_m})\n"
            f"{'=' * 70}\n"
        )
        logger.info(f"{_GREEN}{banner}{_RESET}")

    def stop(self):
        if self._server is not None:
            self._server.should_exit = True
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
