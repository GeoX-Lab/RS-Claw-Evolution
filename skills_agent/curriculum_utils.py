from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


GUIDED_BOOTSTRAP = "guided_bootstrap"
UNGUIDED_CONSOLIDATION = "unguided_consolidation"
RELATIVE_REFINEMENT = "relative_refinement"

CURRICULUM_STAGES = (
    GUIDED_BOOTSTRAP,
    UNGUIDED_CONSOLIDATION,
    RELATIVE_REFINEMENT,
)

STAGE_TO_ID = {
    GUIDED_BOOTSTRAP: 0,
    UNGUIDED_CONSOLIDATION: 1,
    RELATIVE_REFINEMENT: 2,
}

STAGE_TO_PLAN_KEY = {
    GUIDED_BOOTSTRAP: "plan",
    UNGUIDED_CONSOLIDATION: "plan-mid",
    RELATIVE_REFINEMENT: None,
}


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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


def _get_shared_rollout_temperature() -> float:
    return _get_env_float(
        "SKILLS_AGENT_CURRICULUM_SHARED_ROLLOUT_TEMPERATURE",
        0.70,
        minimum=0.0,
    )


def _get_shared_kl_loss_coef() -> float:
    return _get_env_float(
        "SKILLS_AGENT_CURRICULUM_SHARED_KL_LOSS_COEF",
        0.01,
        minimum=0.0,
    )


def _get_shared_entropy_coef() -> float:
    return _get_env_float(
        "SKILLS_AGENT_CURRICULUM_SHARED_ENTROPY_COEF",
        0.0,
        minimum=0.0,
    )


def is_curriculum_enabled() -> bool:
    return _get_env_bool("SKILLS_AGENT_CURRICULUM_ENABLED", True)


def get_curriculum_state_path() -> Path | None:
    raw = str(os.getenv("SKILLS_AGENT_CURRICULUM_STATE_FILE", "") or "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def get_stage_reward_profile(stage: str | None) -> dict[str, float] | None:
    if not stage:
        return None
    normalized_stage = str(stage).strip()
    if normalized_stage == GUIDED_BOOTSTRAP:
        return {
            "final_reward_raw_scale": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_GUIDED_FINAL_REWARD_RAW_SCALE",
                0.3,
                minimum=0.0,
            ),
            "final_reward_group_bonus_scale": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_GUIDED_FINAL_REWARD_GROUP_BONUS_SCALE",
                0.5,
                minimum=0.0,
            ),
        }
    if normalized_stage == UNGUIDED_CONSOLIDATION:
        return {
            "final_reward_raw_scale": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_UNGUIDED_FINAL_REWARD_RAW_SCALE",
                0.3,
                minimum=0.0,
            ),
            "final_reward_group_bonus_scale": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_UNGUIDED_FINAL_REWARD_GROUP_BONUS_SCALE",
                0.5,
                minimum=0.0,
            ),
        }
    if normalized_stage == RELATIVE_REFINEMENT:
        return {
            "final_reward_raw_scale": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_RELATIVE_FINAL_REWARD_RAW_SCALE",
                0.1,
                minimum=0.0,
            ),
            "final_reward_group_bonus_scale": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_RELATIVE_FINAL_REWARD_GROUP_BONUS_SCALE",
                1.0,
                minimum=0.0,
            ),
        }
    return None


def get_stage_trainer_profile(stage: str | None) -> dict[str, Any] | None:
    if not stage:
        return None
    normalized_stage = str(stage).strip()
    shared_rollout_temperature = _get_shared_rollout_temperature()
    shared_kl_loss_coef = _get_shared_kl_loss_coef()
    shared_entropy_coef = _get_shared_entropy_coef()
    if normalized_stage == GUIDED_BOOTSTRAP:
        return {
            "rollout_temperature": shared_rollout_temperature,
            "kl_loss_coef": shared_kl_loss_coef,
            "entropy_coef": shared_entropy_coef,
            "rewards_normalization": _get_env_bool(
                "SKILLS_AGENT_CURRICULUM_GUIDED_REWARDS_NORMALIZATION",
                False,
            ),
            "grpo_rl_adv_tanh_clip": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_GUIDED_RL_ADV_TANH_CLIP",
                0.0,
                minimum=0.0,
            ),
        }
    if normalized_stage == UNGUIDED_CONSOLIDATION:
        return {
            "rollout_temperature": shared_rollout_temperature,
            "kl_loss_coef": shared_kl_loss_coef,
            "entropy_coef": shared_entropy_coef,
            "rewards_normalization": _get_env_bool(
                "SKILLS_AGENT_CURRICULUM_UNGUIDED_REWARDS_NORMALIZATION",
                False,
            ),
            "grpo_rl_adv_tanh_clip": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_UNGUIDED_RL_ADV_TANH_CLIP",
                0.0,
                minimum=0.0,
            ),
        }
    if normalized_stage == RELATIVE_REFINEMENT:
        return {
            "rollout_temperature": shared_rollout_temperature,
            "kl_loss_coef": shared_kl_loss_coef,
            "entropy_coef": shared_entropy_coef,
            "rewards_normalization": _get_env_bool(
                "SKILLS_AGENT_CURRICULUM_RELATIVE_REWARDS_NORMALIZATION",
                False,
            ),
            "grpo_rl_adv_tanh_clip": _get_env_float(
                "SKILLS_AGENT_CURRICULUM_RELATIVE_RL_ADV_TANH_CLIP",
                1.5,
                minimum=0.0,
            ),
        }
    return None


def build_default_curriculum_state() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": None,
        "questions": {},
    }


def load_curriculum_state(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return build_default_curriculum_state()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return build_default_curriculum_state()
    if not isinstance(payload, dict):
        return build_default_curriculum_state()
    questions = payload.get("questions")
    if not isinstance(questions, dict):
        payload["questions"] = {}
    payload.setdefault("version", 1)
    payload.setdefault("updated_at", None)
    return payload


def save_curriculum_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["version"] = 1
    payload["updated_at"] = time.time()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _initial_question_stage() -> str:
    stage = str(os.getenv("SKILLS_AGENT_CURRICULUM_INITIAL_STAGE", "") or "").strip()
    return stage if stage in CURRICULUM_STAGES else GUIDED_BOOTSTRAP


def _default_question_state() -> dict[str, Any]:
    return {
        "stage": _initial_question_stage(),
        "effective_accuracy_ema": None,
        "guided_pass_streak": 0,
        "guided_pass_count": 0,
        "unguided_pass_streak": 0,
        "unguided_pass_count": 0,
        "zero_accuracy_streak": 0,
        "groups_seen": 0,
        "groups_seen_without_plan": 0,
        "last_transition_epoch": None,
        "last_transition_group_step": None,
        "last_transition_reason": None,
        "last_effective_accuracy": None,
        "last_effective_accuracy_source": None,
        "last_group_complete": None,
        "last_epoch_id": None,
        "last_question_group_step": None,
        "last_summary_path": None,
    }


def _normalize_stage(value: Any) -> str:
    stage = str(value or "").strip()
    return stage if stage in CURRICULUM_STAGES else GUIDED_BOOTSTRAP


def _stage_id(stage: str | None) -> int:
    return int(STAGE_TO_ID.get(_normalize_stage(stage), 0))


def _max_stage(left: str | None, right: str | None) -> str:
    left_stage = _normalize_stage(left)
    right_stage = _normalize_stage(right)
    return left_stage if _stage_id(left_stage) >= _stage_id(right_stage) else right_stage


def _stage_transition_met(streak: int, cumulative: int, *, streak_target: int, count_target: int) -> bool:
    return int(streak) >= int(streak_target) or int(cumulative) >= int(count_target)


def _stage_transition_epoch_eligible(
    epoch_id: int | None,
    *,
    env_name: str = "SKILLS_AGENT_CURRICULUM_STAGE_TRANSITION_MIN_EPOCH",
    default: int = 10,
) -> tuple[bool, int]:
    min_epoch = _get_env_int(
        env_name,
        default,
        minimum=0,
    )
    if epoch_id is None:
        return False, min_epoch
    return int(epoch_id) > int(min_epoch), min_epoch


def get_stage_plan_key(stage: str | None) -> str | None:
    normalized_stage = _normalize_stage(stage)
    return STAGE_TO_PLAN_KEY.get(normalized_stage)


def get_question_curriculum_info(question_id: object) -> dict[str, Any]:
    state_path = get_curriculum_state_path()
    enabled = is_curriculum_enabled() and state_path is not None
    if not enabled:
        return {
            "enabled": False,
            "state_path": str(state_path) if state_path is not None else "",
            "question_id": str(question_id),
            "stage": None,
            "stage_id": None,
            "plan_enabled": None,
            "plan_key": None,
            "reward_profile": None,
            "trainer_profile": None,
            "effective_accuracy_ema": None,
            "guided_pass_streak": None,
            "guided_pass_count": None,
            "unguided_pass_streak": None,
            "unguided_pass_count": None,
            "groups_seen": None,
            "groups_seen_without_plan": None,
        }

    state = load_curriculum_state(state_path)
    questions = state.get("questions") if isinstance(state.get("questions"), dict) else {}
    question_key = str(question_id).strip()
    question_state = questions.get(question_key, _default_question_state())
    stage = _normalize_stage(question_state.get("stage"))
    plan_key = get_stage_plan_key(stage)
    return {
        "enabled": True,
        "state_path": str(state_path),
        "question_id": question_key,
        "stage": stage,
        "stage_id": STAGE_TO_ID.get(stage),
        "plan_enabled": plan_key is not None,
        "plan_key": plan_key,
        "reward_profile": get_stage_reward_profile(stage),
        "trainer_profile": get_stage_trainer_profile(stage),
        "effective_accuracy_ema": _safe_float(question_state.get("effective_accuracy_ema")),
        "guided_pass_streak": _safe_int(question_state.get("guided_pass_streak")),
        "guided_pass_count": _safe_int(question_state.get("guided_pass_count")),
        "unguided_pass_streak": _safe_int(question_state.get("unguided_pass_streak")),
        "unguided_pass_count": _safe_int(question_state.get("unguided_pass_count")),
        "zero_accuracy_streak": _safe_int(question_state.get("zero_accuracy_streak")),
        "groups_seen": _safe_int(question_state.get("groups_seen")),
        "groups_seen_without_plan": _safe_int(question_state.get("groups_seen_without_plan")),
    }


def _compute_effective_accuracy(summary: dict[str, Any]) -> tuple[float | None, str | None]:
    judge = summary.get("judge_corrected")
    if isinstance(judge, dict):
        accuracy = _safe_float(judge.get("accuracy"))
        available_runs = _safe_int(judge.get("available_runs")) or 0
        if accuracy is not None and available_runs > 0:
            return accuracy, "judge_corrected"

    gt = summary.get("gt")
    if isinstance(gt, dict):
        accuracy = _safe_float(gt.get("accuracy"))
        if accuracy is not None:
            return accuracy, "gt"

    accuracy = _safe_float(summary.get("group_accuracy"))
    if accuracy is not None:
        return accuracy, "group_accuracy"
    return None, None


def update_curriculum_state_from_summary(
    *,
    state: dict[str, Any],
    summary: dict[str, Any],
    state_path: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    questions = state.get("questions")
    if not isinstance(questions, dict):
        questions = {}
        state["questions"] = questions

    question_id = str(summary.get("question_id") or "").strip()
    if not question_id:
        raise ValueError("group summary is missing question_id")

    question_state = dict(_default_question_state())
    previous_state = questions.get(question_id)
    if isinstance(previous_state, dict):
        question_state.update(previous_state)

    stage_before = _normalize_stage(question_state.get("stage"))
    stage_after = stage_before
    transition_reason: str | None = None
    summary_epoch_id = _safe_int(summary.get("epoch_id"))
    transition_epoch_eligible, transition_min_epoch = _stage_transition_epoch_eligible(summary_epoch_id)
    relative_transition_epoch_eligible, relative_transition_min_epoch = _stage_transition_epoch_eligible(
        summary_epoch_id,
        env_name="SKILLS_AGENT_CURRICULUM_RELATIVE_STAGE_TRANSITION_MIN_EPOCH",
        default=20,
    )

    effective_accuracy, effective_accuracy_source = _compute_effective_accuracy(summary)
    completed_runs = _safe_int(summary.get("completed_runs")) or 0
    missing_runs = _safe_int(summary.get("missing_runs")) or 0
    expected_group_size = _safe_int(summary.get("expected_group_size")) or 0
    require_full_group = _get_env_bool("SKILLS_AGENT_CURRICULUM_REQUIRE_FULL_GROUP", True)
    group_complete = (
        missing_runs <= 0
        and (expected_group_size <= 0 or completed_runs >= expected_group_size)
    )
    group_eligible = (
        effective_accuracy is not None
        and (group_complete or not require_full_group)
    )

    if group_eligible:
        question_state["groups_seen"] = int(question_state.get("groups_seen") or 0) + 1
        if stage_before != GUIDED_BOOTSTRAP:
            question_state["groups_seen_without_plan"] = int(
                question_state.get("groups_seen_without_plan") or 0
            ) + 1

        ema_alpha = _get_env_float("SKILLS_AGENT_CURRICULUM_EMA_ALPHA", 0.3, minimum=0.0)
        ema_alpha = min(ema_alpha, 1.0)
        previous_ema = _safe_float(question_state.get("effective_accuracy_ema"))
        if previous_ema is None:
            next_ema = float(effective_accuracy)
        else:
            next_ema = (1.0 - ema_alpha) * previous_ema + ema_alpha * float(effective_accuracy)
        question_state["effective_accuracy_ema"] = next_ema

        guided_threshold = _get_env_float(
            "SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_ACCURACY_THRESHOLD",
            5.0 / 6.0,
            minimum=0.0,
        )
        guided_streak_target = _get_env_int(
            "SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_STREAK",
            3,
            minimum=1,
        )
        guided_count_target = _get_env_int(
            "SKILLS_AGENT_CURRICULUM_GUIDED_DISABLE_PLAN_COUNT",
            10,
            minimum=1,
        )
        unguided_threshold = _get_env_float(
            "SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_ACCURACY_THRESHOLD",
            5.0 / 6.0,
            minimum=0.0,
        )
        unguided_streak_target = _get_env_int(
            "SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_STREAK",
            3,
            minimum=1,
        )
        unguided_count_target = _get_env_int(
            "SKILLS_AGENT_CURRICULUM_UNGUIDED_TO_RELATIVE_COUNT",
            10,
            minimum=1,
        )
        zero_accuracy_threshold = _get_env_float("SKILLS_AGENT_CURRICULUM_ZERO_ACCURACY_THRESHOLD", 0.0)

        if float(effective_accuracy) <= zero_accuracy_threshold:
            question_state["zero_accuracy_streak"] = int(
                question_state.get("zero_accuracy_streak") or 0
            ) + 1
        else:
            question_state["zero_accuracy_streak"] = 0

        if stage_before == GUIDED_BOOTSTRAP:
            if float(effective_accuracy) >= guided_threshold:
                question_state["guided_pass_streak"] = int(
                    question_state.get("guided_pass_streak") or 0
                ) + 1
                question_state["guided_pass_count"] = int(
                    question_state.get("guided_pass_count") or 0
                ) + 1
            else:
                question_state["guided_pass_streak"] = 0
            question_state["unguided_pass_streak"] = 0
            question_state["unguided_pass_count"] = int(question_state.get("unguided_pass_count") or 0)
            if _stage_transition_met(
                int(question_state["guided_pass_streak"]),
                int(question_state.get("guided_pass_count") or 0),
                streak_target=guided_streak_target,
                count_target=guided_count_target,
            ):
                if transition_epoch_eligible:
                    stage_after = UNGUIDED_CONSOLIDATION
                    transition_reason = "guided_threshold_reached_monotonic"
                else:
                    transition_reason = "warmup_epoch_gate"
        elif stage_before == UNGUIDED_CONSOLIDATION:
            question_state["guided_pass_streak"] = int(question_state.get("guided_pass_streak") or 0)
            question_state["guided_pass_count"] = int(question_state.get("guided_pass_count") or 0)
            if float(effective_accuracy) >= unguided_threshold:
                question_state["unguided_pass_streak"] = int(
                    question_state.get("unguided_pass_streak") or 0
                ) + 1
                question_state["unguided_pass_count"] = int(
                    question_state.get("unguided_pass_count") or 0
                ) + 1
            else:
                question_state["unguided_pass_streak"] = 0
            if _stage_transition_met(
                int(question_state["unguided_pass_streak"]),
                int(question_state.get("unguided_pass_count") or 0),
                streak_target=unguided_streak_target,
                count_target=unguided_count_target,
            ):
                if relative_transition_epoch_eligible:
                    stage_after = RELATIVE_REFINEMENT
                    transition_reason = "unguided_threshold_reached_monotonic"
                else:
                    transition_reason = "relative_warmup_epoch_gate"
        else:
            question_state["guided_pass_streak"] = int(question_state.get("guided_pass_streak") or 0)
            question_state["guided_pass_count"] = int(question_state.get("guided_pass_count") or 0)
            question_state["unguided_pass_streak"] = int(question_state.get("unguided_pass_streak") or 0)
            question_state["unguided_pass_count"] = int(question_state.get("unguided_pass_count") or 0)

    stage_after = _max_stage(stage_before, stage_after)

    if stage_after != stage_before:
        question_state["last_transition_epoch"] = summary_epoch_id
        question_state["last_transition_group_step"] = _safe_int(summary.get("tensorboard_group_step"))
        question_state["last_transition_reason"] = transition_reason
        question_state["zero_accuracy_streak"] = 0

    question_state["stage"] = stage_after
    question_state["last_effective_accuracy"] = effective_accuracy
    question_state["last_effective_accuracy_source"] = effective_accuracy_source
    question_state["last_group_complete"] = bool(group_complete)
    question_state["last_epoch_id"] = summary_epoch_id
    question_state["last_question_group_step"] = _safe_int(summary.get("tensorboard_group_step"))
    question_state["last_summary_path"] = str(summary_path) if summary_path is not None else None
    questions[question_id] = question_state

    reward_profile_after = get_stage_reward_profile(stage_after)
    trainer_profile_after = get_stage_trainer_profile(stage_after)
    plan_key_after = get_stage_plan_key(stage_after)
    result = {
        "question_id": question_id,
        "state_path": str(state_path),
        "enabled": True,
        "stage_before": stage_before,
        "stage_after": stage_after,
        "stage_id_after": STAGE_TO_ID.get(stage_after),
        "transition_applied": stage_after != stage_before,
        "plan_enabled_after": plan_key_after is not None,
        "plan_key_after": plan_key_after,
        "reward_profile_after": reward_profile_after,
        "trainer_profile_after": trainer_profile_after,
        "final_reward_raw_scale_after": (
            float(reward_profile_after.get("final_reward_raw_scale"))
            if isinstance(reward_profile_after, dict)
            else None
        ),
        "final_reward_group_bonus_scale_after": (
            float(reward_profile_after.get("final_reward_group_bonus_scale"))
            if isinstance(reward_profile_after, dict)
            else None
        ),
        "rollout_temperature_after": (
            float(trainer_profile_after.get("rollout_temperature"))
            if isinstance(trainer_profile_after, dict)
            else None
        ),
        "kl_loss_coef_after": (
            float(trainer_profile_after.get("kl_loss_coef"))
            if isinstance(trainer_profile_after, dict)
            else None
        ),
        "entropy_coef_after": (
            float(trainer_profile_after.get("entropy_coef"))
            if isinstance(trainer_profile_after, dict)
            else None
        ),
        "rewards_normalization_after": (
            bool(trainer_profile_after.get("rewards_normalization"))
            if isinstance(trainer_profile_after, dict)
            and trainer_profile_after.get("rewards_normalization") is not None
            else None
        ),
        "grpo_rl_adv_tanh_clip_after": (
            float(trainer_profile_after.get("grpo_rl_adv_tanh_clip"))
            if isinstance(trainer_profile_after, dict)
            and trainer_profile_after.get("grpo_rl_adv_tanh_clip") is not None
            else None
        ),
        "stage_is_guided_bootstrap_after": 1 if stage_after == GUIDED_BOOTSTRAP else 0,
        "stage_is_unguided_consolidation_after": 1 if stage_after == UNGUIDED_CONSOLIDATION else 0,
        "stage_is_relative_refinement_after": 1 if stage_after == RELATIVE_REFINEMENT else 0,
        "effective_accuracy": effective_accuracy,
        "effective_accuracy_source": effective_accuracy_source,
        "effective_accuracy_ema_after": _safe_float(question_state.get("effective_accuracy_ema")),
        "group_complete": bool(group_complete),
        "group_eligible": bool(group_eligible),
        "require_full_group": require_full_group,
        "completed_runs": completed_runs,
        "missing_runs": missing_runs,
        "expected_group_size": expected_group_size,
        "guided_pass_streak_after": int(question_state.get("guided_pass_streak") or 0),
        "guided_pass_count_after": int(question_state.get("guided_pass_count") or 0),
        "unguided_pass_streak_after": int(question_state.get("unguided_pass_streak") or 0),
        "unguided_pass_count_after": int(question_state.get("unguided_pass_count") or 0),
        "zero_accuracy_streak_after": int(question_state.get("zero_accuracy_streak") or 0),
        "groups_seen_after": int(question_state.get("groups_seen") or 0),
        "groups_seen_without_plan_after": int(question_state.get("groups_seen_without_plan") or 0),
        "transition_reason": transition_reason,
        "stage_transition_epoch_eligible": bool(transition_epoch_eligible),
        "stage_transition_min_epoch": int(transition_min_epoch),
        "relative_stage_transition_epoch_eligible": bool(relative_transition_epoch_eligible),
        "relative_stage_transition_min_epoch": int(relative_transition_min_epoch),
        "epoch_id": summary_epoch_id,
        "tensorboard_group_step": _safe_int(summary.get("tensorboard_group_step")),
    }
    return result
