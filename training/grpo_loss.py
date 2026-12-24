"""Joint loss for GRPO (RL reward) + teacher distillation batches.

The combined advantage for each token is:

    A_t = w_rl * grpo_advantage + w_distill * (teacher_logp - old_logp)

where:
  - grpo_advantage: standard GRPO advantage from environment rewards
    (error turns get -1, non-error turns get final_result + step_penalty)
  - teacher_logp - old_logp: distillation advantage from hint-augmented
    teacher model

For RL-only samples (distillation hint rejected), teacher_logp ≈ old_logp, so the
teacher advantage ≈ 0 and only GRPO gradient applies.

For distill-only samples (reward = 0), the GRPO advantage = 0 after batch-level
normalization, so only distillation gradient applies.

The combined advantage is fed into the standard PPO clipped surrogate loss.
"""

from __future__ import annotations

import os
import math
from argparse import Namespace
from collections.abc import Callable

import torch
from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
from slime.utils.ppo_utils import compute_approx_kl, compute_policy_loss


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):
        return float(default)
    return value


def _finite_count(x: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(x).sum().to(dtype=torch.float32)


def _nonfinite_count(x: torch.Tensor) -> torch.Tensor:
    return (~torch.isfinite(x)).sum().to(dtype=torch.float32)


def _nan_to_num_for_loss(x: torch.Tensor, *, abs_clip: float) -> torch.Tensor:
    clip = max(1.0, float(abs_clip))
    return torch.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip).clamp(
        min=-clip,
        max=clip,
    )


def _clamp_logprob_delta(
    log_probs: torch.Tensor,
    base_log_probs: torch.Tensor,
    *,
    abs_clip: float,
) -> torch.Tensor:
    clip = max(1.0, float(abs_clip))
    delta = (log_probs - base_log_probs).clamp(min=-clip, max=clip)
    return base_log_probs + delta


def _safe_std(x: torch.Tensor) -> torch.Tensor:
    if x.numel() <= 1:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    return x.std(unbiased=False)


def grpo_loss_function(
    args: Namespace,
    batch: dict,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combined GRPO + distillation loss function.

    This function implements the weighted combination of:
    1. Standard GRPO clipped policy gradient (reward-based)
    2. distillation teacher distillation (direction-based)

    Compatible with SLIME's custom_loss interface.
    """
    # ---- pre-computed GRPO advantages (from reward broadcast) ----
    grpo_advantages_raw = torch.cat(batch["advantages"], dim=0)
    sanitize_abs_clip = max(1.0, _env_float("GRPO_NUMERIC_SANITIZE_ABS_CLIP", 100.0))
    grpo_advantages = _nan_to_num_for_loss(grpo_advantages_raw, abs_clip=sanitize_abs_clip)
    logits_abs_clip = max(1.0, _env_float("GRPO_LOGITS_SANITIZE_ABS_CLIP", 100.0))
    logits_nonfinite_count = _nonfinite_count(logits)
    logits_for_loss = _nan_to_num_for_loss(logits, abs_clip=logits_abs_clip)

    # Read weights before optional distillation computation. When distillation is disabled, do not
    # even form teacher-old deltas: 0 * NaN is still NaN in torch.
    w_distill = _env_float("GRPO_W_DISTILL", 1.0)
    w_rl = _env_float("GRPO_W_RL", 1.0)

    old_log_probs_list = (
        batch["rollout_log_probs"] if args.use_rollout_logprobs else batch["log_probs"]
    )
    metadata_list = batch.get("metadata") or []
    replay_force_recompute_flags = [
        bool(
            isinstance(meta, dict)
            and meta.get("experience_replay_force_recompute_log_probs")
        )
        for meta in metadata_list
    ]
    if any(replay_force_recompute_flags) and args.use_rollout_logprobs:
        raise RuntimeError(
            "GRPO success replay replacement requires recomputed actor log-probs/KL. "
            "Disable --use-rollout-logprobs or set GRPO_SUCCESS_REPLAY_ENABLED=0."
        )

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)

    # ---- forward pass: new log-probs (and optional entropy) ----
    need_entropy_for_loss = args.entropy_coef != 0.0
    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits_for_loss,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=need_entropy_for_loss,
        max_seq_lens=max_seq_lens,
    )
    new_log_probs_raw = torch.cat(log_probs_and_entropy["log_probs"], dim=0)
    old_log_probs_raw = torch.cat(old_log_probs_list, dim=0)
    logprob_abs_clip = max(1.0, _env_float("GRPO_LOGPROB_SANITIZE_ABS_CLIP", 1.0e4))
    new_log_probs = _nan_to_num_for_loss(new_log_probs_raw, abs_clip=logprob_abs_clip)
    old_log_probs = _nan_to_num_for_loss(old_log_probs_raw, abs_clip=logprob_abs_clip)

    # ---- distillation teacher advantages ----
    teacher_log_probs_list = batch.get("teacher_log_probs")
    if abs(w_distill) <= 1e-12:
        teacher_advantages_raw = torch.zeros_like(grpo_advantages)
    elif teacher_log_probs_list is not None:
        device = new_log_probs.device
        teacher_advantage_parts = []
        for idx, (t, o) in enumerate(zip(teacher_log_probs_list, old_log_probs_list)):
            old_part = _nan_to_num_for_loss(o.to(device=device), abs_clip=logprob_abs_clip)
            meta = metadata_list[idx] if idx < len(metadata_list) else {}
            if (
                isinstance(meta, dict)
                and meta.get("experience_replay_zero_teacher_advantage")
            ):
                teacher_advantage_parts.append(torch.zeros_like(old_part))
            else:
                teacher_part = _nan_to_num_for_loss(t.to(device=device), abs_clip=logprob_abs_clip)
                teacher_advantage_parts.append(teacher_part - old_part)
        teacher_advantages_raw = torch.cat(teacher_advantage_parts, dim=0)
    else:
        teacher_advantages_raw = torch.zeros_like(grpo_advantages)
    teacher_advantages_raw = _nan_to_num_for_loss(
        teacher_advantages_raw,
        abs_clip=sanitize_abs_clip,
    )

    teacher_adv_tanh_clip = _env_float("GRPO_TEACHER_ADV_TANH_CLIP", 3.0)
    if teacher_adv_tanh_clip > 0.0:
        teacher_advantages = teacher_adv_tanh_clip * torch.tanh(teacher_advantages_raw / teacher_adv_tanh_clip)
    else:
        teacher_advantages = teacher_advantages_raw

    rl_adv_tanh_clip = getattr(args, "grpo_rl_adv_tanh_clip", None)
    if rl_adv_tanh_clip is None:
        rl_adv_tanh_clip = _env_float("GRPO_RL_ADV_TANH_CLIP", 0.0)
    else:
        rl_adv_tanh_clip = float(rl_adv_tanh_clip)

    if rl_adv_tanh_clip > 0.0:
        grpo_advantages_used = rl_adv_tanh_clip * torch.tanh(grpo_advantages / rl_adv_tanh_clip)
    else:
        grpo_advantages_used = grpo_advantages

    combined_advantages = w_distill * teacher_advantages + w_rl * grpo_advantages_used
    combined_advantages = _nan_to_num_for_loss(
        combined_advantages,
        abs_clip=sanitize_abs_clip,
    )

    # ---- PPO clipped policy loss ----
    ppo_kl_raw = old_log_probs - new_log_probs
    policy_log_ratio_clip = max(1.0, _env_float("GRPO_POLICY_LOG_RATIO_CLIP", 20.0))
    ppo_kl = _nan_to_num_for_loss(ppo_kl_raw, abs_clip=policy_log_ratio_clip).clamp(
        min=-policy_log_ratio_clip,
        max=policy_log_ratio_clip,
    )
    pg_loss_token, pg_clipfrac = compute_policy_loss(
        ppo_kl,
        combined_advantages,
        args.eps_clip,
        args.eps_clip_high,
    )
    pg_loss_token = _nan_to_num_for_loss(pg_loss_token, abs_clip=sanitize_abs_clip * 100.0)
    pg_loss = sum_of_sample_mean(pg_loss_token)
    pg_clipfrac = sum_of_sample_mean(pg_clipfrac)
    ppo_kl_mean = sum_of_sample_mean(ppo_kl)

    # ---- entropy ----
    if need_entropy_for_loss:
        entropy = _nan_to_num_for_loss(
            torch.cat(log_probs_and_entropy["entropy"], dim=0),
            abs_clip=sanitize_abs_clip,
        )
        entropy_loss = sum_of_sample_mean(entropy)
    else:
        with torch.no_grad():
            _, ent_data = get_log_probs_and_entropy(
                logits_for_loss,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                with_entropy=True,
                max_seq_lens=max_seq_lens,
            )
            entropy_loss = sum_of_sample_mean(
                _nan_to_num_for_loss(
                    torch.cat(ent_data["entropy"], dim=0),
                    abs_clip=sanitize_abs_clip,
                )
            )

    loss = pg_loss - args.entropy_coef * entropy_loss

    # ---- KL loss (ref model regularisation) ----
    kl_loss = torch.tensor(0.0, device=logits.device)
    if args.use_kl_loss and batch.get("ref_log_probs") is not None:
        ref_log_probs = _nan_to_num_for_loss(
            torch.cat(batch["ref_log_probs"], dim=0),
            abs_clip=logprob_abs_clip,
        )
        new_log_probs_for_kl = new_log_probs.clamp(
            min=-logprob_abs_clip,
            max=logprob_abs_clip,
        )
        ref_log_probs_for_kl = ref_log_probs.clamp(
            min=-logprob_abs_clip,
            max=logprob_abs_clip,
        )
        kl_log_ratio_clip = max(1.0, _env_float("GRPO_KL_LOG_RATIO_CLIP", 20.0))
        new_log_probs_for_kl = _clamp_logprob_delta(
            new_log_probs_for_kl,
            ref_log_probs_for_kl,
            abs_clip=kl_log_ratio_clip,
        )
        kl = compute_approx_kl(
            new_log_probs_for_kl,
            ref_log_probs_for_kl,
            kl_loss_type=args.kl_loss_type,
        )
        kl = _nan_to_num_for_loss(kl, abs_clip=10.0)
        kl_loss = sum_of_sample_mean(kl)
        loss = loss + args.kl_loss_coef * kl_loss

    if new_log_probs.numel() == 0:
        loss = loss + 0 * logits_for_loss.sum()

    # ---- rollout vs train log-prob drift (monitoring) ----
    train_rollout_logprob_abs_diff = None
    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_lp = _nan_to_num_for_loss(
            torch.cat(batch["rollout_log_probs"], dim=0),
            abs_clip=logprob_abs_clip,
        )
        train_rollout_logprob_abs_diff = sum_of_sample_mean(
            (old_log_probs - rollout_lp).abs()
        )

    # ---- metrics ----
    reported_loss: dict[str, torch.Tensor] = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl_mean.clone().detach(),
        # GRPO+distillation specific metrics
        "grpo_adv_mean": grpo_advantages.mean().clone().detach(),
        "grpo_adv_std": _safe_std(grpo_advantages).clone().detach(),
        "grpo_adv_used_mean": grpo_advantages_used.mean().clone().detach(),
        "grpo_adv_used_std": _safe_std(grpo_advantages_used).clone().detach(),
        "teacher_adv_raw_mean": teacher_advantages_raw.mean().clone().detach(),
        "teacher_adv_raw_std": _safe_std(teacher_advantages_raw).clone().detach(),
        "teacher_adv_mean": teacher_advantages.mean().clone().detach(),
        "teacher_adv_std": _safe_std(teacher_advantages).clone().detach(),
        "combined_adv_mean": combined_advantages.mean().clone().detach(),
        "combined_adv_std": _safe_std(combined_advantages).clone().detach(),
        "numeric_grpo_adv_nonfinite": _nonfinite_count(grpo_advantages_raw).to(device=logits.device),
        "numeric_new_logprob_nonfinite": _nonfinite_count(new_log_probs_raw).to(device=logits.device),
        "numeric_old_logprob_nonfinite": _nonfinite_count(old_log_probs_raw).to(device=logits.device),
        "numeric_ppo_kl_nonfinite": _nonfinite_count(ppo_kl_raw).to(device=logits.device),
        "numeric_logits_nonfinite": logits_nonfinite_count.to(device=logits.device),
        "numeric_logits_abs_clip": torch.tensor(logits_abs_clip, device=logits.device),
        "numeric_policy_log_ratio_clip": torch.tensor(policy_log_ratio_clip, device=logits.device),
        "numeric_kl_log_ratio_clip": torch.tensor(
            _env_float("GRPO_KL_LOG_RATIO_CLIP", 20.0),
            device=logits.device,
        ),
        "w_rl": torch.tensor(w_rl, device=logits.device),
        "w_distill": torch.tensor(w_distill, device=logits.device),
        "teacher_adv_tanh_clip": torch.tensor(teacher_adv_tanh_clip, device=logits.device),
        "grpo_rl_adv_tanh_clip": torch.tensor(rl_adv_tanh_clip, device=logits.device),
        "experience_replay_sample_count": torch.tensor(
            sum(
                1
                for meta in metadata_list
                if isinstance(meta, dict) and meta.get("experience_replay")
            ),
            device=logits.device,
            dtype=torch.float32,
        ),
        "experience_replay_zero_teacher_advantage_count": torch.tensor(
            sum(
                1
                for meta in metadata_list
                if isinstance(meta, dict)
                and meta.get("experience_replay_zero_teacher_advantage")
            ),
            device=logits.device,
            dtype=torch.float32,
        ),
    }
    if train_rollout_logprob_abs_diff is not None:
        reported_loss["train_rollout_logprob_abs_diff"] = (
            train_rollout_logprob_abs_diff.clone().detach()
        )
    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    return loss, reported_loss
