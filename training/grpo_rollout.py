"""Rollout bridge for GRPO + distillation combined training.

This module provides the rollout function that connects the GrpoAPIServer
(which collects training samples from the OpenClaw environment) with the
SLIME training framework.

The server runs as a FastAPI proxy between OpenClaw and the SGLang inference
engine.  Training samples are buffered per-session and flushed with final
reward backfill when the session ends.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import importlib
import json
import os
import queue
import random
import threading
import time
from pathlib import Path

from slime.rollout.base_types import RolloutFnTrainOutput
from slime.rollout.sglang_rollout import eval_rollout
from slime.utils.async_utils import run
from slime.utils.types import Sample

_global_worker = None
_worker_lock = threading.Lock()


def _get_env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_env_bool_any(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        raw = os.getenv(name)
        if raw is not None:
            return raw.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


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


def _load_grpo_api_server_class():
    """Import the API server lazily to avoid rollout-module import-time failures."""
    module = importlib.import_module("grpo_api_server")
    server_cls = getattr(module, "GrpoAPIServer", None)
    if server_cls is None:
        candidate_names = [name for name in dir(module) if "APIServer" in name or "ApiServer" in name]
        raise ImportError(
            "grpo_api_server does not export GrpoAPIServer. "
            f"Available API-like names: {candidate_names}"
        )
    return server_cls


def _load_json_file(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json_file(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sample_index(sample: Sample) -> int:
    index = getattr(sample, "index", None)
    try:
        return int(index)
    except (TypeError, ValueError):
        return -1


def _sample_train_metadata(sample: Sample) -> dict:
    metadata = getattr(sample, "train_metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _sample_turn_number(sample: Sample) -> int:
    metadata = _sample_train_metadata(sample)
    for key in ("turn", "turn_num", "session_turn_num"):
        try:
            return int(metadata.get(key))
        except (TypeError, ValueError):
            continue
    return 1_000_000_000


def _build_episode_rank_by_session(flat_samples: list[Sample]) -> dict[str, int]:
    """Assign stable per-drain episode ranks from first appearance in index order."""
    rank_by_session: dict[str, int] = {}
    for sample in sorted(flat_samples, key=_sample_index):
        metadata = _sample_train_metadata(sample)
        session_id = str(metadata.get("session_id") or "")
        if session_id and session_id not in rank_by_session:
            rank_by_session[session_id] = len(rank_by_session)
    return rank_by_session


def _sample_episode_rank(sample: Sample, rank_by_session: dict[str, int]) -> int:
    metadata = _sample_train_metadata(sample)
    try:
        return int(metadata.get("group_episode_rank"))
    except (TypeError, ValueError):
        pass
    session_id = str(metadata.get("session_id") or "")
    if session_id:
        return rank_by_session.get(session_id, 1_000_000_000)
    return 1_000_000_000


def _turn_bucket_counts(flat_samples: list[Sample]) -> collections.Counter[int]:
    return collections.Counter(_sample_turn_number(sample) for sample in flat_samples)


def _batch_order_summary_metrics(
    flat_samples: list[Sample],
    *,
    mode: str,
) -> dict[str, float]:
    if mode == "index":
        return {}
    buckets = _turn_bucket_counts(flat_samples)
    finite_turns = [turn for turn in buckets if turn < 1_000_000_000]
    session_ids = {
        str(_sample_train_metadata(sample).get("session_id") or "")
        for sample in flat_samples
    }
    session_ids.discard("")
    bucket_sizes = [buckets[turn] for turn in finite_turns]
    return {
        "batch_order/enabled": 1.0,
        "batch_order/turn_aligned_enabled": 1.0 if mode == "turn_aligned" else 0.0,
        "batch_order/random_all_turn_enabled": 1.0 if mode == "random_all_turn" else 0.0,
        "batch_order/sample_count": float(len(flat_samples)),
        "batch_order/episode_count": float(len(session_ids)),
        "batch_order/max_turn": float(max(finite_turns) if finite_turns else 0),
        "batch_order/min_turn_bucket_size": float(min(bucket_sizes) if bucket_sizes else 0),
        "batch_order/max_turn_bucket_size": float(max(bucket_sizes) if bucket_sizes else 0),
    }


def _log_batch_order_summary(flat_samples: list[Sample], *, mode: str, seed: int | None = None):
    if not _get_env_bool_any(
        (
            "GRPO_BATCH_ORDER_LOG",
            "GRPO_TURN_ALIGNED_BATCH_ORDER_LOG",
            "GRPO_RANDOM_TURN_BATCH_ORDER_LOG",
        ),
        False,
    ):
        return
    buckets = _turn_bucket_counts(flat_samples)
    bucket_preview = {
        int(turn): int(count)
        for turn, count in sorted(buckets.items())[:20]
    }
    first_samples = []
    for sample in flat_samples[:30]:
        metadata = _sample_train_metadata(sample)
        first_samples.append(
            {
                "turn": _sample_turn_number(sample),
                "session_id": str(metadata.get("session_id") or "")[:24],
                "index": _sample_index(sample),
            }
        )
    seed_text = "" if seed is None else f", seed={seed}"
    print(
        "[GRPO Worker] batch order "
        f"mode={mode}{seed_text}: sample_count={len(flat_samples)}, "
        f"turn_buckets={bucket_preview}, first_samples={first_samples}",
        flush=True,
    )


def _apply_batch_ordering(
    flat_samples: list[Sample],
    *,
    active_group_id: int | None,
) -> tuple[str, dict[str, float]]:
    """Order drained turn samples before SLIME slices them into optimizer steps.

    Default behavior intentionally remains the historical index order.
    """
    random_all_turn = _get_env_bool_any(
        (
            "GRPO_RANDOM_ALL_TURN_BATCH_ORDER",
            "GRPO_RANDOM_TURN_BATCH_ORDER",
            "GRPO_SHUFFLE_TURN_BATCH_ORDER",
            "GRPO_SHUFFLE_BATCH_ORDER",
        ),
        False,
    )
    turn_aligned = _get_env_bool("GRPO_TURN_ALIGNED_BATCH_ORDER", False)

    if random_all_turn:
        flat_samples.sort(key=_sample_index)
        seed_base = _get_env_int("GRPO_RANDOM_TURN_BATCH_ORDER_SEED", 0)
        index_component = sum((idx + 1) * max(_sample_index(sample), 0) for idx, sample in enumerate(flat_samples))
        group_component = 0 if active_group_id is None else int(active_group_id) * 1_000_003
        seed = int(seed_base + group_component + index_component + len(flat_samples) * 97)
        rng = random.Random(seed)
        rng.shuffle(flat_samples)
        _log_batch_order_summary(flat_samples, mode="random_all_turn", seed=seed)
        return "random_all_turn", _batch_order_summary_metrics(flat_samples, mode="random_all_turn")

    if turn_aligned:
        rank_by_session = _build_episode_rank_by_session(flat_samples)
        flat_samples.sort(
            key=lambda sample: (
                _sample_turn_number(sample),
                _sample_episode_rank(sample, rank_by_session),
                _sample_index(sample),
            )
        )
        _log_batch_order_summary(flat_samples, mode="turn_aligned")
        return "turn_aligned", _batch_order_summary_metrics(flat_samples, mode="turn_aligned")

    flat_samples.sort(key=_sample_index)
    return "index", {}


def get_global_worker(args, data_buffer):
    global _global_worker
    with _worker_lock:
        if _global_worker is None or not _global_worker.worker_thread.is_alive():
            _global_worker = AsyncRolloutWorker(args, data_buffer)
            _global_worker.start()
        return _global_worker


def stop_global_worker():
    global _global_worker
    with _worker_lock:
        if _global_worker is not None:
            _global_worker.stop()
            _global_worker = None


class AsyncRolloutWorker:
    """Manages the GRPO API server and collects training samples."""

    def __init__(self, args, data_buffer):
        self.args = args
        self.data_buffer = data_buffer
        self.running = True
        self.worker_started_at = time.time()
        self.output_queue = queue.Queue(maxsize=100000)
        self._completed_buffer = collections.deque()
        self.worker_thread = None
        self._submission_enabled = threading.Event()
        self._purge_record_files_on_pause = os.getenv("OPENCLAW_PURGE_RECORD_FILES_ON_PAUSE", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        server_cls = _load_grpo_api_server_class()
        self._server = server_cls(
            args=args,
            output_queue=self.output_queue,
            submission_enabled=self._submission_enabled,
        )
        epoch_sync_dir_raw = os.getenv("GRPO_EPOCH_SYNC_DIR", "").strip()
        self.epoch_sync_dir = Path(epoch_sync_dir_raw).expanduser() if epoch_sync_dir_raw else None
        if self.epoch_sync_dir is not None:
            self.epoch_sync_dir.mkdir(parents=True, exist_ok=True)
        self._last_consumed_epoch_end_id = 0
        self._ignored_stale_epoch_ids: set[int] = set()
        self.group_sync_enabled = _get_env_bool("GRPO_GROUP_SYNC_ENABLED", False)
        self.epoch_end_force_flush_idle_seconds = _get_env_float(
            "GRPO_EPOCH_END_FORCE_FLUSH_IDLE_SECONDS",
            5.0,
            minimum=0.0,
        )

    async def continuous_worker_loop(self):
        """Keepalive loop. Data production is request-driven in FastAPI."""
        while self.running:
            await asyncio.sleep(1.0)

    def worker_thread_func(self):
        asyncio.run(self.continuous_worker_loop())

    def start(self):
        self._server.start()
        if self.worker_thread is None or not self.worker_thread.is_alive():
            self.worker_thread = threading.Thread(
                target=self.worker_thread_func, daemon=True
            )
            self.worker_thread.start()

    def stop(self):
        self.running = False
        self._submission_enabled.clear()
        self._server.stop()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5)

    def pause_submission(self):
        if self._submission_enabled.is_set():
            self._submission_enabled.clear()
            if self._purge_record_files_on_pause:
                self._server.purge_record_files()
            print("[GRPO Worker] submission paused")

    def resume_submission(self):
        if not self._submission_enabled.is_set():
            self._submission_enabled.set()
            print("[GRPO Worker] submission resumed")

    def get_completed_groups(self, max_items: int | None = None) -> list[tuple]:
        completed = []
        while self._completed_buffer and (max_items is None or len(completed) < max_items):
            completed.append(self._completed_buffer.popleft())
        while max_items is None or len(completed) < max_items:
            try:
                completed.append(self.output_queue.get_nowait())
            except queue.Empty:
                break
        return completed

    def get_queue_size(self) -> int:
        return self.output_queue.qsize()

    def get_epoch_end_request_id(self) -> int | None:
        if self.epoch_sync_dir is None:
            return None
        control = _load_json_file(self.epoch_sync_dir / "control.json")
        try:
            updated_at = float(control.get("updated_at", 0.0) or 0.0)
        except (TypeError, ValueError):
            updated_at = 0.0
        if control.get("status") != "ending":
            return None
        try:
            epoch_id = int(control.get("epoch_id", 0))
        except (TypeError, ValueError):
            return None
        if updated_at and updated_at < self.worker_started_at:
            if epoch_id not in self._ignored_stale_epoch_ids:
                print(
                    f"[GRPO Worker] ignoring stale epoch_end signal for epoch={epoch_id} "
                    f"(updated_at={updated_at:.3f} < worker_started_at={self.worker_started_at:.3f})",
                    flush=True,
                )
                self._ignored_stale_epoch_ids.add(epoch_id)
            return None
        if epoch_id <= self._last_consumed_epoch_end_id:
            return None
        return epoch_id

    def get_stop_request_id(self) -> int | None:
        if self.epoch_sync_dir is None:
            return None
        control = _load_json_file(self.epoch_sync_dir / "control.json")
        if str(control.get("status", "")).strip().lower() != "stop_requested":
            return None
        try:
            return int(control.get("epoch_id", 0))
        except (TypeError, ValueError):
            return None

    def mark_epoch_end_consumed(self, epoch_id: int):
        self._last_consumed_epoch_end_id = max(self._last_consumed_epoch_end_id, int(epoch_id))

    def write_epoch_error(self, epoch_id: int, *, error_type: str, message: str, extra: dict | None = None):
        if self.epoch_sync_dir is None:
            return
        payload = {
            "epoch_id": int(epoch_id),
            "timestamp": time.time(),
            "status": "error",
            "error_type": str(error_type),
            "message": str(message),
        }
        if extra:
            payload.update(extra)
        _write_json_file(self.epoch_sync_dir / f"epoch_{int(epoch_id):06d}.error.json", payload)


async def _drain_output_queue(
    args, worker: AsyncRolloutWorker
) -> tuple[list[list[Sample]], dict | None]:
    """Collect samples until we reach rollout_batch_size or finish one group in group-sync mode."""
    target_data_size = args.rollout_batch_size
    group_sync_enabled = bool(getattr(worker, "group_sync_enabled", False))
    flat_samples: list[Sample] = []

    start = time.time()
    last_progress = start
    epoch_end_flush_id: int | None = None
    epoch_end_seen_at: float | None = None
    stop_request_id: int | None = None
    active_group_id: int | None = None
    spillover_group_count = 0
    dropped_spillover_samples = 0

    while True:
        remaining_slots = None if group_sync_enabled else max(target_data_size - len(flat_samples), 1)
        completed = worker.get_completed_groups(max_items=remaining_slots)
        if completed:
            last_progress = time.time()
            for group_id, group in completed:
                if group_sync_enabled:
                    if active_group_id is None:
                        active_group_id = int(group_id)
                        print(
                            f"[GRPO Worker] group-sync draining group_id={active_group_id}",
                            flush=True,
                        )
                    if int(group_id) != active_group_id:
                        spillover_group_count += 1
                        dropped_spillover_samples += sum(
                            1 for sample in group if sample.status != Sample.Status.ABORTED
                        )
                        print(
                            f"[GRPO Worker] dropped spillover group_id={group_id} while active_group_id={active_group_id}",
                            flush=True,
                        )
                        continue
                for sample in group:
                    if sample.status != Sample.Status.ABORTED:
                        flat_samples.append(sample)

        epoch_end_request_id = worker.get_epoch_end_request_id()
        stop_request_id = worker.get_stop_request_id()
        if epoch_end_request_id is not None and epoch_end_seen_at is None:
            epoch_end_seen_at = time.time()
            print(
                f"[GRPO Worker] observed epoch_end signal for epoch={epoch_end_request_id}",
                flush=True,
            )
        if (
            stop_request_id is not None
            and not flat_samples
            and worker.get_queue_size() == 0
            and worker._server.is_epoch_idle()
        ):
            print(
                f"[GRPO Worker] observed stop request id={stop_request_id}; returning without new samples",
                flush=True,
            )
            break
        if group_sync_enabled and active_group_id is not None:
            flush_ready = (
                worker._server.is_group_sync_flush_ready()
                if hasattr(worker._server, "is_group_sync_flush_ready")
                else worker._server.is_epoch_idle()
            )
            if worker.get_queue_size() == 0 and flush_ready:
                print(
                    f"[GRPO Worker] group-sync flush for group_id={active_group_id} "
                    f"with sample_count={len(flat_samples)}",
                    flush=True,
                )
                if epoch_end_request_id is not None:
                    epoch_end_flush_id = epoch_end_request_id
                    worker.mark_epoch_end_consumed(epoch_end_request_id)
                break

        if (
            not group_sync_enabled
            and epoch_end_request_id is not None
            and flat_samples
            and worker.get_queue_size() == 0
            and worker._server.is_epoch_idle()
            and len(flat_samples) >= target_data_size
        ):
            epoch_end_flush_id = epoch_end_request_id
            worker.mark_epoch_end_consumed(epoch_end_request_id)
            print(
                f"[GRPO Worker] epoch_end flush for epoch={epoch_end_request_id} "
                f"with full batch size={len(flat_samples)}",
                flush=True,
            )
            break

        if time.time() - last_progress > 30:
            if group_sync_enabled:
                active_group_text = "none" if active_group_id is None else str(active_group_id)
                print(
                    f"[GRPO Worker] waiting for group-sync samples: "
                    f"group_id={active_group_text}, sample_count={len(flat_samples)}, "
                    f"queue={worker.get_queue_size()}",
                    flush=True,
                )
            else:
                print(
                    f"[GRPO Worker] waiting for turns (samples): "
                    f"{len(flat_samples)}/{target_data_size}, "
                    f"queue={worker.get_queue_size()}",
                    flush=True,
                )
            last_progress = time.time()

        if (
            not group_sync_enabled
            and epoch_end_request_id is not None
            and flat_samples
            and worker.get_queue_size() == 0
            and worker._server.is_epoch_idle()
        ):
            epoch_end_flush_id = epoch_end_request_id
            worker.mark_epoch_end_consumed(epoch_end_request_id)
            print(
                f"[GRPO Worker] epoch_end flush for epoch={epoch_end_request_id} "
                f"with partial batch size={len(flat_samples)}",
                flush=True,
            )
            break

        force_flush_idle_seconds = getattr(worker, "epoch_end_force_flush_idle_seconds", 0.0)
        if (
            not group_sync_enabled
            and epoch_end_request_id is not None
            and flat_samples
            and worker.get_queue_size() == 0
            and force_flush_idle_seconds > 0.0
            and epoch_end_seen_at is not None
            and (time.time() - max(last_progress, epoch_end_seen_at)) >= force_flush_idle_seconds
        ):
            epoch_end_flush_id = epoch_end_request_id
            worker.mark_epoch_end_consumed(epoch_end_request_id)
            print(
                f"[GRPO Worker] epoch_end force-flush for epoch={epoch_end_request_id} "
                f"with partial batch size={len(flat_samples)} after "
                f"{time.time() - max(last_progress, epoch_end_seen_at):.2f}s idle",
                flush=True,
            )
            break

        if (
            epoch_end_request_id is not None
            and not flat_samples
            and worker.get_queue_size() == 0
            and worker._server.is_epoch_idle()
        ):
            worker.mark_epoch_end_consumed(epoch_end_request_id)
            epoch_end_flush_id = epoch_end_request_id
            print(
                f"[GRPO Worker] epoch_end empty flush for epoch={epoch_end_request_id}; "
                "returning control metrics without training samples",
                flush=True,
            )
            break

        if not group_sync_enabled and len(flat_samples) >= target_data_size:
            break

        if group_sync_enabled or len(flat_samples) < target_data_size:
            await asyncio.sleep(0.05)

    # We only take up to target_data_size turns for this batch.
    # Leave any excess in the queue (or we could keep them, but SLIME expects predictable sizing).
    # Wait, any excess currently appended to flat_samples will just be passed along to this batch.
    # Megatron can handle var-sized batches, but let's just pass them all in this chunk.

    # Default remains historical index order. Optional order experiments only
    # change the within-drain sample order before SLIME slices optimizer steps.
    batch_order_mode, batch_order_metrics = _apply_batch_ordering(
        flat_samples,
        active_group_id=active_group_id,
    )

    # SLIME expects data as list[list[Sample]] (originally to represent groups of n_samples_per_prompt).
    # Since our GRPO grouping is handled natively by `sample.group_index`, we can just wrap each sample in a list.
    data = [[s] for s in flat_samples]

    print(
        f"[GRPO Worker] drained {len(data)} groups "
        f"in {time.time() - start:.2f}s (batch_order={batch_order_mode})",
        flush=True,
    )
    control_metrics = None
    if epoch_end_flush_id is not None:
        control_metrics = {
            "epoch_sync/epoch_end": 1.0,
            "epoch_sync/epoch_id": float(epoch_end_flush_id),
            "epoch_sync/flushed_samples": float(len(flat_samples)),
        }
        if not flat_samples:
            control_metrics["epoch_sync/empty_flush"] = 1.0
    if stop_request_id is not None and not flat_samples:
        control_metrics = dict(control_metrics or {})
        control_metrics["trainer/stop_requested"] = 1.0
        control_metrics["trainer/stop_request_id"] = float(stop_request_id)
    if group_sync_enabled:
        control_metrics = dict(control_metrics or {})
        if active_group_id is not None:
            control_metrics["group_sync/enabled"] = 1.0
            control_metrics["group_sync/sample_count"] = float(len(flat_samples))
        if spillover_group_count:
            control_metrics["group_sync/spillover_groups_dropped"] = float(spillover_group_count)
            control_metrics["group_sync/spillover_samples_dropped"] = float(dropped_spillover_samples)
    if batch_order_metrics:
        control_metrics = dict(control_metrics or {})
        control_metrics.update(batch_order_metrics)
    return data, control_metrics


def generate_rollout_grpo(args, rollout_id, data_buffer, evaluation=False):
    """Main entry point for SLIME rollout framework.

    This function is registered via:
      --rollout-function-path grpo_rollout.generate_rollout_grpo
    """
    worker = get_global_worker(args, data_buffer)

    if evaluation:
        eval_output, _ = run(eval_rollout(args, rollout_id))
        return eval_output

    worker._server.reset_eval_scores()
    worker.resume_submission()
    completed_samples, control_metrics = run(_drain_output_queue(args, worker))
    worker.pause_submission()

    extra_metrics = dict(control_metrics or {})
    eval_scores = worker._server.drain_eval_scores()
    if eval_scores:
        extra_metrics["rollout/eval_score_mean"] = sum(eval_scores) / len(eval_scores)
        extra_metrics["rollout/eval_score_count"] = float(len(eval_scores))
        print(
            f"[GRPO Worker] eval_score="
            f"{extra_metrics['rollout/eval_score_mean']:.4f} "
            f"(n={len(eval_scores)})",
            flush=True,
        )

    return RolloutFnTrainOutput(
        samples=completed_samples, metrics=extra_metrics or None
    )


atexit.register(stop_global_worker)
