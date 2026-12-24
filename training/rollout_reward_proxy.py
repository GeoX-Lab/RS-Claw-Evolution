"""Reward/rollout proxy for GRPO data-collection runs (no gradient updates).

Wraps :class:`grpo_api_server.GrpoAPIServer` behind a small FastAPI app so that a
resident SGLang backend can be used by :mod:`skills_agent.run_agent` exactly like a
policy server, while the reward/PRM/groundedness machinery runs on the proxy side.

Exposes the two endpoints the data-collection launchers poll:

* ``GET  /reward_status`` -- queue depth, pending sessions, idle flag.
* ``POST /reward_flush``  -- force grouped session evaluation and wait for idle.

Used by ``collect_qwen3_32b_plan_sft_data.sh`` and ``filter_sft_with_rl_judge.sh``;
for pure benchmark/eval runs without rewards use ``infer_only_proxy.py`` instead.
"""

import argparse
import asyncio
import queue
import threading
import time
from types import SimpleNamespace

from fastapi import Request
from fastapi.responses import JSONResponse

from grpo_api_server import GrpoAPIServer
from slime.utils.logging_utils import configure_logger


def parse_args():
    parser = argparse.ArgumentParser(
        description="GRPO reward proxy for rollout-only runs without gradient updates."
    )
    parser.add_argument("--hf-checkpoint", required=True, help="HF checkpoint path used for tokenizer/template setup.")
    parser.add_argument("--backend-host", default="127.0.0.1", help="Backend SGLang host for policy chat.")
    parser.add_argument("--backend-port", type=int, default=4140, help="Backend SGLang port for policy chat.")
    parser.add_argument("--prm-host", default="", help="SGLang host for PRM /generate requests. Defaults to backend host.")
    parser.add_argument("--prm-port", type=int, default=0, help="SGLang port for PRM /generate requests. Defaults to backend port.")
    parser.add_argument("--prm-model-path", default="", help="Tokenizer/checkpoint path for PRM prompts. Defaults to HF checkpoint.")
    parser.add_argument("--prm-m", type=int, default=1, help="Number of PRM/judge votes.")
    parser.add_argument("--prm-temperature", type=float, default=0.0, help="PRM/judge sampling temperature.")
    parser.add_argument("--prm-max-new-tokens", type=int, default=4096, help="Max new tokens for PRM/judge generations.")
    parser.add_argument("--distill-topk", type=int, default=0, help="Teacher top-k distillation size.")
    parser.add_argument(
        "--chat-context-limit",
        type=int,
        default=32768,
        help="Context length exposed to the proxy for prompt truncation protection.",
    )
    parser.add_argument(
        "--prm-context-limit",
        type=int,
        default=32768,
        help="Context length exposed to PRM prompt truncation protection.",
    )
    return parser.parse_args()


def build_server_args(cli_args):
    chat_context_limit = int(cli_args.chat_context_limit)
    prm_context_limit = int(cli_args.prm_context_limit)
    prm_host = str(cli_args.prm_host or cli_args.backend_host)
    prm_port = int(cli_args.prm_port or cli_args.backend_port)
    prm_model_path = str(cli_args.prm_model_path or cli_args.hf_checkpoint)
    return SimpleNamespace(
        hf_checkpoint=cli_args.hf_checkpoint,
        sglang_router_ip=cli_args.backend_host,
        sglang_router_port=cli_args.backend_port,
        prm_enable=True,
        prm_m=max(1, int(cli_args.prm_m)),
        prm_temperature=float(cli_args.prm_temperature),
        prm_max_new_tokens=max(1, int(cli_args.prm_max_new_tokens)),
        prm_router_ip=prm_host,
        prm_router_port=prm_port,
        prm_model_path=prm_model_path,
        distill_topk=max(0, int(cli_args.distill_topk)),
        prm_context_length=prm_context_limit,
        sglang_context_length=chat_context_limit,
        rollout_max_context_len=chat_context_limit,
        eval_max_context_len=chat_context_limit,
        context_length=chat_context_limit,
        max_seq_len=chat_context_limit,
        seq_length=chat_context_limit,
        max_position_embeddings=chat_context_limit,
    )


def add_reward_routes(server: GrpoAPIServer, output_queue: queue.Queue):
    async def reward_status():
        status = server.get_reward_eval_status()
        idle = server.is_epoch_idle()
        return JSONResponse(
            content={
                "ok": True,
                "idle": bool(idle),
                "queued_samples": int(output_queue.qsize()),
                **status,
            }
        )

    async def reward_flush(request: Request):
        timeout = float(request.query_params.get("timeout", "3600"))
        poll = float(request.query_params.get("poll", "1"))
        started = time.time()
        flushed = server._flush_pending_grouped_session_evals()
        while True:
            idle = server.is_epoch_idle()
            status = server.get_reward_eval_status()
            if idle:
                return JSONResponse(
                    content={
                        "ok": True,
                        "flushed": bool(flushed),
                        "elapsed_seconds": round(time.time() - started, 2),
                        "queued_samples": int(output_queue.qsize()),
                        **status,
                    }
                )
            if time.time() - started >= timeout:
                return JSONResponse(
                    status_code=504,
                    content={
                        "ok": False,
                        "error": "timeout_waiting_for_reward_flush",
                        "elapsed_seconds": round(time.time() - started, 2),
                        "queued_samples": int(output_queue.qsize()),
                        **status,
                    },
                )
            await asyncio.sleep(max(0.1, poll))

    server.app.add_api_route("/reward_status", reward_status, methods=["GET"])
    server.app.add_api_route("/reward_flush", reward_flush, methods=["POST", "GET"])


def main():
    cli_args = parse_args()
    configure_logger()

    output_queue: queue.Queue = queue.Queue(maxsize=100000)
    submission_enabled = threading.Event()
    submission_enabled.set()

    server = GrpoAPIServer(
        args=build_server_args(cli_args),
        output_queue=output_queue,
        submission_enabled=submission_enabled,
    )
    add_reward_routes(server, output_queue)

    server.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
