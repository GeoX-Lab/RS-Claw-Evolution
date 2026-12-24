import argparse
import queue
import threading
import time
from types import SimpleNamespace

from api_server_base import APIServerBase
from slime.utils.logging_utils import configure_logger


def parse_args():
    parser = argparse.ArgumentParser(description="OpenClaw proxy for pure inference / benchmark runs.")
    parser.add_argument("--hf-checkpoint", required=True, help="HF checkpoint path used for tokenizer/template setup.")
    parser.add_argument("--backend-host", default="127.0.0.1", help="Backend SGLang host.")
    parser.add_argument("--backend-port", type=int, default=4140, help="Backend SGLang port.")
    parser.add_argument(
        "--chat-context-limit",
        type=int,
        default=32768,
        help="Context length exposed to the proxy for prompt truncation protection.",
    )
    return parser.parse_args()


def build_server_args(cli_args):
    context_limit = int(cli_args.chat_context_limit)
    return SimpleNamespace(
        hf_checkpoint=cli_args.hf_checkpoint,
        sglang_router_ip=cli_args.backend_host,
        sglang_router_port=cli_args.backend_port,
        prm_enable=False,
        prm_m=1,
        prm_temperature=0.0,
        prm_max_new_tokens=0,
        prm_router_ip=None,
        prm_router_port=None,
        prm_model_path=None,
        distill_topk=0,
        sglang_context_length=context_limit,
        rollout_max_context_len=context_limit,
        eval_max_context_len=context_limit,
        context_length=context_limit,
        max_seq_len=context_limit,
        seq_length=context_limit,
        max_position_embeddings=context_limit,
    )


def main():
    cli_args = parse_args()
    configure_logger()

    output_queue: queue.Queue = queue.Queue(maxsize=1024)
    submission_enabled = threading.Event()
    submission_enabled.set()

    server = APIServerBase(
        args=build_server_args(cli_args),
        output_queue=output_queue,
        submission_enabled=submission_enabled,
    )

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
