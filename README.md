# RS-Claw-Evolution

English | [简体中文](README.zh-CN.md)

Official code release for the paper:

> **RS-Claw-Evolution: Environment-Feedback-Driven Evolution for Lightweight Remote Sensing Agents in Long-Horizon Tasks**
> Kai Ouyang, Dongyang Hou, Liangtian Liu, Zeyuan Wang, Ziyu Li, Chengfu Liu, Zichao Tang, Xuezhi Cui, Shengwu Ouyang, Wentao Yang, Hanwen Yu, Haifeng Li
> IEEE Transactions on Geoscience and Remote Sensing
> DOI: [10.1109/TGRS.2026.3755937](https://doi.org/10.1109/TGRS.2026.3755937)

This repository contains the code for the three-stage evolution framework described in the paper:

| Stage | Idea | Where it lives |
|---|---|---|
| **Interaction Evolution** | Agents act with executable Python (CodeAct) instead of JSON tool calls, so long file paths and intermediate states live in the interpreter rather than in the context window. | `skills_agent/`, `agent/tools/` |
| **Experience Evolution** | Hindsight-hint-guided teacher sampling + rejection sampling + groundedness filtering + **error-turn masking** SFT, so failure feedback and recovery behaviour enter supervision without imitating the erroneous actions. | `skills_agent/convert_rollout_to_sft.py`, `training/` |
| **Decision Evolution** | GRPO with **multi-dimensional environmental-feedback rewards (MEFR)** and **turn-level advantage protection (TAP)** for long-horizon credit assignment. | `training/grpo_api_server.py`, `gt_dataflow_utils.py` |

> **This is a minimal reference implementation.** It ships only the code needed to run the three
> stages end-to-end: the CodeAct harness and its five tool kits, the SFT-data construction chain,
> the GRPO reward/loss/rollout, and one evaluation entry (`skills_agent/run_benchmark_eval.sh`,
> used by `training/eval_single_checkpoint.sh`), which produces every score reported in the paper.

---

## Repository layout

```
.
├── agent/                      # Remote-sensing tool library (5 kits, registered via @mcp.tool)
│   └── tools/{Analysis,Index,Inversion,Perception,Statistics,utils}.py
├── skills_agent/               # CodeAct agent harness (environment, not a model)
│   ├── run_agent.py            # main interaction loop: prompt -> code -> observation -> answer
│   ├── code_executor.py        # persistent Python namespace + earth_agent interface
│   ├── system_prompt.py        # progressive tool discovery prompt
│   ├── tool_registry.py        # AST-based tool doc extraction
│   ├── convert_rollout_to_sft.py  # rollout -> SFT data, with error-turn masking
│   ├── run_benchmark_eval.sh   # inference-only evaluation entry
│   └── .claude/skills/         # kit-level SKILL.md documents
├── training/                   # Data construction, SFT and RL launchers, reward server
│   ├── filter_sft_with_rl_judge.py
│   ├── grpo_api_server.py       # rollout + reward server (MEFR, TAP, groundedness judge)
│   ├── grpo_loss.py             # GRPO loss with turn-level advantage handling
│   ├── grpo_rollout.py          # rollout function bound to the slime trainer
│   ├── api_server_base.py       # base OpenAI-compatible rollout server (transport only)
│   ├── rollout_reward_proxy.py # reward/rollout proxy for SFT data collection (no gradients)
│   ├── eval_single_checkpoint.sh / eval_if_models.sh
│   └── run_qwen3_*.sh          # SFT / RL launchers
└── gt_dataflow_utils.py        # dataflow extraction and progress matching (MEFR core)
```

Task definitions (`benchmark/`), reference tool calls and per-task imagery come from
[opendatalab/Earth-Agent](https://github.com/opendatalab/Earth-Agent) (task files) and the
[Earth-Bench dataset](https://huggingface.co/datasets/Sssunset/Earth-Bench) (imagery); both are
dropped into `./benchmark/` (see Installation).

All shell launchers read the repository root from their own location (`REPO_ROOT`) and expose every path as an overridable environment variable, e.g. `QWEN_ROOT`, `CKPT_ROOT`, `HF_CKPT`, `SAVE_CKPT`, `PRM_MODEL_PATH`.

File formats of `question.json` / `model_results.csv` are documented in the Earth-Agent repository.

---

## Installation

```bash
# 1. Python deps
conda create -n rsclaw-evo python=3.10 -y
conda activate rsclaw-evo
# geospatial stack is easiest from conda-forge
conda install -c conda-forge gdal rasterio opencv scikit-image pyproj -y
pip install -r requirements.txt

# 2. Third-party training stack (only needed for SFT / RL)
git clone https://github.com/THUDM/slime ../slime
git clone https://github.com/NVIDIA/Megatron-LM ../Megatron-LM

# 3. Inference server (evaluation)
pip install "sglang[all]"

# 4. Benchmark data
#    4a. task definitions + reference tool calls -> https://github.com/opendatalab/Earth-Agent
git clone https://github.com/opendatalab/Earth-Agent ../Earth-Agent
cp -r ../Earth-Agent/benchmark ./benchmark
cp    ../Earth-Agent/extracted_tool_calls_GT.json ./

#    4b. per-task imagery (Earth-Bench) -> https://huggingface.co/datasets/Sssunset/Earth-Bench
pip install huggingface-hub
huggingface-cli download Sssunset/Earth-Bench --repo-type dataset --local-dir ./benchmark/data

# 5. Base / teacher weights (public), expected under ./models/Qwen/ by default
#    Qwen3-4B-Instruct-2507, Qwen3-8B (students), Qwen3-32B (hint-guided teacher, PRM and groundedness judge)
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir ./models/Qwen/Qwen3-4B-Instruct-2507
huggingface-cli download Qwen/Qwen3-8B                 --local-dir ./models/Qwen/Qwen3-8B
huggingface-cli download Qwen/Qwen3-32B                --local-dir ./models/Qwen/Qwen3-32B
```

Every launcher exposes its paths as overridable variables, so `QWEN_ROOT`, `HF_CKPT`,
`PRM_MODEL_PATH`, `CONDA_ENV_DIR` etc. can point anywhere.

`config_utils` is optional. When it is absent, `skills_agent/run_agent.py` falls back to reading
`skills_agent/config.json` directly and ignores `.env`.

---

## Quick start: run the agent on the benchmark (no training)

`skills_agent/config.json` points at any OpenAI-compatible endpoint:

```json
{
  "models": [
    {
      "config_name": "qwen3_4b",
      "model_type": "openai_chat",
      "model_name": "qwen3-4b",
      "api_key": "EMPTY",
      "client_args": {"base_url": "http://127.0.0.1:30000/v1"},
      "generate_args": {"chat_template_kwargs": {"enable_thinking": false},
                        "temperature": 0.1, "top_p": 0.95}
    }
  ]
}
```

Start a server, then evaluate:

```bash
# serve a checkpoint (example)
python -m sglang.launch_server --model-path /path/to/Qwen3-4B-Instruct-2507 \
    --port 30000 --context-length 32768

# AP mode (default), 188 executable workflows
bash skills_agent/run_benchmark_eval.sh

# IF mode
SKILLS_AGENT_EVAL_QUESTION_VARIANT=if bash skills_agent/run_benchmark_eval.sh

# a subset of questions
QUESTION_IDS="1 3 12" bash skills_agent/run_benchmark_eval.sh
```

Results are written to `skills_agent/benchmark_eval/<run_name>/`:
`results_summary.json` holds `accuracy`, `correct_count`, `total_questions`, `error_count`;
each `questions/q*.json` holds the full multi-turn trace (assistant code, stdout/stderr, tool
call audit, final answer).

The agent talks to the environment through four interfaces only — this is the progressive
tool-discovery protocol used in the paper:

```python
earth_agent.filelist(dir_path)                 # inspect task data
earth_agent.skill(kit)                         # capabilities of a tool kit
earth_agent.doc(kit, tool_name)                # parameter spec of one tool
earth_agent.call(kit, tool_name, **kwargs)     # execute a tool
```

---

## Reference workflow

The three stages below are laid out as a reference flow: each step names the script that implements
it, so you can follow the same order or pick only the parts you need.

### Stage 0 — data and reference dataflow

Place the Earth-Agent benchmark under `./benchmark/` as shown in Installation; `question.json`
already carries the reference dialogs (`AP` / `IF`) and the reference dataflow steps that MEFR
matches rollouts against. The 12 training tasks are a subset of it, and their plan hints and
ground-truth code live in the annotated `train.json`.

### Stage 1 — Interaction Evolution

There is nothing to train here: the harness (`skills_agent/run_agent.py` +
`skills_agent/code_executor.py`) *is* the interaction paradigm. Every action is a Python code
block; `earth_agent.call(...)` results are stored in variables that survive across turns, so
paths, file lists and intermediate arrays are never re-serialised into the context. Observations
are returned as `stdout` / `stderr` / exception text, and protocol violations are fed back as
recoverable `[FORMAT_ERROR_RETRY]` messages instead of terminating the episode.

### Stage 2 — Experience Evolution

**(a) Hint-guided teacher sampling.** A Qwen3-32B teacher explores the 12 training tasks with
task-level hindsight hints:

```bash
# collects successful episodes with rejection sampling (target count per task)
TARGET_SUCCESS_PER_QUESTION=100 ROLLOUT_GROUP_SIZE=8 \
    bash training/collect_qwen3_32b_mid_plan_sft_data.sh
```

**(b) Groundedness filtering.** A 32B judge drops episodes whose answer is right but not
supported by the executed tool chain:

```bash
bash training/filter_sft_with_rl_judge.sh
```

**(c) Error-turn masking.** Converting rollouts to SFT data marks assistant turns that produced
an environmental error with `step_loss_mask = 0`, while keeping the error feedback and the
subsequent recovery turns in the context:

```bash
python skills_agent/convert_rollout_to_sft.py \
    --run-root skills_agent/sft_data_runs/<run_name> \
    --output   sft/masked.parquet \
    --mask-bad-assistant-turns
```

**(d) SFT.**

```bash
SFT_DATA=/path/to/masked.parquet NUM_GPUS=2 bash training/run_qwen3_small_sft.sh

# ablation: full-trajectory supervision (no masking)
SFT_MASK_ERROR_TURNS=0 SFT_DATA=/path/to/masked.parquet NUM_GPUS=2 \
    bash training/run_qwen3_small_sft.sh

# ablation: error-free expert trajectories only (Oracle SFT)
python training/generate_oracle_thought_sft.py --help
```

Settings used in the paper: 2 epochs, global batch size 4, LR 5e-6 cosine-decayed to 5e-7, student input
contains **no** plan hint. The end-to-end pipeline (collect -> judge -> 4B SFT -> 8B SFT)
is wrapped by:

```bash
PIPELINE_STAGES="collect_sft_data judge_sft_data train_4b_sft train_8b_sft" \
    bash training/run_qwen3_32b_mid_plan_sft_pipeline.sh
```

### Stage 3 — Decision Evolution

RL starts from the SFT checkpoint and keeps rolling out in the same real CodeAct environment.
The reward composes:

* terminal correctness (`+10 / -1` by default),
* **MEFR**: dense progress from skill discovery, document reading and dataflow advancement
  (`gt_dataflow_utils.py`), plus turn/error penalties on successful trajectories,
* groundedness judge on the final answer,
* small penalties for invalid-action warnings and premature answers.

**TAP** zeroes the local advantage of erroneous turns in positively-advantaged trajectories and
of recovery turns in negatively-advantaged ones, leaving KL regularisation unchanged.

```bash
bash training/run_qwen3_4b_grpo_rl_only.sh     # Qwen3-4B-Instruct-2507
bash training/run_qwen3_8b_grpo_rl_only.sh     # Qwen3-8B
```

Settings used in the paper: 12 sampled trajectories per prompt, 5 epochs, LR 1e-6, KL coefficient 0.01.

### Evaluation

```bash
CHECKPOINT_DIR=/path/to/hf/iter_xxx EVAL_GPU=0 TP=1 \
    bash training/eval_single_checkpoint.sh          # AP

SKILLS_AGENT_EVAL_QUESTION_VARIANT=if \
CHECKPOINT_DIR=/path/to/hf/iter_xxx EVAL_GPU=0 TP=1 \
    bash training/eval_if_models.sh                  # IF
```

Default eval protocol: 188 executable workflows, max 25 turns, temperature 0.1, 4096 output
tokens, 32768 context, no plan hint. Accuracies are also reported on the 176 workflows that
exclude the 12 training tasks (`training/eval_exclude_train_questions.py`).

---

## Main results (176 held-out workflows, Code paradigm)

| Model | AP Acc. | IF Acc. |
|---|---:|---:|
| Qwen3-4B-Instruct (base) | 31.8 | 35.8 |
| Qwen3-4B + SFT | 41.5 | 44.3 |
| **Qwen3-4B + SFT + RL (ours)** | **65.9** | **65.9** |
| Qwen3-8B (base) | 19.3 | 22.7 |
| Qwen3-8B + SFT | 46.6 | 44.3 |
| Qwen3-8B + SFT + RL (ours) | 61.4 | 64.2 |
| Qwen3-32B (base) | 43.8 | 42.6 |
| DeepSeek-V3.1 | 60.8 | 65.3 |
| GPT-5 | 71.6 | 71.0 |

Full tables, ablations and error analysis are in the paper and the supplementary material.

---

## Citation

```bibtex
@article{ouyang2026rsclawevolution,
  title   = {RS-Claw-Evolution: Environment-Feedback-Driven Evolution for Lightweight
             Remote Sensing Agents in Long-Horizon Tasks},
  author  = {Ouyang, Kai and Hou, Dongyang and Liu, Liangtian and Wang, Zeyuan and Li, Ziyu
             and Liu, Chengfu and Tang, Zichao and Cui, Xuezhi and Ouyang, Shengwu
             and Yang, Wentao and Yu, Hanwen and Li, Haifeng},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3755937}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE). Third-party attribution (slime, Earth-Agent,
Qwen3) is listed in [NOTICE](NOTICE); those projects keep their own licenses.


