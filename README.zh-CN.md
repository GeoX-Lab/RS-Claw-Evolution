# RS-Claw-Evolution

[English](README.md) | 简体中文

论文官方代码发布：

> **RS-Claw-Evolution: Environment-Feedback-Driven Evolution for Lightweight Remote Sensing Agents in Long-Horizon Tasks**
> Kai Ouyang, Dongyang Hou, Liangtian Liu, Zeyuan Wang, Ziyu Li, Chengfu Liu, Zichao Tang, Xuezhi Cui, Shengwu Ouyang, Wentao Yang, Hanwen Yu, Haifeng Li
> IEEE Transactions on Geoscience and Remote Sensing
> DOI: [10.1109/TGRS.2026.3755937](https://doi.org/10.1109/TGRS.2026.3755937)

本仓库对应论文中的三阶段演化框架：

| 阶段 | 核心思路 | 代码位置 |
|---|---|---|
| **交互演化** | 智能体以可执行 Python（CodeAct）而非 JSON 工具调用来行动，长文件路径与中间状态留在解释器里，不再反复写回上下文。 | `skills_agent/`、`agent/tools/` |
| **经验演化** | 事后提示（hindsight hint）引导教师采样 + 拒绝采样 + 事实性过滤 + **错误轮次掩码** SFT，让失败反馈与恢复行为进入监督，同时不模仿错误动作。 | `skills_agent/convert_rollout_to_sft.py`、`training/` |
| **决策演化** | 以 **多维环境反馈奖励（MEFR）** 与 **轮次级优势保护（TAP）** 改造 GRPO，解决长程任务的信用分配问题。 | `training/grpo_api_server.py`、`gt_dataflow_utils.py` |

> **本仓库是最简参考实现。** 只保留把三阶段跑通所必需的代码：CodeAct 外壳与五个工具 kit、
> SFT 数据构建链、GRPO 的奖励/损失/rollout，以及唯一的评测入口
> （`skills_agent/run_benchmark_eval.sh`，由 `training/eval_single_checkpoint.sh` 调用），
> 论文中报告的所有分数都由这个入口产出。

---

## 目录结构

```
.
├── agent/                      # 遥感工具库（5 个 kit，通过 @mcp.tool 注册）
│   └── tools/{Analysis,Index,Inversion,Perception,Statistics,utils}.py
├── skills_agent/               # CodeAct 智能体外壳（是环境，不是模型）
│   ├── run_agent.py            # 主交互循环：prompt -> code -> observation -> answer
│   ├── code_executor.py        # 常驻 Python 命名空间 + earth_agent 接口
│   ├── system_prompt.py        # 渐进式工具发现提示词
│   ├── tool_registry.py        # 基于 AST 的工具文档抽取
│   ├── convert_rollout_to_sft.py  # rollout -> SFT 数据，含错误轮次掩码
│   ├── run_benchmark_eval.sh   # 纯推理评测入口
│   └── .claude/skills/         # 各 kit 的 SKILL.md 文档
├── training/                   # 数据构建、SFT / RL 启动脚本、奖励服务器
│   ├── filter_sft_with_rl_judge.py
│   ├── grpo_api_server.py       # rollout + 奖励服务器（MEFR、TAP、事实性判题）
│   ├── grpo_loss.py             # 含轮次级优势处理的 GRPO loss
│   ├── grpo_rollout.py          # 接入 slime 训练器的 rollout 函数
│   ├── api_server_base.py       # 基础 OpenAI 兼容 rollout 服务器（仅传输层）
│   ├── rollout_reward_proxy.py # SFT 数据采集用的奖励/rollout 代理（不更新梯度）
│   ├── eval_single_checkpoint.sh / eval_if_models.sh
│   └── run_qwen3_*.sh          # SFT / RL 启动脚本
└── gt_dataflow_utils.py        # 数据流抽取与进度匹配（MEFR 核心）
```

任务定义（`benchmark/`）、参考工具调用和各题影像分别来自
[opendatalab/Earth-Agent](https://github.com/opendatalab/Earth-Agent)（任务文件）与
[Earth-Bench 数据集](https://huggingface.co/datasets/Sssunset/Earth-Bench)（影像），
按下文安装步骤一起放到 `./benchmark/` 即可。

所有 shell 启动脚本都以自身位置推导仓库根目录（`REPO_ROOT`），并把每个路径暴露为可覆盖的环境变量，例如 `QWEN_ROOT`、`CKPT_ROOT`、`HF_CKPT`、`SAVE_CKPT`、`PRM_MODEL_PATH`。

`question.json` / `model_results.csv` 的字段格式见 Earth-Agent 仓库的说明。

---

## 环境安装

```bash
# 1. Python 依赖
conda create -n rsclaw-evo python=3.10 -y
conda activate rsclaw-evo
# 地理空间栈建议走 conda-forge
conda install -c conda-forge gdal rasterio opencv scikit-image pyproj -y
pip install -r requirements.txt

# 2. 第三方训练栈（只有 SFT / RL 需要）
git clone https://github.com/THUDM/slime ../slime
git clone https://github.com/NVIDIA/Megatron-LM ../Megatron-LM

# 3. 推理服务（评测用）
pip install "sglang[all]"

# 4. 基准数据
#    4a. 任务定义 + 参考工具调用 -> https://github.com/opendatalab/Earth-Agent
git clone https://github.com/opendatalab/Earth-Agent ../Earth-Agent
cp -r ../Earth-Agent/benchmark ./benchmark
cp    ../Earth-Agent/extracted_tool_calls_GT.json ./

#    4b. 各题影像（Earth-Bench）-> https://huggingface.co/datasets/Sssunset/Earth-Bench
pip install huggingface-hub
huggingface-cli download Sssunset/Earth-Bench --repo-type dataset --local-dir ./benchmark/data

# 5. 基座 / 教师模型（公开权重），默认期望放在 ./models/Qwen/ 下
#    Qwen3-4B-Instruct-2507、Qwen3-8B（学生），Qwen3-32B（提示引导的教师、PRM 与事实性判题）
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir ./models/Qwen/Qwen3-4B-Instruct-2507
huggingface-cli download Qwen/Qwen3-8B                 --local-dir ./models/Qwen/Qwen3-8B
huggingface-cli download Qwen/Qwen3-32B                --local-dir ./models/Qwen/Qwen3-32B
```

所有启动脚本都把路径暴露为可覆盖变量，`QWEN_ROOT`、`HF_CKPT`、`PRM_MODEL_PATH`、`CONDA_ENV_DIR`
等可以指向任意位置。

`config_utils` 是可选依赖。缺失时 `skills_agent/run_agent.py` 会回退到直接读取
`skills_agent/config.json`，并忽略 `.env`。

---

## 快速开始：在基准上跑智能体（不训练）

`skills_agent/config.json` 指向任意 OpenAI 兼容服务：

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

起服务后开始评测：

```bash
# 加载一个检查点（示例）
python -m sglang.launch_server --model-path /path/to/Qwen3-4B-Instruct-2507 \
    --port 30000 --context-length 32768

# AP 模式（默认），188 个可执行工作流
bash skills_agent/run_benchmark_eval.sh

# IF 模式
SKILLS_AGENT_EVAL_QUESTION_VARIANT=if bash skills_agent/run_benchmark_eval.sh

# 只跑部分题目
QUESTION_IDS="1 3 12" bash skills_agent/run_benchmark_eval.sh
```

结果写入 `skills_agent/benchmark_eval/<run_name>/`：`results_summary.json` 保存
`accuracy`、`correct_count`、`total_questions`、`error_count`；每个 `questions/q*.json`
保存完整多轮轨迹（助手代码、stdout/stderr、工具调用审计、最终答案）。

智能体只通过四个接口与环境交互，这就是论文中的渐进式工具发现协议：

```python
earth_agent.filelist(dir_path)                 # 查看任务数据
earth_agent.skill(kit)                         # 某个工具 kit 的能力
earth_agent.doc(kit, tool_name)                # 单个工具的参数说明
earth_agent.call(kit, tool_name, **kwargs)     # 执行工具
```

---

## 参考流程

下面三个阶段按参考流程组织：每一步都标出对应的脚本，可以照此顺序执行，也可以只取需要的环节。

### 阶段 0 — 数据与参考数据流

按安装步骤把 Earth-Agent 的 benchmark 放到 `./benchmark/`；`question.json` 里已经带有参考对话
（`AP` / `IF`）以及 MEFR 用来匹配 rollout 的参考数据流步骤。12 个训练任务是其中的子集，其计划提示与
真值代码存放在标注好的 `train.json` 中。

### 阶段 1 — 交互演化

这一阶段没有需要训练的参数：外壳本身（`skills_agent/run_agent.py` +
`skills_agent/code_executor.py`）就是交互范式。每个动作都是一段 Python 代码，
`earth_agent.call(...)` 的结果存放在跨轮存活的变量里，因此路径、文件列表、中间数组
不会反复序列化进上下文。观测以 `stdout` / `stderr` / 异常文本返回，违反协议的行为以
可恢复的 `[FORMAT_ERROR_RETRY]` 消息回灌，而不是直接终止回合。

### 阶段 2 — 经验演化

**（a）提示引导的教师采样。** 用 Qwen3-32B 作为教师，携带任务级事后提示，在 12 个训练任务上探索：

```bash
# 带拒绝采样地收集成功轨迹（可指定每题的目标准数）
TARGET_SUCCESS_PER_QUESTION=100 ROLLOUT_GROUP_SIZE=8 \
    bash training/collect_qwen3_32b_mid_plan_sft_data.sh
```

**（b）事实性过滤。** 由 32B 判题器丢弃“答案对但执行过的工具链支撑不住”的轨迹：

```bash
bash training/filter_sft_with_rl_judge.sh
```

**（c）错误轮次掩码。** 将 rollout 转成 SFT 数据时，把产生了环境错误的助手轮次标记为
`step_loss_mask = 0`，同时保留上下文中该轮的错误反馈与后续恢复轮次：

```bash
python skills_agent/convert_rollout_to_sft.py \
    --run-root skills_agent/sft_data_runs/<run_name> \
    --output   sft/masked.parquet \
    --mask-bad-assistant-turns
```

**（d）SFT。**

```bash
SFT_DATA=/path/to/masked.parquet NUM_GPUS=2 bash training/run_qwen3_small_sft.sh

# 消融：全轨迹监督（不做掩码）
SFT_MASK_ERROR_TURNS=0 SFT_DATA=/path/to/masked.parquet NUM_GPUS=2 \
    bash training/run_qwen3_small_sft.sh

# 消融：只用无错误的专家轨迹（Oracle SFT）
python training/generate_oracle_thought_sft.py --help
```

论文中采用的设置：2 个 epoch，全局 batch size 4，学习率 5e-6 余弦衰减到 5e-7，学生输入**不含**
计划提示。端到端管线（收集 -> 判题 -> 4B SFT -> 8B SFT）由以下脚本串起：

```bash
PIPELINE_STAGES="collect_sft_data judge_sft_data train_4b_sft train_8b_sft" \
    bash training/run_qwen3_32b_mid_plan_sft_pipeline.sh
```

### 阶段 3 — 决策演化

RL 从 SFT 检查点出发，继续在同一个真实 CodeAct 环境中 rollout。奖励由以下部分构成：

* 终局正确性（默认 `+10 / -1`）；
* **MEFR**：来自技能发现、文档阅读与数据流推进的稠密进度奖励（`gt_dataflow_utils.py`），
  并对成功轨迹施加轮次数与错误次数的惩罚；
* 针对最终答案的事实性判题；
* 对无效动作告警与过早作答的小额惩罚。

**TAP** 把“正优势轨迹中的错误轮次”和“负优势轨迹中的恢复轮次”的局部优势置零，KL 正则
部分保持不变。

```bash
bash training/run_qwen3_4b_grpo_rl_only.sh     # Qwen3-4B-Instruct-2507
bash training/run_qwen3_8b_grpo_rl_only.sh     # Qwen3-8B
```

论文中采用的设置：每个 prompt 采样 12 条轨迹，5 个 epoch，学习率 1e-6，KL 系数 0.01。

### 评测

```bash
CHECKPOINT_DIR=/path/to/hf/iter_xxx EVAL_GPU=0 TP=1 \
    bash training/eval_single_checkpoint.sh          # AP

SKILLS_AGENT_EVAL_QUESTION_VARIANT=if \
CHECKPOINT_DIR=/path/to/hf/iter_xxx EVAL_GPU=0 TP=1 \
    bash training/eval_if_models.sh                  # IF
```

默认评测协议：188 个可执行工作流，最多 25 轮，temperature 0.1，输出 4096 token，
上下文 32768，不带计划提示。论文同时报告剔除 12 个训练任务后的 176 个工作流准确率
（由 `training/eval_exclude_train_questions.py` 完成）。

---

## 主要结果（176 个留出工作流，Code 范式）

| 模型 | AP 准确率 | IF 准确率 |
|---|---:|---:|
| Qwen3-4B-Instruct（基座） | 31.8 | 35.8 |
| Qwen3-4B + SFT | 41.5 | 44.3 |
| **Qwen3-4B + SFT + RL（本文）** | **65.9** | **65.9** |
| Qwen3-8B（基座） | 19.3 | 22.7 |
| Qwen3-8B + SFT | 46.6 | 44.3 |
| Qwen3-8B + SFT + RL（本文） | 61.4 | 64.2 |
| Qwen3-32B（基座） | 43.8 | 42.6 |
| DeepSeek-V3.1 | 60.8 | 65.3 |
| GPT-5 | 71.6 | 71.0 |

完整表格、消融与错误分析见论文正文与补充材料。

---

## 引用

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

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。第三方署名（slime、Earth-Agent、Qwen3）见
[NOTICE](NOTICE)，这些项目各自遵循其原有许可证。

