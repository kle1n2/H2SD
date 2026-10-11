<div align="center">
  <h1>H²SD：Hybrid Hindsight Self-Distillation</h1>
  <p>
    <a href="https://arxiv.org/abs/2607.18955"><img src="https://img.shields.io/badge/Paper-A42C25?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="论文"></a>&nbsp;&nbsp;
    <a href="https://github.com/kle1n2/H2SD"><img src="https://img.shields.io/badge/H2SD-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="GitHub"></a>
  </p>
  <p><a href="README.md">English</a></p>
  <p>
    <a href="#overview">📖 方法概览</a> •
    <a href="#getting-started">✨ 使用说明</a> •
    <a href="#citation">🎈 引用</a>
  </p>
</div>

<a id="overview"></a>

## 📖 方法概览

**H²SD（Hybrid Hindsight Self-Distillation，混合后见自蒸馏）**根据回答是否正确，为自教师分配不同的监督角色。结果奖励能够判断回答对错，却难以区分各个推理 token 的贡献。H²SD 同时根据验证结果选择教师的特权上下文和学生的更新方式：

- **成功回答：**将经过验证的学生回答和重述指令提供给教师。教师对原始回答的 token 打分，通过调整更新幅度细化信用分配，保留由奖励决定的更新方向；教师无需生成新的改写回答。
- **失败回答：**将验证通过的参考 hint 提供给教师，通过学生到教师的 reverse KL 蒸馏，为错误推理提供分布层面的纠正信号。

![H²SD 方法框架：成功轨迹采用 token 级信用分配，失败轨迹采用 hint 条件下的 reverse KL 纠正。](figs/h2sd-overview.png)

[论文](https://arxiv.org/abs/2607.18955)以 Qwen3-30B-A3B-Instruct-2507 为基础模型，在 Sudoku、Calcudoku 和 Arrow Maze 上取得了所比较的 RLVR 与自蒸馏方法中最高的总体准确率。本仓库实现两条路径的训练流程，并提供数学推理的数据准备和评估入口。数据集、生成的 hint 和模型权重在使用时准备。

<a id="getting-started"></a>

## ✨ 使用说明

### 安装环境

环境：Python 3.12.12、CUDA 12.8、PyTorch 2.8.0、Transformers 4.56.1、SGLang 0.5.2、Ray 2.53.0。以下命令在仓库根目录执行。

```bash
git clone https://github.com/kle1n2/H2SD.git
cd H2SD

conda env create -f environment.yml
conda activate h2sd
python -m pip install -e '.[train]' -r requirements/gpu-cu128.txt
python -m pip install -r requirements/flash-attn.txt --no-build-isolation
python -m pip check
```

FlashAttention 编译需要 CUDA toolkit 和 C/C++ 编译器。仅使用 CPU 准备数据和 hint 时，安装 `python -m pip install -e .` 即可。

### 准备数据集

```bash
export DATA_ROOT="$PWD/generated-data"
bash scripts/prepare_data.sh all "$DATA_ROOT" 42
```

将 `all` 替换为 `sudoku`、`calcudoku`、`arrowmaze` 或 `math` 可单独准备一个任务。

| 任务 | 原始训练题数 | 验证题数 | 尺寸或验证集 |
| --- | ---: | ---: | --- |
| Sudoku | 1500 | 800 | 6×6、8×8 |
| Calcudoku | 1500 | 600 | 5×5、6×6 |
| Arrow Maze | 1500 | 1000 | 6×6 至 10×10 |
| Math | 去重后的 DAPO-Math-17k | 332 | AIME 2025：30，AIME 2026：30，Minerva Math：272 |

每个逻辑任务默认生成 1500 道原始训练题；hint 全部验证通过后，最终训练集仍为 1500 题。逻辑任务均衡分配尺寸和难度，不可整除时，同一尺寸内各难度题数最多相差一题。Sudoku 的简单/中等/困难 clue 数为 6×6 的 18/15/12 和 8×8 的 32/28/24。训练题和验证题不重叠。默认随机种子为 42。

自定义数量：

```bash
python -m h2sd.data.generate --task sudoku --output-root "$DATA_ROOT" \
  --seed 42 --train-count 1500 --test-count 800
```

Math 训练默认直接读取官方 [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)，去除重复题目后生成并验证 hint；三个验证集分别获取。使用已有本地文件：

```bash
python -m h2sd.data.prepare_math --output-root "$DATA_ROOT" \
  --source-root /path/to/math-sources
```

目录内应有 `train.parquet` 或 `train_kimi_k2_6_correct_feedback_answer.parquet`，以及 `val_benchmarks/{aime_2025,aime_2026,minerva_math}_val.parquet`。也可以分别使用 `--math-dapo-source`、`--aime-2025-source`、`--aime-2026-source`、`--minerva-math-source` 指定 Parquet 或 JSONL 文件。已有 chat prompt 和最终答案会保留，通过本地验证的训练解答转换为顶层 `hint`。`--revision` 指定公开数据版本；`--train-limit` 可用于小规模检查。

每个任务输出 `raw/train.jsonl`、`raw/test.jsonl`、`test.parquet` 和 `data_manifest.json`。`test.parquet` 用于验证/评估；Math 还输出三个独立的 `val_benchmarks` 文件。已有目录禁止覆盖，需要换新目录或显式使用 `--force`。

### 生成并验证 hint

```bash
export HINT_API_BASE_URL=https://your-provider.example/v1
export HINT_API_KEY=your-api-key
export HINT_MODEL=kimi-k2.6

for task in sudoku calcudoku arrowmaze math; do
  python -m h2sd.hints.generate --task "$task" --data-root "$DATA_ROOT"
done
```

使用服务实际支持的模型 ID。默认温度 0.1、输出上限 65536 tokens、每题最多尝试 5 次、并发 128。根据服务限制调整 `--concurrency`、`--max-tokens`、`--timeout`；`--enable-thinking` 和 `--separate-reasoning` 是可选的服务扩展。

API 只接收题目和 hint 指令，标准答案用于本地验证。只有所选题目全部获得有效 hint 才会写出 `train.parquet`。验证失败时查看 `hints/incorrect.jsonl` 和 `hints/failed.jsonl`，默认不会写出数量或分布改变的训练集。显式使用 `--allow-partial` 才允许较小的过滤后训练集。导入的 Math 数据若已含经过验证的解答，可跳过 hint 生成。

日志保存在 `hints/`，溯源信息保存在 `hint_manifest.json`。相同参数再次运行会续接；`--no-resume` 重建 hint 和训练集。题目、提示词或参数改变时需使用新目录或 `--no-resume`。

```bash
python -m h2sd.data.validate --task all --data-root "$DATA_ROOT" --verify-hints
```

### 训练

```bash
export MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
bash scripts/train_h2sd.sh --task sudoku --model-path "$MODEL_PATH" \
  --data-root "$DATA_ROOT" --output-root "$PWD/outputs" --n-gpus 8
```

任务可选 `sudoku`、`calcudoku`、`arrowmaze`、`math`。`--dry-run` 只打印启动命令；`--print-config` 只合成 Hydra 配置。正式启动前自动检查数据格式、hint 和训练/验证重叠。

逻辑任务使用 AdamW、学习率 5e-6、weight decay 0.01、无 warmup、每批 8 道题、每题 8 条 rollout、梯度裁剪 1.0。初始模型副本作为冻结教师，成功回答使用 rephrase 条件下的幅值调制（λ=1、εw=0.2），失败回答使用 hint 条件下的 reverse KL（γ=1、top-100 加 tail bucket）。训练期间不调用外部 hint API。

Math 的问题批次和 mini-batch 均为 4、学习率 1e-6，使用不除以组内标准差的优势以及 token 级 rollout IS。Qwen3-30B-A3B 的 reverse-KL 系数为 0.5；模型路径包含 `14b` 时为 1.0。若 14B 使用其他目录名，显式添加 `--override algorithm.rlsd.reverse_kl_coef=1.0`。

默认单节点 8 张 H200 级 GPU、张量/序列并行度 4、15 epochs，每 5 step 验证一次，每 10 step 保存 checkpoint，并保留所有保存的 checkpoint。使用 `--n-nodes`、`--n-gpus` 指定资源，并通过 `--override` 调整并行和显存参数。学生上下文总长 32768；逻辑任务 prompt/response 上限为 1024/31744，Math 为 4096/28672；教师 prompt/response 上限各 16384。

单步检查可追加：

```bash
--override trainer.total_training_steps=1 \
--override data.val_max_samples=8 \
--override trainer.test_freq=1 --override trainer.save_freq=1
```

### 评估和恢复

Checkpoint 位于 `outputs/<task>/<run-id>/checkpoints/global_step_N/`，根据训练期间记录的 greedy 验证分数选择。

```bash
bash scripts/evaluate_h2sd.sh --task sudoku --model-path "$MODEL_PATH" \
  --resume-from /path/to/checkpoints/global_step_10 \
  --data-root "$DATA_ROOT" --output-root "$PWD/outputs/eval" --n-gpus 8
```

逻辑评估每题生成一条 greedy 回答。Math 训练期间每题使用一条 greedy 验证回答，单独评估每题采样 16 条、温度 1.0；可以显式覆盖采样参数。验证器分别输出三个 Math 验证集的接受率。评估不会更新模型。

读取原生分片 checkpoint 时保持初始模型和相同并行布局；恢复训练使用 `--resume-from`，`--model-path` 仍指向初始模型，以保持冻结教师。设置 `H2SD_RUN_ID` 可复用运行目录。

`actor/huggingface/` 默认只含配置和 tokenizer 文件。需要保存完整 Hugging Face 权重时追加 `--override 'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]'`。通过 `trainer.max_actor_ckpt_to_keep` 限制保留数量。

### 检查

```bash
python -m pytest tests
bash -n scripts/train_h2sd.sh scripts/prepare_data.sh scripts/evaluate_h2sd.sh
```

<a id="citation"></a>

## 🎈 引用

如果本工作对你的研究有帮助，请引用：

```bibtex
@article{cai2026h2sd,
  title={H$^2$SD: Hybrid Hindsight Self-Distillation},
  author={Cai, Qiye and Ma, Yichuan and Li, Peiji and Chen, Yongkang and Guo, Qipeng and Zou, Yicheng and Li, Linyang and Feng, Xiaocheng and Qin, Bing},
  journal={arXiv preprint arXiv:2607.18955},
  year={2026},
  eprint={2607.18955},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2607.18955}
}
```

## 许可证

代码使用 Apache-2.0 许可证。第三方组件的归属和许可信息见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
