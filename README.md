<div align="center">
  <h1>H²SD: Hybrid Hindsight Self-Distillation</h1>
  <p>
    <a href="https://arxiv.org/abs/2607.18955"><img src="https://img.shields.io/badge/Paper-A42C25?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>&nbsp;&nbsp;
    <a href="https://github.com/kle1n2/H2SD"><img src="https://img.shields.io/badge/H2SD-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="GitHub"></a>
  </p>
  <p><a href="README_zh.md">中文说明</a></p>
  <p>
    <a href="#overview">📖 Overview</a> •
    <a href="#getting-started">✨ Getting Started</a> •
    <a href="#citation">🎈 Citation</a>
  </p>
</div>

<a id="overview"></a>

## 📖 Overview

**H²SD (Hybrid Hindsight Self-Distillation)** improves reasoning by giving a
self-teacher different roles after success and failure. A single outcome reward
says whether a response is correct, but provides little guidance about the
individual reasoning tokens. H²SD uses that outcome to choose both the teacher's
privileged context and the student's update:

- **Successful responses:** the verified student response and a rephrasing
  instruction form the teacher context. Teacher probabilities refine token-level
  credit assignment by adjusting update magnitudes while preserving the
  reward-determined direction. The teacher scores the original tokens; it does
  not generate a replacement response.
- **Failed responses:** a verifier-checked reference hint conditions the teacher,
  and reverse-KL distillation supplies corrective distributional guidance.

![H²SD framework: successful trajectories receive token-level credit assignment; failed trajectories receive hint-conditioned reverse-KL guidance.](figs/h2sd-overview.png)

The [paper](https://arxiv.org/abs/2607.18955) evaluates Qwen3-30B-A3B-Instruct-2507
on Sudoku, Calcudoku, and Arrow Maze, reporting the strongest overall accuracy
among the compared RLVR and self-distillation methods. This repository implements
the two-branch training pipeline and also provides mathematical reasoning data
preparation and evaluation. Datasets, generated hints, and model weights are
prepared separately.

<a id="getting-started"></a>

## ✨ Getting Started

### Environment Setup

Use Python 3.12.12, CUDA 12.8, PyTorch 2.8.0, Transformers 4.56.1,
SGLang 0.5.2, and Ray 2.53.0. Run commands from the repository root.

```bash
git clone https://github.com/kle1n2/H2SD.git
cd H2SD

conda env create -f environment.yml
conda activate h2sd
python -m pip install -e '.[train]' -r requirements/gpu-cu128.txt
python -m pip install -r requirements/flash-attn.txt --no-build-isolation
python -m pip check
```

FlashAttention requires the CUDA toolkit and a C/C++ compiler. For CPU data
preparation and hint generation, install `python -m pip install -e .` instead.

### Prepare Datasets

```bash
export DATA_ROOT="$PWD/generated-data"
bash scripts/prepare_data.sh all "$DATA_ROOT" 42
```

The default seed is 42. Replace `all` with `sudoku`, `calcudoku`, `arrowmaze`,
or `math` to prepare one family.

| Family | Raw training problems | Validation problems | Sizes / benchmarks |
| --- | ---: | ---: | --- |
| Sudoku | 1,500 | 800 | 6×6 and 8×8 |
| Calcudoku | 1,500 | 600 | 5×5 and 6×6 |
| Arrow Maze | 1,500 | 1,000 | 6×6 through 10×10 |
| Math | DAPO-Math-17k, deduplicated | 332 | AIME 2025: 30; AIME 2026: 30; Minerva Math: 272 |

Each logic family generates 1,500 raw training problems by default. Once all
hints pass verification, the final training set contains the same 1,500 problems.
Logic families balance sizes and difficulty settings; indivisible counts differ
by at most one within a size. Sudoku uses easy/medium/hard clue counts of
18/15/12 for 6×6 and 32/28/24 for 8×8. Splits are disjoint.
To choose other counts, use `python -m h2sd.data.generate --task sudoku
--output-root "$DATA_ROOT" --seed 42 --train-count 1500 --test-count 800`.

Math training reads the official [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) dataset, deduplicates questions, and generates verified hints. The three evaluation datasets are retrieved separately through Hugging Face. To use
existing files instead:

```bash
python -m h2sd.data.prepare_math --output-root "$DATA_ROOT" \
  --source-root /path/to/math-sources
```

The source directory must contain `train.parquet` (or
`train_kimi_k2_6_correct_feedback_answer.parquet`) and
`val_benchmarks/{aime_2025,aime_2026,minerva_math}_val.parquet`.
Individual `.parquet` or `.jsonl` files can be supplied with
`--math-dapo-source`, `--aime-2025-source`, `--aime-2026-source`, and
`--minerva-math-source`. Existing chat prompts and final answers are preserved;
verified training solutions become the top-level `hint` field. Sources without
verified hints require the next step. `--revision` pins a Hugging Face revision;
`--train-limit` is available for small runs.

Each family writes `raw/train.jsonl`, `raw/test.jsonl`, `test.parquet`, and
`data_manifest.json`. `test.parquet` is the validation/evaluation set. Math also
writes the three individual files under `math/val_benchmarks/`.
Existing outputs are protected; use a new directory or explicitly pass `--force`.

### Generate Verified Training Hints

```bash
export HINT_API_BASE_URL=https://your-provider.example/v1
export HINT_API_KEY=your-api-key
export HINT_MODEL=kimi-k2.6

for task in sudoku calcudoku arrowmaze math; do
  python -m h2sd.hints.generate --task "$task" --data-root "$DATA_ROOT"
done
```

Use a model ID supported by your provider. The defaults are temperature 0.1,
65,536 output tokens, five attempts per problem, and concurrency 128. Adjust
`--concurrency`, `--max-tokens`, and `--timeout` for your service.
`--enable-thinking` and `--separate-reasoning` enable optional provider extensions.

Only questions and hint instructions are sent to the API; final answers are
verified locally. The final `train.parquet` requires verified hints for every
selected problem. If verification fails, inspect `hints/incorrect.jsonl` and
`hints/failed.jsonl`; an incomplete training set is not written by default.
`--allow-partial` explicitly allows a smaller filtered set.
Math sources already containing verified solutions can be trained immediately;
skip hint generation for those sources.

Hint logs and provenance are stored under `hints/` and `hint_manifest.json`.
Rerunning the same configuration resumes; `--no-resume` rebuilds hints and the
training set. Changes to questions, prompts, or settings require a new root
or `--no-resume`.

```bash
python -m h2sd.data.validate --task all --data-root "$DATA_ROOT" --verify-hints
```

### Training

```bash
export MODEL_PATH=/path/to/Qwen3-30B-A3B-Instruct-2507
bash scripts/train_h2sd.sh --task sudoku --model-path "$MODEL_PATH" \
  --data-root "$DATA_ROOT" --output-root "$PWD/outputs" --n-gpus 8
```

Choose `sudoku`, `calcudoku`, `arrowmaze`, or `math`. Use `--dry-run` to print
the command or `--print-config` to compose the installed Hydra configuration
without starting training. The launcher validates input files first.

Logic training uses AdamW, learning rate 5e-6, weight decay 0.01, no warmup,
question batch size 8, eight rollouts per problem, and gradient clip 1.0.
The initial model remains frozen as the teacher. Successful responses receive
rephrase-conditioned magnitude modulation (λ=1, εw=0.2); failures receive
hint-conditioned reverse KL (γ=1, top-100 plus a tail bucket).

Math uses question/mini-batch size 4, learning rate 1e-6, unnormalized
group-relative advantages, and token-level rollout importance sampling.
Its reverse-KL coefficient is 0.5 for Qwen3-30B-A3B and 1.0 for a model path
containing `14b`. Use `--override algorithm.rlsd.reverse_kl_coef=1.0` when a
14B checkpoint uses a different directory name. Training never calls a hint API.

Defaults use eight H200-class GPUs on one node, tensor/sequence parallelism 4,
15 epochs, validation every five steps, and checkpoints every ten steps.
All saved checkpoints are retained. Specify `--n-nodes` and `--n-gpus` for your
cluster; adjust parallelism and memory budgets separately through `--override`.
Student contexts have 32,768 tokens; math reserves 4,096 for the prompt and
28,672 for the response, while logic reserves 1,024 and 31,744. Teacher prompt
and response budgets are 16,384 tokens each.

For a one-step smoke run append:

```bash
--override trainer.total_training_steps=1 \
--override data.val_max_samples=8 \
--override trainer.test_freq=1 --override trainer.save_freq=1
```

### Evaluation and Resume

Native checkpoints are under `outputs/<task>/<run-id>/checkpoints/global_step_N/`.
Choose a checkpoint using the greedy validation scores recorded during training.

```bash
bash scripts/evaluate_h2sd.sh --task sudoku --model-path "$MODEL_PATH" \
  --resume-from /path/to/checkpoints/global_step_10 \
  --data-root "$DATA_ROOT" --output-root "$PWD/outputs/eval" --n-gpus 8
```

Logic evaluation uses one greedy response per problem. Math evaluation uses
16 sampled responses per problem at temperature 1.0; validation during training
uses one greedy response. Sampling settings can be overridden explicitly.
The verifier reports acceptance rates separately for the three math benchmarks.
Evaluation performs no model updates. Use the same initial model and parallel
layout when loading native checkpoints. Resume training with `--resume-from`
and keep `--model-path` pointed at the initial model to preserve the teacher.
Set `H2SD_RUN_ID` to reuse a run directory.

The native `actor/huggingface/` directory contains configuration/tokenizer files,
not merged weights. To save full Hugging Face exports, add
`--override 'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]'`.
To limit disk use, override `trainer.max_actor_ckpt_to_keep`.

### Checks

```bash
python -m pytest tests
bash -n scripts/train_h2sd.sh scripts/prepare_data.sh scripts/evaluate_h2sd.sh
```

<a id="citation"></a>

## 🎈 Citation

If you use H²SD in your research, please cite our paper:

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

## License

The code is released under Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE),
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party attribution.
