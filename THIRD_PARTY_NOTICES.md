# Third-party notices

H2SD contains modified portions of the following projects. The notices below
are informational and do not replace the corresponding license texts.

## VERL

- Project: VERL (Volcano Engine Reinforcement Learning for LLMs)
- Upstream: <https://github.com/volcengine/verl>
- Copyright: 2024 ByteDance Ltd. and/or its affiliates
- License: Apache License 2.0
- Use in this repository: the vendored `verl/` training runtime, modified for
  H²SD's outcome-conditioned teacher routing and self-distillation objectives.
- License text: [LICENSE](LICENSE); the pointer in
  [third_party/licenses/Apache-2.0.txt](third_party/licenses/Apache-2.0.txt)
  records the upstream license URL.

## SynLogic

- Project: SynLogic
- Upstream: <https://github.com/MiniMax-AI/SynLogic>
- Source revision: `d8c527fd17edb739172619efb9b681805fc74b8d`
- License: MIT
- Use in this repository: the minimum Calcudoku and Arrow Maze generation,
  prompt, parsing, and verification logic needed by the four supported tasks.
- License text: [third_party/licenses/MIT-SynLogic.txt](third_party/licenses/MIT-SynLogic.txt)

Files derived from either project retain their existing copyright and license
headers where present. H2SD-specific additions are licensed under Apache-2.0.

The math answer normalization and verification helpers in `hhsd/tasks/math_normalize.py`
and `hhsd/tasks/math_verifier.py` are adapted from VERL and the EleutherAI
lm-evaluation-harness under Apache-2.0. Copyright headers are retained.
