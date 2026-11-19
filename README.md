# Domain-Aware MoE Compression (CS2470 final project)

**Phase 1** reproduces *Domain-Specific Pruning of Large MoE Models with Few-shot Demonstrations*
(EASY-EP, [arXiv 2504.06792](https://arxiv.org/abs/2504.06792)) on Qwen3-30B-A3B
(48 MoE layers × 128 routed experts, top-8, no shared experts). The paper used DeepSeek-R1/V3 and released no code.
**Phase 2** (in progress) asks whether a domain-pruned expert subset is a good *self-speculative drafter* for the
full model, and whether cheap per-token divergence predicts downstream accuracy (`easyep/divergence.py`).

> New here (human or AI agent)? Read this file, then [`AGENTS.md`](AGENTS.md) for conventions and gotchas.

## Repo layout

```
src/easyep/     the Python package (all entry points are `python -m easyep.<module>`)
slurm/          Oscar (Brown HPC) job scripts + partition-aware submit wrapper
tests/          CPU-only correctness test on a tiny random Qwen3-MoE
figs/           all generated figures (PNG + PDF) and results.csv / divergence.csv  ← start here for results
runs/           small summaries pulled back from Oscar (eval/<tag>/<bench>.summary.json, div/*.summary.json).
                Heavy files (*.npz scores, *.jsonl generations, checkpoints) are gitignored; they live on Oscar.
```

## Pipeline

```
calibration problems ──vLLM──▶ model's own responses ──HF fwd + hooks──▶ importance stats ──▶ top-M per layer ──▶ pruned ckpt ──vLLM──▶ eval
   (25 per domain)        easyep.generate             easyep.score          [n_demo, L, N]     easyep.select     easyep.prune     easyep.generate
```

| module | what |
|---|---|
| `easyep/data.py` | benchmark loaders + calibration/eval splits |
| `easyep/generate.py` | vLLM generation (calibration demos with token ids; eval with grading) |
| `easyep/score.py` | patched MoE forward recording freq, Σg, Σg‖e‖, Σg·s, Σg‖e‖s (+ normed-h variants), per demo |
| `easyep/select.py` | methods → per-layer keep sets; mixed-domain Eq. 4 |
| `easyep/prune.py` | safetensors surgery → real smaller checkpoint (`num_experts=M`) |
| `easyep/grade.py` | boxed-answer math grading (math-verify) + MCQ letter extraction |
| `easyep/regrade.py` | recovery: grade a saved raw generation file when a job died during grading |
| `easyep/divergence.py` | phase 2: teacher-forced per-token TV/KL/top-1 of pruned / reduced-top-k configs vs the full model |
| `easyep/div_analysis.py` | phase 2: divergence ↔ accuracy correlation and expected self-speculative speedup |
| `easyep/viz.py` | all figures |

`tests/test_tiny.py` checks on a random tiny Qwen3-MoE that the patched forward is bit-exact and that the
pruned checkpoint equals the original with dropped experts' router logits masked to −∞.

## Results so far (pass@1 %, from `figs/results.csv`)

Methods: `easyep` = Eq. 3 (g·‖e‖·s), `gating` = Σg, `frequency` = routing counts, `random`;
ablations `gnorm` (w/o token sim), `gs` (w/o norm), `easyep_in` (s on normed MoE input). `mix` = Eq. 4 over math+science+medical.

| config (calib domain / method / experts kept) | aime24 | aime25 | hmmt25 | gpqa_diamond | medqa_test |
|---|---|---|---|---|---|
| full (128) | 84.2 | 69.2 | 49.6 | 63.3 | 86.6 |
| math / easyep / 96 | 81.2 | 72.5 | 49.6 |  |  |
| math / easyep / 80 | 78.8 | 68.8 | 50.4 |  |  |
| math / easyep / 64 | 77.1 | 63.3 | 46.2 |  |  |
| math / easyep / 48 | 44.2 | 45.0 | 17.9 |  |  |
| math / easyep / 32 | 2.5 | 1.7 | 0.4 |  |  |
| math / easyep_in / 64 | 80.0 | 66.7 | 50.8 |  |  |
| math / easyep_in / 32 | 1.7 | 2.9 | 0.4 |  |  |
| math / gnorm / 64 | 55.8 | 39.6 | 30.4 |  |  |
| math / gnorm / 32 | 16.7 | 10.8 | 8.8 |  |  |
| math / gs / 64 | 2.9 | 0.4 | 0.4 |  |  |
| math / gating / 96 | 81.7 | 70.4 | 47.1 |  |  |
| math / gating / 80 | 10.4 | 10.8 | 1.2 |  |  |
| math / gating / 64 | 7.9 | 1.2 | 1.2 |  |  |
| math / gating / 48 | 3.3 | 1.2 | 0.0 |  |  |
| math / frequency / 64 | 5.8 | 2.5 | 2.1 |  |  |
| math / random / 64 | 0.0 | 0.0 | 0.0 |  |  |
| science / easyep / 64 |  |  |  | 63.0 |  |
| science / gating / 64 |  |  |  | 58.0 |  |
| science / frequency / 64 |  |  |  | 55.9 |  |
| science / random / 64 |  |  |  | 0.0 |  |
| medical / easyep / 64 |  |  |  |  | 84.7 |
| medical / gating / 64 |  |  |  |  | 84.1 |
| medical / frequency / 64 |  |  |  |  | 82.1 |
| medical / random / 64 |  |  |  |  | 0.2 |
| mix / easyep / 64 | 70.8 | 59.6 | 40.8 | 62.5 | 83.7 |
| mix / gating / 64 | 46.2 | 36.2 | 19.2 | 52.8 | 77.5 |
| mix / frequency / 64 | 37.5 | 36.7 | 20.0 | 55.3 | 80.2 |

All 32-expert configs (any method except `gnorm`) collapse to ≈0 on every domain; see `figs/results.csv` for the
full table including mean tokens and truncation rate (collapsed configs hit the 32K limit on ~100% of samples).

## Splits (paper Table 8, adapted)

| domain | calibration (25 sampled, seed 0) | evaluation |
|---|---|---|
| math | AIME 2023 | AIME 2024, AIME 2025, HMMT Feb 2025 |
| science | GPQA-Main **minus Diamond** | GPQA-Diamond |
| medical | MedQA-USMLE train | MedQA-USMLE test (1273) |
| code | LiveCodeBench release_v3 additions | *phase 2 (needs execution harness)* |

Finance (FinanceIQ, Chinese) and Agent (AgentBench-OS, docker) are omitted.

## Choices where the paper is silent

* **Router after pruning**: rows of the router are removed, top-k stays 8, softmax + top-k renorm over survivors
  (≡ masking dropped logits to −∞ for Qwen3).
* **h in Eq. 8**: default = residual stream entering the MoE sub-block, `s = 1 − cos(h, h + MoE(h))`.
  The normed-input variant is also recorded (`easyep_in`) and evaluated as an ablation.
* **g**: the gate value used in the forward (top-k renormalised softmax).
* **Tokens scored**: prompt + model response (Inp+Out, the paper's best), truncated at 32K.
* **Calibration GPQA**: Diamond ⊂ Main, so we drop Diamond from calibration to keep eval clean.
* **Sampling**: T=0.6, top-p 0.95, top-k 20, 32K context; LCB T=0.2. Runs: math 8 (paper 32), GPQA 4 (paper 5), MedQA 1.

## Local setup (laptop, CPU)

```bash
uv sync                        # Python 3.11 env with transformers<5 (scoring/pruning/viz)
uv run pytest tests/           # tiny-model correctness checks, no GPU needed
```

## Running on Oscar

The scripts assume the repo is checked out at `~/easyep` on Oscar and write everything to
`/oscar/scratch/$USER/easyep` (`slurm/common.sh`; override with `PROJ=` / `WORK=` / `HF_HOME=`).

```bash
git clone https://github.com/kcho29/2470-final-project.git ~/easyep && cd ~/easyep
bash slurm/setup_env.sh                   # once, login node: builds .venv (HF) and .venv-vllm (vLLM 0.32 cu129)
sbatch slurm/download.sbatch              # model + datasets into /oscar/scratch/$USER/hf
bash slurm/run_all.sh calib               # 25-shot calibration generation + scoring per domain
bash slurm/run_all.sh full                # unpruned baseline
bash slurm/run_all.sh main math           # {easyep,gating,frequency,random} x {64,32} experts
bash slurm/run_all.sh mix ; bash slurm/run_all.sh ablate math
sbatch slurm/divergence.sbatch aime24     # phase 2: per-token divergence vs full model
```

`slurm/submit.sh` picks the partition: the Carney condo (1 big GPU) only when it is nearly empty, otherwise
`gpu-scavenger` (big GPUs, preemptible, jobs requeue). `FORCE=gpu` uses the regular `gpu` partition (2 × 48 GB, TP=2).

Figures: `python -m easyep.viz scores --scores math=…/math.npz science=… medical=… --out figs/`,
`python -m easyep.viz results --runs /oscar/scratch/$USER/easyep/eval --out figs/`, and
`python -m easyep.div_analysis --div runs/div --runs runs/eval --out figs/`.
