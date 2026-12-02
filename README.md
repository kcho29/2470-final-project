# Domain-Aware MoE Compression (CS2470 Final Project)

> **New to the repo (teammate or AI agent)?**
> Start with the visual overview below, then read:
> - **[`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md)** — full story from scratch with every figure, negative result, slide-deck asset, and ways to jump in.
> - **[`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md)** — copy-paste prompts & recipes if you're using Claude Code, Cursor, Codex, or Antigravity.
> - **[`AGENTS.md`](AGENTS.md)** & **[`CLAUDE.md`](CLAUDE.md)** — engineering invariants, Oscar cluster gotchas, and live job status.
> - **[`runs/FINDINGS.md`](runs/FINDINGS.md)** — chronological lab notebook with exact paired bootstrap $p$-values.

---

## Project Summary (in 60 seconds)

In sparse Mixture-of-Experts (MoE) LLMs, **>95% of weights live in routed experts** (e.g., 58.0 / 61.1 GB on Qwen3-30B-A3B; ~450 / 470 GB on Qwen3-235B-A22B). What started as a from-scratch reproduction of **EASY-EP** ([arXiv 2504.06792](https://arxiv.org/abs/2504.06792), no public code) evolved into a 3-stage **Domain-Aware MoE Compression Pipeline** evaluated across **34× model scale** (**OLMoE-1B-7B**, **Qwen3-30B-A3B**, **Qwen3-235B-A22B**) and **3 domains** (Math, Science, Medical):

```mermaid
flowchart LR
    C["25 Domain Demos<br/>(no eval leakage)"] --> S1["Stage 1: EASY-EP<br/>Expert Pruning<br/>(g · ||e|| · (1 - cos))"]
    S1 --> S2["Stage 2: Domain GPTQ<br/>3-bit / 4-bit Experts<br/>(routed Hessians Σ g²xxᵀ)"]
    S2 --> S3["Stage 3: Router Healing<br/>200 steps · ~3% ΔW<br/>(KL or teacher-free CE)"]
    S3 --> E["7x Smaller Model<br/>(61.1 GB -> 8.8 GB)<br/>~95-100% Accuracy Retained"]
```

### Four Core Discoveries

1. **7× compression on Qwen3-30B-A3B (61.1 GB → 8.8 GB) via pruning + domain GPTQ + router healing:** Retains **64.6%** vs 67.6% on competition Math (AIME24/25 + HMMT25; **+4.9 pts**, $p=0.003$ over same-size RTN) and **63.4%** vs 63.3% on Science (GPQA-D; **+3.8 pts**, $p=0.010$). Replicates on **OLMoE-1B-7B**: **13.84 GB → 2.85 GB** (4.9× smaller) at **61.4%** vs 66.2% GSM8K (**+8.9 pts** over RTN).
2. **Pruning collapse is mostly a *routing* failure — until capacity breaks:** Retraining *only* the router (4.7M params, 20 demos, ~20 min) closes ~95% of EASY-EP's headline gap over Gating (**3.5% → 61.4%**) and Frequency (**3.5% → 62.5%**) at 50% pruning on Qwen3-30B, and rescues `EASY-EP k=48` (**35.7% → 63.3%**). Even **teacher-free CE** recovers 92–97% of the gain. Mechanistically, it is a surgical **~3% router weight update** that eliminates 32K-token looping (3–4× shorter outputs).
3. **Scaling to Qwen3-235B-A22B (470 GB → 185 GB, 62.5% pruned):** At $K^*=48$, `EASY-EP + Router Heal` reaches **71.1%** (within **2.2 pts** of 470 GB full 73.3%, AIME24 81.7%, AIME25 78.3%), whereas **all 4 naive controls** (`gating`, `gating+KL`, `gating+CE`, `frequency+KL`) remain at **0.0%** — showing that at aggressive pruning ratios, EASY-EP's expert selection prevents *irrecoverable capacity loss*.
4. **Universal Post-Heal KL Law across all 3 models ($n=62$ healed runs):** Post-heal validation KL to the full model cleanly separates **Healthy recovery** ($\text{KL} \le 0.07$), **Degraded edge** ($0.07\text{–}0.15$), and **Irrecoverable capacity cliff** ($\text{KL} \ge 0.15$) across OLMoE-7B, Qwen3-30B, and Qwen3-235B.

---

## Headline Results Across All 3 Models

| Model | Config | Size (GB) | Compression | Primary Benchmark(s) | Full Baseline |
|---|---|---:|---:|---|---|
| **OLMoE-1B-7B** (64 exp) | `k48 + 4b GPTQ + Heal` | **3.46** | **4.0×** | **63.1%** GSM8K · **20.0%** MATH-500 | 66.2% / 23.2% (13.8 GB) |
| **OLMoE-1B-7B** (64 exp) | `k48 + 3b GPTQ + Heal` | **2.85** | **4.9×** | **61.4%** GSM8K · **18.0%** MATH-500 | 66.2% / 23.2% (13.8 GB) |
| **Qwen3-30B-A3B** (128 exp) | `math k64 + 3b GPTQ + Heal` | **8.8** | **7.0×** | **64.6%** M3 · **95.6%** MATH-500 · **93.6%** GSM8K | 67.6% / 97.0% / 96.5% (61.1 GB) |
| **Qwen3-30B-A3B** (128 exp) | `science k64 + 3b GPTQ + Heal` | **8.8** | **7.0×** | **63.4%** GPQA-Diamond | 63.3% (61.1 GB) |
| **Qwen3-30B-A3B** (128 exp) | `medical k64 + errn` (mixed-bit) | **8.8** | **7.0×** | **84.6%** MedQA-USMLE | 86.6% (61.1 GB) |
| **Qwen3-235B-A22B** (128 exp) | `math k48 + Heal` (62.5% pruned) | **~185** | **2.5×** | **71.1%** M3 (81.7 / 78.3 / 53.3) | 73.3% (470 GB) |

*M3 = mean pass@1 across AIME 2024, AIME 2025, and HMMT Feb 2025. See [`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md) and [`runs/FINDINGS.md`](runs/FINDINGS.md) for all 150+ configs and paired significance tests.*

---

## Visual Highlights

### 1. Accuracy-vs-Memory Pareto Frontier on Qwen3-30B-A3B (61.1 GB → 7.4 GB)
Below ~15 GB, **EASY-EP + Domain 3-bit GPTQ + Router Healing** beats pruning-only, quantization-only, and EASY-EP + RTN across Math and Science.

![Accuracy vs Memory Frontier on Qwen3-30B-A3B](figs/frontier.png)

### 2. Selection vs. Routing (H-sel) on Qwen3-30B-A3B
Retraining only the router eliminates looping and closes ~95% of EASY-EP's gap over Gating & Frequency at `k=64`, while Random stays at `0.0%` and `k=32` reveals true capacity loss.

![Router Healing closes the selection gap at k64](figs/healsel_math.png)

### 3. Edge-Scale 2D Grid on OLMoE-1B-7B (13.8 GB → 1.9 GB)
Full 62-config `(experts kept k × bit-width)` sweep: on 64-expert MoEs, gentle pruning (`k=48`) + 3–4 bit Domain GPTQ + Heal dominates aggressive pruning (`k=32`).

![OLMoE 2D Frontier and Heatmap](figs/olmoe_2d_frontier.png)

### 4. 8× Scaling to Qwen3-235B-A22B & Universal Post-Heal KL Law
At 62.5% pruning on 235B (`K*=48`), EASY-EP + Heal retains 97% of full accuracy while all naive criteria collapse irreversibly (`0.0%`). Across all **62 healed runs** and **3 architectures**, `val_kl_after` cleanly predicts recovery vs. capacity cliff.

![Qwen3-235B Scaling and Universal KL Threshold Law](figs/scaling_q235_and_law.png)

> Want the full visual walkthrough + presentation deck PNGs/PDF? See **[`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md)** and **[`figs/slides/`](figs/slides/)**.

---

## Repo Layout

```text
docs/           Visual onboarding guide (VISUAL_GUIDE.md) + AI agent playbook (AGENT_PLAYBOOK.md)
src/easyep/     Python package (every module is a CLI: `python -m easyep.<module> --help`)
slurm/          Oscar (Brown HPC) job scripts, partition-aware submit.sh, q235 & olmoe suites
tests/          CPU-only unit tests on tiny Qwen3-MoE & OLMoE models (~3s, 39 tests)
figs/           Publication figures (PNG + PDF), CSVs, and figs/slides/ deck PDF + PNGs
runs/           Committed eval summaries & heal/quant metadata (eval/, olmoe/, q235/, div/, speed/)
                Heavy files (*.npz, *.jsonl, checkpoints) are gitignored and live on Oscar.
```

### Package Modules (`src/easyep/`)

| Module | Purpose |
|---|---|
| `data.py` | Benchmark loaders & leakage-free calibration/eval splits (`aime23`, `gpqa_main_nodiamond`, `medqa_train`, `gsm8k_train`) |
| `generate.py` | vLLM inference for calibration (with token IDs) and evaluation with grading |
| `score.py` | Patched MoE forward recording `freq`, `Σg`, `Σg‖e‖`, `Σg·s`, `Σg‖e‖s` per demo |
| `select.py` | Per-layer expert selection (`easyep`, `gating`, `frequency`, `random`, ablations, mixed-domain Eq. 4) |
| `prune.py` | Safetensors surgery → real smaller checkpoint (`num_experts=M`, routers in dedicated shard) |
| `quant.py` | Asymmetric g128 RTN fake-quant (uniform or per-expert bit map) + exact analytic model size |
| `gptq.py` | Domain-calibrated sequential layer-wise GPTQ on routed experts (weighted Hessians $\sum g^2 x x^\top$) |
| `heal.py` | Router (or LoRA) healing via cached-teacher KL or teacher-free CE (`--loss ce`) + `router_diag` |
| `merge.py` | Expert alignment & usage-weighted merging (negative result: −28 pts vs dropping) |
| `snr.py` / `alloc.py` | Per-expert quantization sensitivity + Lagrangian mixed-precision bit allocation |
| `divergence.py` / `div_analysis.py` | Phase 2: teacher-forced per-token TV/KL vs full model & self-speculative speedup |
| `paired.py` / `predict.py` | Problem-level paired bootstrap $p$-values & a-priori damage predictor |
| `bench_speed.py` | Controlled same-GPU vLLM throughput benchmark (`runs/speed/`) |
| `viz.py` / `viz_cross.py` / `viz_slides.py` | Rebuild all paper figures, cross-model charts, and slide deck PDF/PNGs |

---

## Quickstart (Local Laptop, CPU Only)

No GPU is needed to inspect results, run paired statistics, rebuild figures, or run unit tests:

```bash
uv sync                                                      # Python 3.11 env (transformers<5)
uv run pytest tests/                                         # 39 CPU-only correctness tests (~3s)
uv run python -m easyep.viz results --runs runs/eval --out figs/
uv run python -m easyep.viz_cross --out figs/
uv run python -m easyep.viz_slides --out figs/slides
```

## Running Experiments on Oscar (Brown HPC)

Scripts assume the repo is at `~/easyep` on Oscar and write heavy artifacts to `/oscar/scratch/$USER/easyep` (`slurm/common.sh`; override with `WORK=` / `HF_HOME=`):

```bash
git clone https://github.com/kcho29/2470-final-project.git ~/easyep && cd ~/easyep
bash slurm/setup_env.sh                                      # builds .venv (HF) & .venv-vllm (vLLM 0.32)
sbatch slurm/download.sbatch                                 # downloads Qwen3-30B-A3B + datasets
FORCE=condo slurm/submit.sh slurm/eval.sbatch math easyep 64 aime24 aime25 hmmt25
```

See [`AGENTS.md`](AGENTS.md) and [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md) for Oscar gotchas, two-venv separation, and how to run `GPTQ=`, `HEAL=`, `olmoe_all.sbatch`, and `q235_all.sbatch`.
