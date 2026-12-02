# Visual Project Guide for Groupmates

*Last updated: 2026-12-02*

Since we've been working asynchronously, this guide walks you through **everything that has been built, discovered, and ruled out** so you can get up to speed in ~5 minutes and jump straight into writing the paper, building slides, or running follow-up analyses.

---

## The Research Arc (5 Acts)

```mermaid
flowchart TD
    A["Act 1: Reproduce EASY-EP<br/>Qwen3-30B-A3B across Math / Sci / Med<br/>(no public code in paper)"] --> B["Act 2: Discover WHY Collapse Happens<br/>Router Healing (20 demos, 4.7M params)<br/>closes ~95% of Gating/Freq gap at k=64"]
    B --> C["Act 3: Push Past Pruning Alone<br/>EASY-EP + 3-bit Domain GPTQ + Router Heal<br/>61.1 GB -> 8.8 GB (7x smaller, +4.9 pts vs RTN)"]
    C --> D["Act 4: Edge-Scale 2D Grid<br/>OLMoE-1B-7B (62 configs: k x bits)<br/>13.8 GB -> 2.85 GB (4.9x smaller)"]
    C --> E["Act 5: 8x Scale & Universal Law<br/>Qwen3-235B-A22B (470 GB -> 185 GB)<br/>Universal post-heal val_kl_after law (n=62)"]
```

---

## Act 1 — Clean Reproduction of EASY-EP (Qwen3-30B-A3B)

The EASY-EP paper ([arXiv 2504.06792](https://arxiv.org/abs/2504.06792)) scores each routed expert $j$ in layer $\ell$ on 25 domain demos via:
$$\text{score}(\ell, j) = \sum_{t} g_{t,j} \cdot \|e_{t,j}\|_2 \cdot \bigl(1 - \cos(h_t, h_t + \text{MoE}(h_t))\bigr)$$

* **Zero eval leakage:** Math calibrates on AIME 2023 → evaluates on AIME 2024/25 + HMMT 2025; Science calibrates on GPQA-Main *minus* Diamond → evaluates on GPQA-Diamond; Medical calibrates on MedQA train → evaluates on MedQA test.
* **At 50% pruning (`k=64`, 32.1 GB vs 61.1 GB full):** EASY-EP preserves accuracy across all 3 domains (**62.2%** vs 67.6% Math; **63.0%** vs 63.3% Science; **84.7%** vs 86.6% Medical), while `gating` and `frequency` collapse on Math (**3.5%**, 100% of generations looping to 32K tokens).
* **Sharp pruning cliffs:** Gating collapses already at `k=80` (7.5%); EASY-EP holds through `k=64`, degrades at `k=48` (35.7%, 87% looping), and collapses at `k=32` (1.5%).

![Methods at k=64 across Math, Science, and Medical](../figs/methods_at_k64.png)
![Accuracy vs experts kept on Math](../figs/acc_vs_experts.png)

---

## Act 2 — The Key Discovery: Collapse Is Mostly a *Routing* Failure (H-sel)

Why did `gating` (3.5%) and `EASY-EP k=48` (35.7%) collapse with 87–100% 32K-token looping? We tested **Router Healing**: freezing all experts/attention and updating **only the 48 router matrices** (4.7M parameters, 20 calibration sequences, ~20 min on 1 GPU) using KL distillation to the full model (or even **teacher-free next-token CE**, `--loss ce`).

* **At `k=64` (50% pruned) on Qwen3-30B Math:**
  * `gating k64`: **3.5% → 61.4%** (+57.9 pts, $p<0.001$; within 2.2 pts of healed EASY-EP 63.6%, $p=0.35$)
  * `frequency k64`: **3.5% → 62.5%** (+59.0 pts, $p<0.001$; within 1.1 pts of healed EASY-EP)
  * `EASY-EP k48` (62.5% pruned): **35.7% → 63.3%** (+27.6 pts, $p<0.001$)
  * **Controls separate routing from capacity:** `random k64 + heal` stays at **0.0%** (selection still beats random); `EASY-EP k32 + heal` reaches only **27.2%** (true capacity cliff).
* **Science replication (`GPQA-D`, `k=64`):** Unhealed `gating`/`frequency` loop on 93–97% of prompts; router healing cuts output length **3.6–3.9×** (31K → 8K tokens) and restores accuracy (58.0→60.1%, 55.9→60.6%).
* **Teacher-free CE works too:** `--loss ce` (zero teacher memory) recovers **92–97%** of the KL gain (`EASY-EP k48`: 62.5% vs 63.3% KL; `gating k64`: 56.9% vs 61.4% KL).
* **Mechanism (`router_diag`):** Router healing changes router weights by only **~3.0–3.8%** (`||ΔW||/||W||`) and flips just **5–15%** of top-8 expert assignments — a surgical routing repair, not a full rewrite.

![Router Healing closes the selection gap at k64 and rescues k48](../figs/healsel_math.png)

---

## Act 3 — Domain-Calibrated GPTQ + Router Healing Synergy (61.1 GB → 8.8 GB)

To push well beyond 2× pruning, we combined **EASY-EP pruning** + **Domain-Calibrated 3-bit GPTQ** (expert Hessians weighted by router gate squared, $\sum g^2 x x^\top$, on 160k domain tokens) + **Router Healing**.

* **Calibration domain matters (full 3-bit, 14.5 GB):** Generic WikiText-2 GPTQ *underperforms* simple RTN (−0.65 pooled), while **domain-calibrated GPTQ beats WikiText by +2.4 pts ($z=3.69$)** with zero off-domain penalty.
* **2×2 Synergy at 8.8 GB (7.0× smaller, `k=64` 3-bit):** Replicated across **both** Math and Science:
  * GPTQ alone adds ~0 pts (+0.6 Math, −0.1 Science); Router healing alone adds ~+2 pts (+2.1 Math, +2.0 Science).
  * **Combined:** **+4.9 pts on Math** (`59.7 → 64.6%`, $p=0.003$) and **+3.8 pts on Science** (`59.6 → 63.4%`, $p=0.010$) — matching or beating **32.1 GB bf16 `k=64`** at **3.6× less memory**!
* **Shifted & off-domain transfer (`math k64 GPTQ+heal`, 8.8 GB):**
  * **MATH-500:** `89.6% → 95.6%` (truncation drops 15.4% → 1.0%, 1.8× shorter).
  * **GSM8K:** `92.5% → 93.6%` (0.6% trunc).
  * **Off-domain GPQA-D:** `46.3% → 48.5%` (truncation drops 5×, 10.6% → 2.1% — healing on 20 AIME23 sequences does *not* overfit/hurt off-domain!).
* **Domain nuance on Medical:** Because 3-bit RTN doesn't loop on Medical and only loses 1.6 pts vs bf16, error-guided mixed precision (`k64·errn`, **84.6%** at 8.8 GB) stays slightly ahead of `k64 GPTQ+heal` (83.7%).

![Domain-calibrated GPTQ vs WikiText and RTN across domains](../figs/gptq_domains.png)
![Accuracy vs Memory Pareto Frontier across Math, Science, and Medical](../figs/frontier.png)

---

## Act 4 — Edge-Scale 2D Grid on OLMoE-1B-7B (13.8 GB → 1.9 GB)

To test cross-architecture generality on a compact, edge-deployable MoE (`allenai/OLMoE-1B-7B-0125-Instruct`: 16 layers, **64 experts**, top-8 = 12.5% active, 13.84 GB bf16), we ran a complete **62-configuration 2D sweep** (`k ∈ {64, 48, 40, 32, 24, 16}` × `bits ∈ {2, 3, 4, 6, 8}`) on GSM8K, MATH-500, and MedQA.

* **Sweet spot (4.9× compression):** `k48 + 3-bit Domain GPTQ + Heal` fits in **2.85 GB** at **61.4% GSM8K / 18.0% MATH-500** (**+8.9 pts** over 2.85 GB RTN 52.5% and +4.0 pts over unhealed GPTQ 57.4%). At **3.46 GB**, `k48 + 4-bit GPTQ + Heal` (**63.1% / 20.0%**) actually outperforms unquantized bf16 `k48` (61.6% / 19.2%).
* **Architectural rule of thumb:** Because OLMoE activates 8/64 = **12.5%** of experts per token (twice Qwen3's 8/128 = 6.25%), 50% pruning (`k=32`, ~7.4 GB bf16) already crosses the capacity cliff (35.0% → 45.9% healed), whereas **quantizing first + gentle pruning** (`k48_g3+heal`, **2.85 GB**, 61.4%) is **2.6× smaller and +15.5 pts higher**.
* **H-sel & CE replicate on OLMoE:** At `k=32`, router healing closes the gap across `easyep` (45.9%), `gating` (44.2%; teacher-free CE **44.0%**), and `frequency` (40.7%), while `random` stays dead (**1.7%**). On Medical `k=32` (full 30.2%), `easyep` jumps `11.2% → 23.3%` healed (and `20.8%` at 2.22 GB `g3+heal` vs `11.6%` RTN).

![OLMoE-1B-7B 2D Frontier and (k x bit-width) Heatmap](../figs/olmoe_2d_frontier.png)

---

## Act 5 — 8× Scale to Qwen3-235B-A22B (470 GB) & The Universal KL Law

Does this scale to a frontier-class 235B MoE (`Qwen3-235B-A22B`, 94 layers × 128 experts, 470 GB bf16)?

* **Scale shifts the pruning cliff:** Unlike 30B (where `gating` collapses by `k=80`), 235B absorbs 50% pruning (`k=64`) across methods and hits a sharp **6.3× divergence cliff at `k=48` (62.5% pruned)**: EASY-EP TV `0.079` vs Gating `0.496` / Frequency `0.513`.
* **Stage 3A Math (`K*=48`, ~185 GB, 62.5% pruned — 100% COMPLETE):**
  * `full` (470 GB): **73.3%** mean (AIME24 82.5, AIME25 79.2, HMMT25 58.3)
  * `EASY-EP k48` (~185 GB, unhealed): **69.4%** (ties full on AIME24 at 82.5%!)
  * **`EASY-EP k48 + Router Heal`:** **71.1%** (**+1.7 pts**, AIME25 jumps `71.7 → 78.3%`, within **2.2 pts** of the 470 GB full model despite removing 62.5% of experts!)
  * **All 4 naive controls score 0.0%:** `gating` (0.0%), `gating + KL heal` (0.0%, `val_kl 0.587`), `gating + CE heal` (0.0%, `0.929`), `frequency + KL heal` (0.0%, `0.637`).
  * **Crucial boundary insight:** At moderate pruning (30B `k=64`), router healing rescues naive criteria; at aggressive pruning (235B `k=48`, 62.5% pruned), naive criteria destroy *irrecoverable capacity* — proving EASY-EP's expert selection remains decisive!
* **Universal Post-Heal KL Threshold Law ($n=62$ healed runs across all 3 models):**
  * **Zone 1 (`val_kl_after ≤ 0.07`):** Healthy recovery (~90–100% of full accuracy).
  * **Zone 2 (`0.07 – 0.15`):** Degraded edge.
  * **Zone 3 (`≥ 0.15`):** Irrecoverable capacity cliff.

![Qwen3-235B Scaling and Universal Post-Heal KL Threshold Law](../figs/scaling_q235_and_law.png)

---

## Ruled-Out Axes (Strong Negative Results) & Serving Speed

These negative results are already cleanly tested and ready to cite in our Related Work / Ablations:

1. **Expert Merging (`easyep/merge.py`):** Folding dropped experts into kept experts via alignment + usage weighting scores **7.6%** vs **35.7%** for simply dropping (`math k48`, **−28.1 pts**, $p<0.001$, 100% looping). Qwen3's 128 experts are near-orthogonal (post-alignment cosine ≈ 0.15–0.27), so averaging destroys both experts.
2. **Depth / Layer Pruning (`slurm/divdepth.sbatch`):** Dropping/looping MoE layers incurs **~30× higher divergence per byte saved** than expert pruning without uptraining.
3. **Self-Speculative Drafting (`easyep/divergence.py`, Phase 2):** A pruned subset can draft for the full model with high acceptance (`figs/acceptance_matrix.png`), and cheap teacher-forced TV predicts downstream collapse accurately (`figs/tv_vs_accuracy_math.png`).
4. **Real GPU Serving Throughput (`runs/speed/*.json`, H100 80GB HBM3, TP=1, fixed 256→256 tokens):** No speedup at batch 1 (still top-8 active experts per token), and **1.26×–1.43× higher throughput** at batch 8–64 (plus **3–4× fewer generated tokens** when router healing eliminates looping!).

![Phase 2 Self-Speculative Acceptance Matrix](../figs/acceptance_matrix.png)

---

## Ready-Made Slide Deck Figures (`figs/slides/`)

A ready-to-present multi-page PDF ([`figs/slides/progress_update_figures.pdf`](../figs/slides/progress_update_figures.pdf)) plus individual PNGs live in `figs/slides/`:

| File | What it shows |
|---|---|
| `figs/slides/slide1_pruning_50pct.png` | 50% pruning across Math, Science, Medical (EASY-EP vs Gating/Freq/Random) |
| `figs/slides/slide2_router_healing.png` | Before vs. after router healing across all k64/k48/k32 configs |
| `figs/slides/slide3_ours_vs_easyep.png` | Our 8.8 GB method vs. 32.1 GB EASY-EP across all domains |
| `figs/slides/slide4_matched_8gb_vs_easyep.png` | Matched-memory (8.8 GB) head-to-head across 5 benchmarks |
| `figs/slides/slide5_ablation_8gb.png` | 2×2 synergy ablation (RTN vs GPTQ × No-Heal vs Heal) |
| `figs/slides/slide6_low_memory_comparison.png` | Ultra-low-memory regime comparison (7.4–10.8 GB) |
| `figs/slides/slide7_accuracy_vs_size.png` | AIME 2024 accuracy vs. model size (GB) curve |
| `figs/slides/slide8_min_memory_95pct.png` | Smallest model retaining ≥95% of full math accuracy (61.1 → 8.8 GB) |
| `figs/slides/slide9_scaling_235b.png` | Qwen3-235B-A22B at 62.5% pruning (Full vs EASY-EP vs +Heal vs Gating/Freq) |
| `figs/olmoe_2d_frontier.png` | OLMoE-1B-7B 2D `(k × bits)` Pareto curve & heatmap |
| `figs/scaling_q235_and_law.png` | Qwen3-235B scaling + Universal `val_kl_after` Threshold Law ($n=62$) |

---

## Live Status & How You Can Jump In Right Now

### Currently in flight on Oscar (as of 2026-12-02)
* **Qwen3-235B continuation (`9959861`, queued after `9853786`):** Running `medical_easyep_k48 + heal` (unhealed landed at 59.0% vs 91.2% full) and **Stage 3C (`math_easyep_k48_g3-math-160k + heal`, 3-bit Domain GPTQ + Heal on 235B!)**, followed by the collapsed medical gating controls.
* **Qwen3-30B controls (`9959935`, `9959936`):** Off-domain eval of `math_easyep_k64 + heal` on GPQA/MedQA (`9959935`), and broader math eval of `mix_easyep_k64` on GSM8K/MATH-500 (`9959936`).

### Great ways for teammates to contribute (zero GPU needed unless you want Oscar!)
1. **Final Paper Drafting (LaTeX / Overleaf):** Every number and paired $p$-value is already verified in `runs/FINDINGS.md` and `figs/*.csv`. Pick any section (Introduction/Motivation, Method, Qwen3-30B Experiments, OLMoE Edge Study, Qwen3-235B Scaling + KL Law, Negative Results / Ablations).
2. **Final Presentation Deck:** Pull PNGs directly from `figs/` and `figs/slides/`, or customize plots in `src/easyep/viz_slides.py` / `src/easyep/viz_cross.py`.
3. **Deep-Dive Statistical & Mechanistic Analysis (CPU-only!):**
   * Run `uv run python -m easyep.paired` on OLMoE / Qwen3-235B configs for exact bootstrap CIs and $p$-values.
   * Analyze `router_diag` across all 62 `easyep_heal.json` files (layer-by-layer weight deltas, entropy shifts, dead-expert counts across 7B / 30B / 235B).
4. **Syncing Final Oscar Jobs:** Once `9959861`, `9959935`, and `9959936` finish, rsync them and rebuild figures (see [`docs/AGENT_PLAYBOOK.md`](AGENT_PLAYBOOK.md) for the 1-line command or AI agent prompt).
