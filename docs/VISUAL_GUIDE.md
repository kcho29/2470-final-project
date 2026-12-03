# Visual Project Guide for Groupmates

*Last updated: 2026-12-03*

This guide walks through **everything built, discovered, qualified, and ruled out** across all **6 MoE architectures / 5 labs / 4 domains**, so you can jump straight into writing the paper, building slides, or running follow-up analyses without overclaiming.

> Also see:
> - [`README.md`](../README.md) — full narrative summary, per-checkpoint headline tables, and limitations.
> - [`docs/SAMPLE_OUTPUTS.md`](SAMPLE_OUTPUTS.md) — curated qualitative outputs across all 6 models (in-domain + OOD).
> - [`docs/ARCHITECTURE_GUIDE.md`](ARCHITECTURE_GUIDE.md) — codebase & mathematical reference.
> - [`runs/FINDINGS.md`](../runs/FINDINGS.md) — complete numerical tables & paired bootstrap $p$-values.

---

## The Research Arc (6 Acts)

```mermaid
flowchart TD
    A["Act 1: Routing Collapse vs. Capacity Loss<br/>EASY-EP on Qwen3-30B + Router Healing (0.03% params)<br/>+ Qwen3-235B (K*=48) Capacity-Cliff Boundary"] --> B["Act 2: Mixed Precision (errn) & Domain GPTQ × Heal<br/>Goal B errn (+1.07 pooled, z=3.37; Med 84.6%)<br/>2×2 GPTQ × Heal synergy at 8.8 GB (+4.9 Math, +3.8 Sci)"]
    B --> C["Act 3: Cross-Architecture Trade-offs (6 MoEs / 5 Labs)<br/>Expert count & active fraction govern prune vs. quantize<br/>(Qwen3-30B, OLMoE, Moonlight, DSV2-Lite, Mixtral)"]
    B --> D["Act 4: Targeted Scale-QAT (0 Extra Bytes)<br/>Rescues degraded configs (+6 to +16 pts)<br/>Slightly regresses on already-healthy configs"]
    B --> E["Act 5: Specialization Cost & OOD Coding Drop<br/>30B: 92.1% -> 0.6–1.8% OOD -> 88–92% In-Domain<br/>Moonlight/DSV2-Lite OOD differences (confounded)"]
    B --> F["Act 6: Within-Model Post-Heal KL Diagnostic<br/>Strong rank signal for router-only KL healing<br/>(Not a universal cutoff; explicit counterexamples)"]
```

---

## Act 1 — Lead Finding: Routing Collapse vs. Capacity Loss (and the 235B Boundary)

### Clean Reproduction of EASY-EP (Qwen3-30B-A3B)

The EASY-EP paper ([arXiv 2504.06792](https://arxiv.org/abs/2504.06792)) scores each routed expert $j$ in layer $\ell$ on 25 domain demos via:
$$\text{score}(\ell, j) = \sum_{t} g_{t,j} \cdot \|e_{t,j}\|_2 \cdot \bigl(1 - \cos(h_t, h_t + \text{MoE}(h_t))\bigr)$$

* **Zero eval leakage:** Math calibrates on AIME 2023 → evaluates on AIME 2024/25 + HMMT 2025; Science calibrates on GPQA-Main *minus* Diamond → evaluates on GPQA-Diamond; Medical calibrates on MedQA train → evaluates on MedQA test.
* **At 50% pruning (`k=64`, 32.1 GB vs. 61.1 GB full):** EASY-EP preserves accuracy across all 3 domains (**62.2%** vs. 67.6% Math; **63.0%** vs. 63.3% Science; **84.7%** vs. 86.6% Medical), while `gating` and `frequency` collapse on Math (**3.5%**, 100% looping to 32K tokens).

![Methods at k=64 across Math, Science, and Medical](../figs/methods_at_k64.png)
![Accuracy vs experts kept on Math](../figs/acc_vs_experts.png)

### Why Pruned MoEs Collapse: Routing Miscalibration First, Capacity Loss Later (H-sel)

Freezing all experts and updating **only the 48 router matrices** (4.7M parameters = **0.03% of the model**, 20 demos, ~20 min on 1 GPU) using KL distillation or **teacher-free CE (`--loss ce`)**:

* **Qwen3-30B Math `k=64`:** `gating` jumps **3.5% → 61.4%** (+57.9 pts, $p<0.001$) and `frequency` jumps **3.5% → 62.5%** (+59.0 pts) — within 1–2 pts of healed `EASY-EP` (**63.6%**).
* **Qwen3-30B Math `k=48` (62.5% pruned):** `EASY-EP` jumps **35.7% → 63.3%** (+27.6 pts, $p<0.001$).
* **Controls:** `random k64 + heal` stays at **0.0%**; `EASY-EP k32 + heal` plateaus at **27.2%** (true capacity loss).
* **Mechanism (`router_diag`):** Surgical **~3.0–3.8%** router weight delta flipping 5–15% of top-8 assignments, eliminating 32K-token repetition loops (3–4× shorter outputs).
* **Replications & Teacher-Free CE:** Replicates on Science GPQA-D (`gating` 58.0% → 60.1%, `frequency` 55.9% → 60.6%, cutting 93–97% looping by 3.6–3.9×), and on OLMoE (`k32`), Moonlight (`k32`), and DeepSeek-V2-Lite (`k32`). Teacher-free CE (`--loss ce`) retains **92–97%** of the KL gain with zero teacher memory.

![Router Healing closes the selection gap at k64 and rescues k48](../figs/healsel_math.png)

### The Qwen3-235B-A22B (`K*=48`, 62.5% Pruned) Capacity-Cliff Boundary

Scaling 8× to **Qwen3-235B-A22B** (94L × 128 experts, 470.2 GB → ~185 GB at `k=48`) marks where expert selection matters decisively again:

* **Math (`K*=48`):** `EASY-EP` keeps **69.4% → 71.1%** healed (vs. 73.3% full; AIME24 81.7%, AIME25 78.3%, HMMT25 53.3%), whereas **all 4 naive controls remain at 0.0%** (`gating`, `gating+KL`, `gating+CE`, `frequency+KL`, `val_kl_after` 0.587–0.929). (Coarse Mixtral `gating k6/k4` ± KL/CE also stays at **0.0–0.2%**.)
* **Medical (`K*=48` — critical strict vs. lenient audit):** Do **not** cite a "+31.4 pt clinical accuracy jump." Auditing the raw `.jsonl` responses showed unhealed `medical_easyep_k48` scored **59.0% strict / 87.5% lenient** because **401 of 1,273 responses emitted `boxed{X}` missing the leading backslash `\`**. Router healing (**90.4%** strict & lenient, **0** missing backslashes) fixes all 401 formatting errors and adds a genuine **+2.9 pts** lenient clinical gain (within 0.8 pts of 470 GB full 91.2%), consistent with its modest validation KL shift (`0.117 → 0.098`).

---

## Act 2 — Goal B (`errn` Mixed Precision) & 2×2 Domain GPTQ × Router Healing Synergy

### Goal B: Error-Guided Mixed-Precision Bit Allocation (`errn`)

* **12 matched-memory pairs (3 domains × `k64/k80/k96/full`):** Per-layer normalized error allocation (`errn`) beats uniform 3-bit RTN by **`+1.07 ± 0.62` pooled ($z=3.37$, positive in 10 of 12 pairs)** — e.g., `k80·errn` (10.2 GB) reaches **64.7%** Math (+3.9, $p=0.01$), **63.0%** Science, and **85.7%** Medical.
* **~3.5-bit vs. uniform 4-bit (9 pairs):** `errn` matches or beats uniform 4-bit while saving 0.9–1.9 GB (**`+0.56 ± 0.58`, $z=1.9$**).
* **Medical 8.8 GB highlight & domain specificity:** `medical_easyep_k64 · errn` (**84.6%**) is statistically indistinguishable from 32.1 GB bf16 `k64` (**84.7%**, $p=1.0$) and beats wrong-domain math-calibrated `errn` (**73.2%**) by **+11.4 pts ($p=3\times 10^{-23}$)**.
* *Caveat:* `errn` degrades near the 2-bit floor and loops on fragile `math k64 @ 8.8 GB` (`56.8%` vs. `59.7%` RTN).

### 2×2 Domain GPTQ × Router Healing Synergy (8.8 GB, 6.9× Smaller)

* **Calibration domain matters:** Generic WikiText-2 GPTQ underperforms RTN (−0.65 pooled), whereas **domain-calibrated GPTQ** beats WikiText-2 by **+2.4 pts ($z=3.69$)**.
* **Replicated 2×2 Synergy at 8.8 GB:** Neither GPTQ alone (+0.6 Math, −0.1 Science) nor router healing alone (+2.1 Math, +2.0 Science) matches the combined pipeline: **+4.9 pts on Math** (`59.7% → 64.6%`, $p=0.003$) and **+3.8 pts on Science** (`59.6% → 63.4%`, $p=0.010$). On Medical `k64`, GPTQ+Heal (`83.0%` at 57k / `83.7%` at 160k) does not beat RTN (`83.1%`) because medical RTN only lost 1.6 pts and wasn't looping; `errn` (**84.6%**) stays best.
* **No overfitting off-domain:** Healing `math k64` on 20 AIME 2023 demos improves MATH-500 (`89.6% → 95.6%`), GSM8K (`92.5% → 93.6%`), and off-domain GPQA-D (`46.3% → 48.5%`, 5× less truncation) and MedQA (`20.4% → 24.7%`).

![Domain-calibrated GPTQ vs WikiText and RTN across domains](../figs/gptq_domains.png)
![Accuracy vs Memory Pareto Frontier across Math, Science, and Medical](../figs/frontier.png)

---

## Act 3 — Cross-Architecture Trade-offs Across 6 MoEs (5 Labs)

The routing-healing and domain-GPTQ pattern holds across architectures, with **model-dependent prune-vs-quantize trade-offs** governed by expert count and active fraction (avoid claiming uniform "5×–8.8×" compression across models):

* **Qwen3-30B (128 exp, 6.25% active):** Pruning + 3-bit GPTQ + heal (`8.80 GB`, **64.6%** M3) genuinely beats quantizing the whole model to 3-bit (`14.5 GB`, 64.0% RTN / 65.1% GPTQ).
* **OLMoE-1B-7B (64 exp, 12.5% active, 13.84 GB):** Pruning buys a modest extra step over quantizing alone: `k48_g3 + heal` (**2.85 GB**, **61.4%** GSM8K / 18.0% MATH-500, `+8.9` over `k48_q3` RTN, $p<0.0001$) vs. `full_g3 + heal` (**3.49 GB**, **63.3%** / 18.6%). Pruning 50% (`k32`) already hits capacity loss (35.0% → 45.9% healed).
* **Mixtral-8x7B (8 exp, 25% active, 94.12 GB):** Quantizing alone (`full_g3 + heal`, **20.96 GB**, **78.4%** GSM8K) is **statistically indistinguishable from 94.1 GB full (`78.1%`, $p=0.84$)** and is the strongest point on the curve (**+18.5** over `full_q3` RTN, $p<0.0001$). Pruning to `k6_g3 + heal` (**16.52 GB**, **74.1%**, `+16.1` over RTN, $p<0.0001$) saves 4.4 GB at a ~4-pt cost. All `gating k6/k4` (± KL/CE) collapse to **0.0–0.2%**.
* **Moonlight-16B (sigmoid + 2 shared, 31.85 GB) vs. DeepSeek-V2-Lite (unnormalized softmax + 2 shared, 31.34 GB):** At matched 64-expert / 2-shared-expert / MLA geometry, Moonlight absorbs `k32` smoothly (`83.8% → 80.1% → 84.0%` healed; `k32_g3+heal` **79.2%** at **5.67 GB**), while DeepSeek-V2-Lite drops sharply at `k32` (`69.6% → 19.9% → 43.1%` healed; `k32_q3` RTN 3.3%). *(Note: pretraining recipes also differ across the two models.)*

![Small MoE compression accuracy, weight footprint, and consumer-GPU runtime VRAM fit](../figs/small_models_compression.png)
![Accuracy vs Model Size across all 6 MoE architectures](../figs/frontier_6models_grid.png)
![OLMoE-1B-7B 2D Frontier and Heatmap](../figs/olmoe_2d_frontier.png)
![Router Architecture comparison across all 6 MoEs](../figs/router_arch_ab.png)

---

## Act 4 — Targeted Scale-QAT: Rescues Degraded Configs, Regresses Slightly on Healthy Ones

**Scale-QAT** (`QuantScaleLinear`: frozen $b$-bit integer codes + trainable `fp16` group scales in log-multiplier space + router, attention LoRA, norms → **0 extra storage bytes**) is a **targeted rescue**, not a universal upgrade:

* **Large gains on badly degraded configs:**
  * `OLMoE k32_g3` (2.22 GB): **34.6% → 49.3%** (**+14.6 pts**, $p<0.0001$).
  * `OLMoE k40_2stage` (2.54 GB): **52.2% → 58.3%** (**+6.1 pts**, $p=0.0001$).
  * `DeepSeek-V2-Lite k32_g3` (5.17 GB): **37.9% → 53.5%** (**+15.6 pts**, $p<0.0001$).
* **Slight regressions on already-healthy configs:**

| Config | Metric | Router-Only Heal | + Scale-QAT | Delta ($p$) |
|---|---|---:|---:|---|
| `Qwen3-30B k48_g3` | Math M3 | **61.4%** | 57.8% | −3.6 pts |
| `OLMoE k48_g3` | GSM8K | **61.4%** | 60.0% | −1.4 pts ($p=0.32$) |
| `Mixtral k6_g3` | GSM8K | **74.1%** | 72.9% | −1.2 pts ($p=0.37$) |
| `Moonlight k32_g3` | GSM8K | **79.2%** | 77.8% | −1.4 pts ($p=0.26$) |

* **Honest Qwen3-30B notes:**
  * 2-bit `math_easyep_k64_g2 + Scale-QAT` (**6.96 GB**, **40.0%** M3, 37.5% AIME24 truncation) is outperformed by 3-bit `math_easyep_k48_g3 + heal` at nearly the same size (**7.36 GB**, **61.4%** M3) — do not compare against 2-bit `full_q2` RTN as a strawman.
  * Coding `code_easyep_k64_g3 + Scale-QAT` (**8.80 GB**, **92.1% HumanEval / 78.2% MBPP**) is within noise of matched-size RTN (`87.8% / 82.5%`, $p=0.14$ / $p=0.11$) and full (`92.1% / 82.9%`, $p=1.0$ / $p=0.12$).

![Scale-QAT recovery on degraded configs at matched storage bytes](../figs/scale_qat_breakthrough.png)

---

## Act 5 — Specialization Cost: OOD Coding Drop & Confounded Cross-Model Differences

Domain-specialized MoE compression only makes sense when the deployment domain is narrow and known in advance:

* **Qwen3-30B:** Full **92.1% HumanEval / 82.9% MBPP** → OOD Math (`k64`, `k64_g3+heal`) & OOD Mix (`k64`) collapse to **0.6–1.8% / 0.0%** (44–46% truncation; writing math prose instead of Python `return`; see [`SAMPLE_OUTPUTS.md`](SAMPLE_OUTPUTS.md)) → In-domain `lcb_v3` calibration restores **88–92% HumanEval / 78–83% MBPP** across 8.8–32.1 GB.
* **Moonlight-16B & DeepSeek-V2-Lite (strictly per-checkpoint numbers):**
  * **Moonlight (7.09 GB):** OOD math-compressed `k48_g3 + heal` retains **55.5% HE / 47.1% MBPP** (`+Scale-QAT`: **51.2% / 44.0%**); in-domain `code_easyep_k48_g3 + Scale-QAT` reaches **65.9% HE / 61.5% MBPP** (full: 74.4% / 65.4%).
  * **DeepSeek-V2-Lite (6.58 GB):** OOD math-compressed `k48_g3 + heal` drops sharply from **55.5% → 18.9% HE** and **43.6% → 14.4% MBPP**; in-domain code calibration recovers **+23.2 pts HE** ($p<0.0001$): **`code_easyep_k48_g3 + heal` = 42.1% HE / 33.1% MBPP**, and **`code_easyep_k48_g3 + Scale-QAT` = 39.6% HE / 37.0% MBPP**. *(Never mix 42.1% from router-heal with 37.0% from Scale-QAT!)*
* **Treat shared-expert cushioning as an observation with confounds, not a proven principle:** Qwen3-30B is a long-chain thinking model (~4K tokens, truncating on 44–46% of OOD coding prompts) whereas Moonlight and DeepSeek-V2-Lite emit short chat completions; pruning fractions also differ (`k64/128` = 50% vs. `k48/64` = 25% — at 50% pruned `k32`, OOD HE drops to 34.1% on Moonlight and 4.3% on DSV2-Lite); and DeepSeek-V2-Lite still drops sharply despite having 2 shared experts.

![Coding performance: OOD Math compression vs In-Domain Code compression across 3 MoE architectures](../figs/ood_coding_cliff.png)

---

## Act 6 — Post-Heal Validation KL as a Within-Model Diagnostic (Not a Universal Law)

For **router-only KL healing within a single model and domain**, `val_kl_after` correlates strongly with downstream accuracy retention and quickly flags collapsed configs (e.g., 235B `gating`/`freq` controls at KL 0.587–0.929 → 0.0% vs. `easyep` at 0.051 → 71.1%).

**Caveats to include whenever citing this figure:**
1. **Within-model rank correlation, not a universal cross-architecture cutoff:** Counterexamples include 2-bit MATH-500 (`Moonlight k48_g2`: 20% retention at KL `0.056`; `Mixtral k6_g2`: 17% at KL `0.061`), Mixtral `k4` (`39%` at KL `0.068`), and OLMoE medical (`82%` at KL `0.541`).
2. **Objective & parameter-count differences:** Teacher-free CE optimizes a different loss, and Scale-QAT updates many more parameters, decoupling validation KL from downstream accuracy.
3. **Optimistic absolute values:** Validation KL is computed on the same 5 held-out sequences used for best-step checkpoint selection.

![Qwen3-235B scaling boundary and post-heal validation KL diagnostic across 6 MoEs](../figs/scaling_q235_and_law.png)

---

## Ruled-Out Axes (Negative Results), Limitations & Practical Payoff

### Negative Results & Phase 2
1. **Expert Merging (`easyep/merge.py`):** **−28.1 pts** vs. dropping (`7.6%` vs. `35.7%`, $p<0.001$) — Qwen3 experts are near-orthogonal (post-alignment cosine 0.15–0.27).
2. **Depth / Layer Pruning (`slurm/divdepth.sbatch`):** **~30× higher divergence per byte saved** than expert pruning.
3. **Self-Speculative Drafting (`easyep/divergence.py`, Phase 2):** High acceptance rates (`figs/acceptance_matrix.png`); cheap TV screening reliably flags collapse and coarse tradeoffs, though it misses fine allocator rankings (<0.01 TV) and long-horizon looping.

![Phase 2 Self-Speculative Acceptance Matrix](../figs/acceptance_matrix.png)

### Limitations & Practical Payoff
* **Memory savings, not batch-1 latency:** On an H100 80GB (`runs/speed/`, TP=1, fixed 256→256 tokens), pruned Qwen3-30B runs at **`0.94×` at batch 1** (active experts per token stay top-8). Speedup appears at **batch 8–64 (`1.03–1.43×`)**, plus **3–4× fewer generated tokens** when router healing eliminates 32K-token repetition loops.
* **Single calibration draw:** Every checkpoint is built once from a single 25-demo split (20 train / 5 val); calibration-sample and healing-seed variance are not yet measured (top future work).
* **Thinner `n=1` evaluation on newer models:** Qwen3-30B has the deepest multi-sample, multi-domain, 2×2-controlled evidence; Moonlight, DeepSeek-V2-Lite, Mixtral, and OLMoE use `n=1` on GSM8K/MATH-500/HumanEval/MBPP (with paired bootstrap $p$-values reported for key comparisons).

---

## Ready-Made Presentation Figures (`figs/` & `figs/slides/`)

| File | What it shows |
|---|---|
| `figs/slides/slide1_pruning_50pct.png` | 50% pruning across Math, Science, Medical (EASY-EP vs. Gating/Freq/Random) |
| `figs/slides/slide2_router_healing.png` | Before vs. after router healing across k64/k48/k32 on Qwen3-30B |
| `figs/slides/slide3_ours_vs_easyep.png` | 8.8 GB compressed pipeline vs. 32.1 GB EASY-EP across domains |
| `figs/slides/slide4_matched_8gb_vs_easyep.png` | Matched-memory (8.8 GB) head-to-head across 5 benchmarks |
| `figs/slides/slide5_ablation_8gb.png` | 2×2 synergy ablation (RTN vs. GPTQ × No-Heal vs. Heal) |
| `figs/slides/slide6_low_memory_comparison.png` | Low-memory comparison (8.8 GB vs. 10.8 GB 2-bit RTN) |
| `figs/slides/slide7_accuracy_vs_size.png` | AIME 2024 accuracy vs. model size (GB) curve |
| `figs/slides/slide8_min_memory_95pct.png` | Smallest Qwen3-30B math model retaining ≥95% of full accuracy (61.1 → 8.8 GB) |
| `figs/slides/slide9_scaling_235b.png` | Qwen3-235B scaling boundary at `K*=48` |
| `figs/small_models_compression.png` | Small & edge MoE compression summary (OLMoE, DSV2-Lite, Moonlight) + consumer-GPU runtime VRAM fit |
| `figs/frontier_6models_grid.png` | 2×3 Accuracy-vs-Memory Pareto curves across all **6 MoE architectures** |
| `figs/olmoe_2d_frontier.png` | OLMoE-1B-7B 2D `(k × bits)` Pareto curve, targeted Scale-QAT recovery, and heatmap |
| `figs/scale_qat_breakthrough.png` | Scale-QAT / 2-Stage gains on degraded configs at matched storage bytes (0 extra bytes) |
| `figs/ood_coding_cliff.png` | OOD Coding drop vs. In-Domain Code calibration across Qwen3-30B, Moonlight, and DSV2-Lite |
| `figs/router_arch_ab.png` | Pruning tolerance and router-healing recovery across all 6 MoE models |
| `figs/scaling_q235_and_law.png` | Qwen3-235B boundary + within-model post-heal validation KL diagnostic ($n=128$, 6 models) |
