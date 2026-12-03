# Domain-Aware MoE Compression

**Why do pruned Mixture-of-Experts (MoE) LLMs collapse — and how far can domain-aware pruning, mixed-precision or GPTQ quantization, and lightweight router adaptation compress them using ~25 calibration examples?**

This repository presents a from-scratch reproduction of **EASY-EP** ([arXiv 2504.06792](https://arxiv.org/abs/2504.06792)) and a systematic empirical study of domain-aware MoE compression across **6 MoE architectures from 5 labs** (**Qwen3-30B-A3B**, **Qwen3-235B-A22B**, **OLMoE-1B-7B**, **Moonlight-16B-A3B**, **DeepSeek-V2-Lite**, **Mixtral-8x7B**), **4 domains** (Math, Science, Medical, Code), and **664 benchmark evaluations** (including **128 healed runs**).

> **Documentation Map**
> - **This `README.md`** — complete narrative summary, headline tables, limitations, and key figures.
> - **[`docs/ARCHITECTURE_GUIDE.md`](docs/ARCHITECTURE_GUIDE.md)** — technical deep dive into every module in `src/easyep/`, mathematical formulations, multi-family MoE hooks, and engineering invariants.
> - **[`docs/SAMPLE_OUTPUTS.md`](docs/SAMPLE_OUTPUTS.md)** — side-by-side qualitative outputs across all 6 models on both **in-domain** and **out-of-domain (OOD)** prompts.
> - **[`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md)** — teammate onboarding guide, slide-deck figure catalog (`figs/slides/`), and negative results.
> - **[`runs/FINDINGS.md`](runs/FINDINGS.md)** — chronological lab notebook with full tables and paired bootstrap $p$-values.
> - **[`AGENTS.md`](AGENTS.md)** & **[`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md)** — Oscar HPC cluster setup, two-venv architecture, and runnable CLI recipes.

---

## Executive Summary

In sparse MoE LLMs, **90%–97% of weights reside in routed experts** (58.0 / 61.1 GB on Qwen3-30B-A3B; ~450 / 470 GB on Qwen3-235B-A22B), while only a small subset is active per token. Using **20–25 domain demonstrations** with **zero evaluation leakage**, our experiments establish four main findings:

1. **Routing Collapse vs. Capacity Loss (Lead Finding):** Pruned MoEs fail from *routing miscalibration* well before they lose underlying knowledge. On Qwen3-30B at 50% pruning (`k=64`), retraining **only the router** (0.03% of parameters, 20 demos, ~3% weight change flipping 5–15% of top-8 assignments) lifts collapsed `gating` and `frequency` pruning from **3.5% → 61.4% / 62.5%** — within 1–2 pts of healed `EASY-EP` (**63.6%**) — while `random + heal` remains at **0.0%**. This holds on Science (GPQA-D), OLMoE, Moonlight, and DeepSeek-V2-Lite, and works even with **teacher-free CE** (`--loss ce`, 92–97% of KL gain). Conversely, at the **Qwen3-235B-A22B (`K*=48`, 62.5% pruned) boundary**, expert selection matters decisively again: `EASY-EP` retains **69.4% → 71.1%** (vs. 73.3% full), while all four naive controls (`gating`, `gating+KL`, `gating+CE`, `frequency+KL`) stay at **0.0%**.
2. **2×2 Domain GPTQ × Router Healing Synergy:** Combining EASY-EP pruning, domain-calibrated 3-bit GPTQ (which beats WikiText-2 calibration by **+2.4 pts**, $z=3.69$), and router healing on Qwen3-30B at **8.8 GB** (6.9× smaller) yields a replicated synergy over matched-size RTN: **+4.9 pts on Math** ($p=0.003$) and **+3.8 pts on Science** ($p=0.010$).
3. **Error-Guided Mixed-Precision Bit Allocation (`errn`, Goal B):** Allocating per-expert bit-widths from domain quantization error beats matched-memory uniform 3-bit RTN by **`+1.07 ± 0.62` pooled across 12 pairs** (3 domains × `k64/k80/k96/full`, $z=3.37$, positive in 10 of 12 pairs), and at ~3.5 average bits matches or beats uniform 4-bit while saving 0.9–1.9 GB (`+0.56 ± 0.58`, $z=1.9$). On Medical at 8.8 GB, `k64·errn` (**84.6%**) is statistically indistinguishable from 32.1 GB bf16 `k64` (**84.7%**, $p=1.0$) and outperforms wrong-domain math-calibrated `errn` by **+11.4 pts** ($p=3\times 10^{-23}$).
4. **Model-Dependent Trade-offs, Targeted Scale-QAT, and Specialization Cost:** Across 6 architectures, optimal prune-vs-quantize trade-offs depend strongly on expert count and active fraction (favoring pruning + quantization on 128-expert Qwen3, modest pruning on 64-expert OLMoE, and pure 3-bit quantization on 8-expert Mixtral). Optional **Scale-QAT** provides large gains on badly degraded configs (+6 to +16 pts) but slightly regresses on already-healthy checkpoints. Domain specialization carries a steep OOD penalty (especially on coding), making it suitable only when the target domain is narrow and known in advance.

```mermaid
flowchart LR
    C["~25 Domain Demos<br/>(zero eval leakage)"] --> S1["1. EASY-EP Pruning<br/>Score: g · ||e|| · (1 - cos)<br/>Select M experts per layer"]
    S1 --> S2["2. Quantization<br/>Domain GPTQ (3b) or<br/>Error-Guided Mixed Bits (errn)"]
    S2 --> S3["3. Router Healing<br/>~0.03% params · 200 steps<br/>KL or teacher-free CE"]
    S3 --> S4["4. Optional Scale-QAT<br/>Only for degraded configs<br/>(0 extra storage bytes)"]
    S4 --> E["Domain-Specialized MoE<br/>(Memory- & Domain-Bounded)"]
```

### Headline Results Across All 6 Architectures (One Checkpoint per Row)

*Each row reports a **single checkpoint** evaluated strictly on its own benchmark suite; math-calibrated and code-calibrated checkpoints are never combined on the same row. Footprints follow analytic GPTQ group-128 storage (`quant.model_bytes`, non-expert weights in bf16). Math M3 = mean pass@1 across AIME 2024, AIME 2025, and HMMT Feb 2025.*

| Model (Lab) | MoE Design | Domain | Full bf16 | Checkpoint Config | Size (Ratio) | Result (This Checkpoint) | Full Baseline |
|---|---|---|---:|---|---:|---|---|
| **Qwen3-30B-A3B** (Alibaba) | 48L × 128 exp, top-8, 0 shared | Math | 61.06 GB | `math_easyep_k64_g3 + heal` | **8.80 GB (6.9×)** | **64.6%** M3 (+4.9 vs RTN, $p=0.003$) · **95.6%** MATH-500 | 67.6% / 97.0% |
| **Qwen3-30B-A3B** (Alibaba) | 48L × 128 exp, top-8, 0 shared | Science | 61.06 GB | `science_easyep_k64_g3 + heal` | **8.80 GB (6.9×)** | **63.4%** GPQA-D (+3.8 vs RTN, $p=0.010$) | 63.3% |
| **Qwen3-30B-A3B** (Alibaba) | 48L × 128 exp, top-8, 0 shared | Medical | 61.06 GB | `medical_easyep_k64 + errn` | **8.80 GB (6.9×)** | **84.6%** MedQA (matches 32.1 GB bf16 `k64` 84.7%, $p=1.0$) | 86.6% |
| **Qwen3-30B-A3B** (Alibaba) | 48L × 128 exp, top-8, 0 shared | Code | 61.06 GB | `code_easyep_k64_g3 + Scale-QAT` | **8.80 GB (6.9×)** | **92.1%** HE / **78.2%** MBPP (n.s. vs RTN 87.8%/82.5% & full) | 92.1% / 82.9% |
| **Qwen3-235B-A22B** (Alibaba) | 94L × 128 exp, top-8, 0 shared | Math | 470.2 GB | `math_easyep_k48 + heal` (62.5% pruned) | **~185 GB (2.5×)** | **71.1%** M3 (all 4 naive `gating`/`freq` controls = **0.0%**) | 73.3% |
| **Qwen3-235B-A22B** (Alibaba) | 94L × 128 exp, top-8, 0 shared | Medical | 470.2 GB | `medical_easyep_k48 + heal` (62.5% pruned) | **~185 GB (2.5×)** | **90.4%** MedQA strict & lenient (+2.9 lenient vs unhealed 87.5%\*) | 91.2% |
| **OLMoE-1B-7B** (AllenAI) | 16L × 64 exp, top-8, 0 shared | Math | 13.84 GB | `math_easyep_k48_g3 + heal` | **2.85 GB (4.9×)** | **61.4%** GSM8K / **18.0%** MATH-500 (+8.9 vs RTN, $p<0.0001$) | 66.2% / 23.2% |
| **OLMoE-1B-7B** (AllenAI) | 16L × 64 exp, top-8, 0 shared | Math | 13.84 GB | `math_easyep_k32_g3 + Scale-QAT` | **2.22 GB (6.2×)** | **49.3%** GSM8K / **11.8%** MATH-500 (+14.6 vs router-only, $p<0.0001$) | 66.2% / 23.2% |
| **Moonlight-16B** (Moonshot AI) | 26L × 64 exp, sigmoid, 2 shared | Math | 31.85 GB | `math_easyep_k32_g3 + heal` | **5.67 GB (5.6×)** | **79.2%** GSM8K / **52.2%** MATH-500 (+7.3 vs RTN) | 83.8% / 67.8% |
| **Moonlight-16B** (Moonshot AI) | 26L × 64 exp, sigmoid, 2 shared | Code | 31.85 GB | `code_easyep_k48_g3 + Scale-QAT` | **7.09 GB (4.5×)** | **65.9%** HE / **61.5%** MBPP | 74.4% / 65.4% |
| **DeepSeek-V2-Lite** (DeepSeek) | 26L × 64 exp, top-6, 2 shared | Math | 31.34 GB | `math_easyep_k48_g3 + heal` | **6.58 GB (4.8×)** | **61.5%** GSM8K / **16.4%** MATH-500 (+16.8 vs RTN) | 69.6% / 25.8% |
| **DeepSeek-V2-Lite** (DeepSeek) | 26L × 64 exp, top-6, 2 shared | Math | 31.34 GB | `math_easyep_k32_g3 + Scale-QAT` | **5.17 GB (6.1×)** | **53.5%** GSM8K / **13.4%** MATH-500 (+15.6 vs router-only, $p<0.0001$) | 69.6% / 25.8% |
| **DeepSeek-V2-Lite** (DeepSeek) | 26L × 64 exp, top-6, 2 shared | Code | 31.34 GB | `code_easyep_k48_g3 + heal` | **6.58 GB (4.8×)** | **42.1%** HE / **33.1%** MBPP (+23.2 HE vs OOD math, $p<0.0001$) | 55.5% / 43.6% |
| **DeepSeek-V2-Lite** (DeepSeek) | 26L × 64 exp, top-6, 2 shared | Code | 31.34 GB | `code_easyep_k48_g3 + Scale-QAT` | **6.58 GB (4.8×)** | **39.6%** HE / **37.0%** MBPP | 55.5% / 43.6% |
| **Mixtral-8x7B** (Mistral/Nous) | 32L × 8 exp, top-2, 0 shared | Math | 94.12 GB | `full_g3 + heal` (quantize-only) | **20.96 GB (4.5×)** | **78.4%** GSM8K / **30.8%** MATH-500 (n.s. vs full 78.1%, $p=0.84$) | 78.1% / 38.2% |
| **Mixtral-8x7B** (Mistral/Nous) | 32L × 8 exp, top-2, 0 shared | Math | 94.12 GB | `math_easyep_k6_g3 + heal` | **16.52 GB (5.7×)** | **74.1%** GSM8K / **22.0%** MATH-500 (+16.1 vs RTN, $p<0.0001$) | 78.1% / 38.2% |

*\*On Qwen3-235B MedQA, unhealed `medical_easyep_k48` scored 59.0% strict / 87.5% lenient because 401/1,273 responses emitted `boxed{X}` missing the leading backslash `\`; see Chapter 1.*

---

## The Research Story (6 Chapters)

### Chapter 1 — Routing Collapse vs. Capacity Loss (and the 235B Boundary)

We first reproduced **EASY-EP** from scratch on **Qwen3-30B-A3B** across Math (calibrated on AIME 2023 → evaluated on AIME 2024/25 + HMMT 2025), Science (GPQA-Main minus Diamond → GPQA-Diamond), and Medical (MedQA train → MedQA test). Each expert $j$ in layer $\ell$ is scored on 25 domain demonstrations by combining router weight, expert output norm, and residual directional shift:

$$\text{score}(\ell, j) = \sum_{t} g_{t,j} \cdot \|e_{t,j}\|_2 \cdot \bigl(1 - \cos(h_t,\, h_t + \text{MoE}_\ell(h_t))\bigr)$$

At 50% expert pruning (`k=64`, 61.1 GB → 32.1 GB), EASY-EP preserves accuracy across all three domains (**62.2%** vs. 67.6% Math; **63.0%** vs. 63.3% Science; **84.7%** vs. 86.6% Medical), whereas naive `Gating` and `Frequency` collapse on Math (**3.5%**, 100% looping to the 32K token limit).

![Accuracy after pruning 50% of experts across Math, Science, and Medical](figs/slides/slide1_pruning_50pct.png)

**Why did `Gating` and `Frequency` collapse — did they discard essential knowledge, or did pruning break the *router*?**

To separate *expert selection* from *routing miscalibration*, we froze every expert and attention weight and fine-tuned **only the 48 router linear layers** (4.7M params — **0.03% of the model**) for 200 steps on 20 calibration sequences (~20 minutes on 1 GPU) using forward KL distillation to the full model (or **teacher-free next-token cross-entropy**, `--loss ce`):

- **At `k=64` on Qwen3-30B Math, collapse is overwhelmingly a routing failure:** Router healing lifts `Gating` from **3.5% → 61.4%** (+57.9 pts, $p < 0.001$) and `Frequency` from **3.5% → 62.5%** (+59.0 pts, $p < 0.001$) — within 1–2 pts of healed `EASY-EP` (**63.6%**). On `EASY-EP k=48` (62.5% pruned), it recovers **35.7% → 63.3%** (+27.6 pts, $p < 0.001$).
- **Controls separate routing from capacity:** `Random k=64 + Heal` stays at **0.0%**, and `EASY-EP k=32 + Heal` plateaus at **27.2%** (true capacity loss).
- **Small surgical weight shift:** Router weights move by only **~3.0–3.8%** (`||ΔW||/||W||`) and flip just **5–15%** of top-8 assignments, eliminating 32K-token repetition loops (3–4× shorter outputs).
- **Replicates across domains, models, and teacher-free CE:** On Science (GPQA-D), router healing eliminates 93–97% looping on `gating` (58.0% → 60.1%, 3.9× shorter) and `frequency` (55.9% → 60.6%, 3.6× shorter). The same pattern replicates on OLMoE (`k32`), Moonlight (`k32`), and DeepSeek-V2-Lite (`k32`). Plain teacher-free CE (`--loss ce`, zero teacher memory) recovers **92–97%** of the KL gain (`gating k64`: 56.9% vs. 61.4% KL; `EASY-EP k48`: 62.5% vs. 63.3% KL).

![Math accuracy before and after router fine-tuning on Qwen3-30B-A3B](figs/slides/slide2_router_healing.png)

#### The Capacity-Cliff Boundary: Qwen3-235B-A22B (`K*=48`, 62.5% Pruned)

Scaling 8× to **Qwen3-235B-A22B** (94 layers × 128 routed experts, 470.2 GB bf16) maps the boundary where expert selection matters decisively again:

- **Math (`K*=48`, ~185 GB):** The larger model absorbs 50% pruning smoothly across methods and hits a sharp separation cliff at **62.5% pruning (`k=48`)**. Here, `EASY-EP` preserves **69.4% → 71.1%** healed (within 2.2 pts of 470 GB full **73.3%**; AIME24 81.7%, AIME25 78.3%, HMMT25 53.3%), whereas **all 4 naive controls stay at 0.0%** (`gating`, `gating+KL`, `gating+CE`, `frequency+KL`, with `val_kl_after` ∈ [0.587, 0.929]). (Coarse Mixtral-8x7B `gating k6/k4` ± KL/CE shows the same irrecoverable **0.0–0.2%** collapse.) Once pruning crosses the capacity cliff for naive criteria, router healing cannot recover missing experts.
- **Medical (`K*=48`, ~185 GB — strict vs. lenient audit):** Unhealed `medical_easyep_k48` scored **59.0% strict**, which initially looked like a 31-pt drop. Auditing the raw `.jsonl` outputs revealed that **401 of 1,273 responses emitted `boxed{X}` missing the leading backslash `\`**; under lenient grading, unhealed `medical_easyep_k48` already achieved **87.5%**. Router healing (`90.4%` strict & lenient, **0** missing backslashes) fixes all 401 formatting errors and adds a genuine **+2.9 pts** lenient clinical gain (within 0.8 pts of 470 GB full **91.2%**), consistent with its small validation KL shift (`0.117 → 0.098`).

---

### Chapter 2 — Mixed-Precision Allocation (`errn`) & Domain GPTQ × Router Healing Synergy

Pruning alone stalls around 2×–2.5× memory reduction (32.1 GB on Qwen3-30B). Pushing further requires combining pruning with quantization. We evaluated two complementary quantization strategies on Qwen3-30B:

#### Goal B: Error-Guided Mixed-Precision Bit Allocation (`errn`)

Measuring per-expert quantization error on 25 calibration demos shows that functional SNR crosses 1 between 3 and 4 bits and error is highly concentrated across experts and layers. Assigning per-expert bit-widths using per-layer normalized output error (`errn`, `easyep.alloc`) consistently improves on uniform RTN:

| Matched-Memory Comparison (Qwen3-30B) | Scope | Pooled Effect (95% CI / $z$) | Highlight |
|---|---|---|---|
| `errn` vs. uniform 3-bit RTN (same keep-count & GB) | 12 pairs (3 domains × `k64/k80/k96/full`) | **`+1.07 ± 0.62` ($z=3.37$)**; positive in **10 / 12** | `k80·errn` (10.2 GB): **64.7%** Math (+3.9, $p=0.01$), **63.0%** Sci, **85.7%** Med |
| `errn` (~3.5 bits) vs. uniform 4-bit RTN (**0.9–1.9 GB smaller**) | 9 pairs (3 domains) | **`+0.56 ± 0.58` ($z=1.9$)** | Matches or beats 4-bit RTN while saving ~10% memory |
| Medical `k64·errn` (8.8 GB) vs. Medical `k64` bf16 (32.1 GB) | MedQA ($n=1{,}273$) | **`−0.1` pts ($p=1.0$)** | **84.6%** vs. 84.7% bf16 — statistically indistinguishable at 3.6× less memory |
| Medical `k64·errn` (med stats) vs. `k64·errn` (**math stats**, 8.8 GB) | MedQA ($n=1{,}273$) | **`+11.4` pts ($p=3\times 10^{-23}$)** | **84.6%** vs. **73.2%** — wrong-domain bit allocation is worse than uniform 3-bit (83.1%) |

*Caveats:* `errn` stops helping near the 2-bit floor and loops on fragile `math k64 @ 8.8 GB` (`56.8%` vs. `59.7%` RTN). Allocating bits from EASY-EP scores alone (`imp`, zero quantization stats) recovers roughly half of `errn`'s gain (`+0.97 ± 0.83` vs. RTN, `−0.57` vs. `errn`).

#### 2×2 Domain GPTQ × Router Healing Synergy (8.8 GB, 6.9× Smaller)

Sequential layer-wise **Domain-Calibrated GPTQ** (`easyep.gptq`, accumulating routed Hessians $H_{\ell,j} = \sum_t g_{t,j}^2 x_t x_t^\top$ on 160k domain tokens) beats WikiText-2 GPTQ by **`+2.4 pts` pooled ($z = 3.69$)** on full 3-bit Qwen3-30B (generic WikiText-2 underperforms simple RTN by `−0.65` pooled). Combining EASY-EP `k64` + 3-bit Domain GPTQ + Router Healing at **8.8 GB** exhibits a clear 2×2 synergy replicated across Math and Science:

| Qwen3-30B `k64` 3-bit (8.8 GB) | RTN (No Heal) | Domain GPTQ (No Heal) | RTN + Router Heal | **Domain GPTQ + Router Heal** | Combined vs. RTN |
|---|---:|---:|---:|---:|---|
| **Math M3** (AIME24/25 + HMMT25) | 59.7% | 60.3% (+0.6) | 61.8% (+2.1) | **64.6%** | **+4.9 pts ($p=0.003$)** |
| **Science** (GPQA-Diamond) | 59.6% | 59.5% (−0.1) | 61.6% (+2.0) | **63.4%** | **+3.8 pts ($p=0.010$)** |
| **Medical** (MedQA) | 83.1% | — | — | 83.0% (57k) / 83.7% (160k) | n.s. (`errn` **84.6%** is best) |

- **Why Medical did not replicate the GPTQ+Heal gain:** Medical `k64` RTN (`83.1%`) only lost 1.6 pts vs. bf16 `k64` (`84.7%`) and had <1% truncation, leaving little routing or quantization degradation for healing to recover; `errn` (`84.6%`) remains the best 8.8 GB medical config.
- **No overfitting to the 20 calibration demos:** Healing `math k64 3b` on 20 AIME 2023 demos also lifts MATH-500 (`89.6% → 95.6%`), GSM8K (`92.5% → 93.6%`), and does not hurt off-domain GPQA-D (`46.3% → 48.5%`, 5× less truncation) or MedQA (`20.4% → 24.7%`).

![Accuracy vs Memory Pareto Frontier across Math, Science, and Medical on Qwen3-30B-A3B](figs/frontier.png)
![Matched-memory 8.8 GB comparison across five benchmarks on Qwen3-30B-A3B](figs/slides/slide4_matched_8gb_vs_easyep.png)

---

### Chapter 3 — Cross-Architecture Trade-offs Across 6 MoEs (5 Labs, 7B → 235B)

Extending the pipeline to **OLMoE-1B-7B**, **Moonlight-16B-A3B**, **DeepSeek-V2-Lite**, **Mixtral-8x7B**, and **Qwen3-235B-A22B** shows that **the core routing-healing and domain-GPTQ pattern generalizes, while the optimal prune-vs-quantize operating point is architecture-dependent** — governed primarily by total expert count and active fraction:

![Accuracy vs Model Size Pareto Frontiers Across All 6 MoE Architectures](figs/frontier_6models_grid.png)

1. **Fine-grained MoEs (`Qwen3-30B`, 128 experts, 6.25% active):** High sparsity gives large pruning headroom. Pruning 50% + 3-bit Domain GPTQ + heal (`8.80 GB`, **64.6%** M3) matches or beats quantizing the unpruned model to 3-bit (`14.5 GB`, 64.0% RTN / 65.1% GPTQ) at 39% less memory.
2. **Mid-granularity edge MoEs (`OLMoE-1B-7B`, 64 experts, 12.5% active):** Pruning buys a modest extra step over quantizing alone: `k48_g3 + heal` (**2.85 GB**, **61.4%** GSM8K / 18.0% MATH-500, `+8.9` over `k48_q3` RTN, $p<0.0001$) vs. `full_g3 + heal` (**3.49 GB**, **63.3%** / 18.6%). Pruning 50% (`k32`) already hits capacity loss (`35.0% → 45.9%` healed).
3. **Coarse top-2 MoEs (`Mixtral-8x7B`, 8 experts, 25% active):** Quantizing alone (`full_g3 + heal`, **20.96 GB**, **78.4%** GSM8K) is **statistically indistinguishable from 94.1 GB full (`78.1%`, $p=0.84$)** and is the strongest point on the curve (**+18.5 pts** over `full_q3` RTN, $p<0.0001$). Pruning to `k6_g3 + heal` (**16.52 GB**, **74.1%**, `+16.1` over RTN, $p<0.0001$) saves 4.4 GB at a ~4-pt cost; `gating k6/k4` (± KL/CE heal) collapses irreversibly to **0.0–0.2%**.
4. **Router-architecture contrast (`Moonlight-16B` vs. `DeepSeek-V2-Lite`, both 64 experts + 2 shared + MLA):** Moonlight (sigmoid router) absorbs 50% pruning cleanly (`83.8% → 80.1% → 84.0%` healed; `k32_g3+heal` at **5.67 GB** scores **79.2%**), whereas DeepSeek-V2-Lite (unnormalized softmax) drops sharply at `k32` (`69.6% → 19.9% → 43.1%` healed; `k32_q3` RTN `3.3%`). *(Because pretraining data and recipes also differ between the two models, we note this as a matched-geometry architectural contrast rather than a single-variable causal ablation.)*

![Small MoE compression accuracy, weight footprint, and consumer-GPU runtime VRAM fit](figs/small_models_compression.png)
![OLMoE-1B-7B 2D Frontier and (k x bit-width) Heatmap](figs/olmoe_2d_frontier.png)
![Pruning tolerance and router-healing recovery across all 6 MoE architectures](figs/router_arch_ab.png)

---

### Chapter 4 — Targeted Scale-QAT: Where It Rescues and Where It Regresses

When aggressive pruning and quantization push a checkpoint into a degraded regime, router-only healing plateaus because quantization error in the surviving experts dominates. **Scale-QAT** (`src/easyep/heal.py --train router,attn,scales,norms`) keeps the exact $b$-bit integer weight codes $(Q - z) \in \mathbb{Z}$ **frozen** and optimizes the per-group `fp16` scales in log-multiplier space $s = s_0 \exp(\text{clamp}(\delta, -2, 2))$ via straight-through `fp16` rounding (plus router, attention LoRA, and RMSNorm weights) — adding **zero extra storage bytes**.

Evaluating Scale-QAT across both degraded and healthy checkpoints reveals a clear boundary:

- **Strong targeted rescue on badly degraded configs:**
  - `OLMoE k32_g3` (2.22 GB): router-only **34.6%** → Scale-QAT **49.3%** (**+14.6 pts**, $p<0.0001$; beats 7.36 GB bf16 `k32+heal` 45.9%).
  - `OLMoE k40_2stage` (2.54 GB): router-only **52.2%** → Scale-QAT **58.3%** (**+6.1 pts**, $p=0.0001$).
  - `DeepSeek-V2-Lite k32_g3` (5.17 GB): router-only **37.9%** → Scale-QAT **53.5%** (**+15.6 pts**, $p<0.0001$; beats 16.8 GB bf16 `k32+heal` 43.1%).
- **Slight regression on already-healthy configs (do not apply blindly):**

| Already-Healthy Config | Metric | Router-Only Heal | + Scale-QAT | Delta ($p$-value) |
|---|---|---:|---:|---|
| `Qwen3-30B k48_g3` (7.36 GB) | Math M3 | **61.4%** | 57.8% | −3.6 pts |
| `OLMoE k48_g3` (2.85 GB) | GSM8K | **61.4%** | 60.0% | −1.4 pts ($p=0.32$) |
| `Mixtral k6_g3` (16.52 GB) | GSM8K | **74.1%** | 72.9% | −1.2 pts ($p=0.37$) |
| `Moonlight k32_g3` (5.67 GB) | GSM8K | **79.2%** | 77.8% | −1.4 pts ($p=0.26$) |

- **Honest assessment on Qwen3-30B 2-bit and Coding:**
  - On Qwen3-30B Math, 2-bit `math_easyep_k64_g2 + Scale-QAT` (`6.96 GB`, **40.0%** M3, 37.5% AIME24 truncation) is clearly outperformed by 3-bit `math_easyep_k48_g3 + heal` at nearly the same size (`7.36 GB`, **61.4%** M3). At ~7 GB, pruning harder while keeping 3 bits beats dropping to 2 bits.
  - On Qwen3-30B Coding (`code_easyep_k64_g3 + Scale-QAT`, `8.80 GB`), **92.1% HumanEval / 78.2% MBPP** is **within noise** of matched-size RTN (`87.8% / 82.5%`, $p=0.14$ / $p=0.11$) and full bf16 (`92.1% / 82.9%`, $p=1.0$ / $p=0.12$).

![Scale-QAT recovers accuracy on degraded configs at zero extra storage bytes](figs/scale_qat_breakthrough.png)

---

### Chapter 5 — The Cost of Specialization: OOD Coding Drop & Architectural Confounds

Domain-specialized MoE compression carries a sharp practical caveat: **it only makes sense when the deployment domain is narrow and known in advance.**

- **Severe OOD Coding drop on Qwen3-30B:** Full bf16 scores **92.1% HumanEval / 82.9% MBPP**. Compressing for Math (`math_easyep_k64`, `math_easyep_k64_g3+heal`) or Math+Science+Medical (`mix_easyep_k64`) collapses coding to **0.6–1.8% HumanEval / 0.0% MBPP** (44–46% truncation; qualitative inspection in [`docs/SAMPLE_OUTPUTS.md`](docs/SAMPLE_OUTPUTS.md) shows the model writing mathematical prose instead of Python `return` syntax). Calibrating on Code (`lcb_v3`) completely restores coding to **88–92% HumanEval / 78–83% MBPP** at 8.8–32.1 GB — that in-domain vs. OOD gap is the primary signal on coding.
- **Moonlight & DeepSeek-V2-Lite OOD observations (confounded, not an established principle):**
  - Math-compressed **Moonlight-16B** (`k48_g3 + heal` / `+ Scale-QAT`, 7.09 GB) retains **55.5% / 51.2% HumanEval** and **47.1% / 44.0% MBPP** OOD (vs. **65.9% / 61.5%** in-domain for `code_easyep_k48_g3 + Scale-QAT`).
  - Math-compressed **DeepSeek-V2-Lite** (`k48_g3 + heal`, 6.58 GB) still drops sharply from **55.5% → 18.9% HumanEval** and **43.6% → 14.4% MBPP**; in-domain code calibration recovers **+23.2 pts HumanEval** ($p<0.0001$: **42.1% / 33.1%** with router-heal; **39.6% / 37.0%** with Scale-QAT).
  - **Important confounds:** We treat the higher OOD coding retention on Moonlight/DeepSeek-V2-Lite relative to Qwen3-30B as an *observation with major confounds*, not an established shared-expert principle: (1) Qwen3-30B is a long-chain thinking model (~4K tokens, truncating on 44–46% of OOD coding prompts), whereas Moonlight and DeepSeek-V2-Lite emit short chat completions; (2) pruning ratios differ (`k64/128` = 50% pruned on Qwen3 vs. `k48/64` = 25% pruned on Moonlight/DSV2-Lite — at 50% pruned `k32`, OOD HumanEval drops to 34.1% on Moonlight and 4.3% on DSV2-Lite); and (3) DeepSeek-V2-Lite still suffers a steep OOD drop despite having 2 shared experts.

![Coding performance: OOD Math compression vs In-Domain Code compression across 3 MoE architectures](figs/ood_coding_cliff.png)

---

### Chapter 6 — Post-Heal Validation KL as a Within-Model Diagnostic (Router-Only KL Healing)

For **router-only KL healing within a given model and domain** ($n = 84$ runs across all 6 architectures), post-heal validation KL to the full model (`val_kl_after`) shows a strong within-model rank correlation with accuracy retention (**OLMoE** $n=33, \rho=-0.91$; **DeepSeek-V2-Lite** $n=10, \rho=-0.98$; **Mixtral** $n=6, \rho=-1.00$; **Moonlight** $n=10, \rho=-0.67$; **Qwen3-30B** $n=21, \rho=-0.55$; **Qwen3-235B** $n=4, \rho=-0.74$; pooled $\rho=-0.88$). It serves as a cheap pre-evaluation diagnostic to rank healthy, degraded, and collapsed configs before spending hours on multi-sample generation (e.g., on Qwen3-235B, `easyep k48+heal` finishes at KL `0.051` → 71.1%, while all collapsed `gating`/`frequency` controls remain at KL `0.587–0.929` → 0.0%).

However, `val_kl_after` is **a within-model rank diagnostic for router-only KL healing, not a universal cross-architecture cutoff**:

1. **Counterexamples break any global threshold:** Including 2-bit MATH-500 (`Moonlight k48_g2`: 20% retention at KL `0.056`; `Mixtral k6_g2`: 17% retention at KL `0.061`), Mixtral `k4` (`39%` MATH-500 retention at KL `0.068`), and OLMoE Medical (`82%` MedQA retention at KL `0.541`) shows that absolute KL thresholds do not transfer across architectures, bit-widths, or task types.
2. **Objective and parameter-count dependence:** Teacher-free CE runs optimize next-token cross-entropy rather than KL, and Scale-QAT updates many more parameters (group scales, attention LoRA, norms), decoupling validation KL from downstream generalization.
3. **Optimistic absolute magnitudes:** Validation KL is measured on the same 5 held-out calibration sequences used for best-checkpoint selection, so reported absolute values are optimistic.

![Qwen3-235B scaling boundary and post-heal validation KL diagnostic across 6 MoE architectures](figs/scaling_q235_and_law.png)

---

## Ruled-Out Axes (Negative Results) & Phase 2 Self-Speculative Drafting

We also tested and ruled out two tempting alternatives and studied Phase 2 self-speculative drafting (details in [`runs/FINDINGS.md`](runs/FINDINGS.md) and [`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md)):

1. **Expert Merging (`easyep/merge.py`) fails (−28.1 pts):** Folding dropped experts into kept experts via neuron alignment + usage-weighted averaging scores **7.6%** vs. **35.7%** for simply dropping (`math k48`, $p < 0.001$). Post-alignment cosine similarity across Qwen3's 128 experts is only 0.15–0.27 (near-orthogonal), so averaging blurs both experts.
2. **Layer / Depth Pruning (`slurm/divdepth.sbatch`) fails:** Dropping or weight-tying MoE layers incurs **~30× higher divergence per byte saved** than expert pruning.
3. **Self-Speculative Drafting (`easyep/divergence.py`, Phase 2):** Domain-pruned models achieve high token acceptance as self-speculative drafters for the full model, and cheap teacher-forced TV divergence reliably screens coarse failures (collapse, budget, wrong-domain stats), though it misses fine allocator rankings (<0.01 TV) and long-horizon looping.

![Phase 2 self-speculative acceptance matrix](figs/acceptance_matrix.png)

---

## Limitations & Practical Payoff

- **Memory footprint, not batch-1 latency:** Controlled same-GPU vLLM benchmarks (`runs/speed/`, H100 80GB HBM3, TP=1, fixed 256→256 tokens) show pruned Qwen3-30B runs at **`0.94×` at batch 1** (218.8 vs. 231.8 tok/s), because active experts per token remain top-8. Real throughput gains appear at **batch 8–64 (`1.03–1.43×`)**, alongside the practical **3–4× reduction in generated tokens** whenever router healing eliminates 32K-token repetition loops.
- **Single calibration draw:** Every compressed checkpoint is built once from a single 25-demo calibration split (20 train / 5 val). Variance across calibration draws and healing random seeds is not yet measured and is our highest-priority item for future work.
- **Evaluation depth across models:** Qwen3-30B has the deepest multi-sample (`n=4` / `n=8`), multi-domain, 2×2-controlled evidence. Moonlight, DeepSeek-V2-Lite, Mixtral, and OLMoE evaluations use `n=1` on GSM8K, MATH-500, HumanEval, and MBPP (paired bootstrap $p$-values are reported for key comparisons, though smaller benchmarks like HumanEval $N=164$ carry wider uncertainty).
- **Fake-quantization storage accounting & KV-cache budget ("Can I run it on a 12 GB GPU?"):** Reported GB figures in the headline tables are **weight-only** footprints (`quant.model_bytes`, asymmetric group-128 GPTQ layout with non-expert layers in bf16; weights are written back as bf16 for exact accuracy parity across all 6 architectures). At runtime, serving also requires **KV cache + CUDA/activation overhead (~1.0–1.5 GB)**, which depends strongly on context length and attention design:

| Model & Headline Config | Weight Size | KV Cache / Token (bf16) | +1 Seq KV @ Typical Context | +1 Seq KV @ Max Context | Practical Single-GPU Tier (Weights + 1 Seq KV + ~1.5 GB overhead) |
|---|---:|---:|---:|---:|---|
| **OLMoE-1B-7B** `k48_g3+heal` | 2.85 GB | 128 KiB (16L × 16 KVh) | 0.50 GB (4K) | 0.50 GB (4K max) | **~5 GB total → fits easily on 8 GB GPU** |
| **DeepSeek-V2-Lite** `k48_g3+heal` | 6.58 GB | 30.4 KiB (27L MLA, rank 576) | 0.12 GB (4K) | 0.97 GB (32K) | **~8.5–9 GB total → fits comfortably on 12 GB GPU** |
| **Moonlight-16B** `k32_g3+heal` | 5.67 GB | 30.4 KiB (27L MLA, rank 576) | 0.12 GB (4K) | 0.97 GB (32K) | **~7.5–8 GB total → fits comfortably on 12 GB GPU** |
| **Qwen3-30B-A3B** `k64_g3+heal` | 8.80 GB | 96 KiB (48L × 4 KVh × 128) | 1.50 GB (16K AIME trace) | 3.00 GB (32K max) | **~11.8 GB @ 16K (tight on 12 GB; ~13.3 GB @ 32K → needs 16 GB GPU or FP8 KV / `k48_g3` 7.36 GB)** |
| **Mixtral-8x7B** `k6_g3+heal` | 16.52 GB | 128 KiB (32L × 8 KVh) | 0.50 GB (4K) | 2.00 GB (16K) | **~18.5–20 GB total → fits on 24 GB GPU** (not 12 GB) |
| **Qwen3-235B-A22B** `k48+heal` | ~185 GB | 188 KiB (94L × 4 KVh × 128) | 3.01 GB (16K) | 6.02 GB (32K) | **~190–195 GB → fits on 3–4× 80 GB GPUs** (vs. 8× for 470 GB full) |

  *Note on KV cache & packing:* Qwen3-30B's long AIME reasoning traces (13–18K tokens on average) add **1.5–3.0 GB per active sequence** in bf16 (halved to 0.75–1.5 GB with FP8 KV cache), so 8.80 GB weight-only is tight at batch 1 on a 12 GB GPU and comfortable on 16 GB (while MLA models like Moonlight-16B and DeepSeek-V2-Lite fit comfortably on 12 GB even at 32K context). Real packed GPTQ kernel verification is also underway (see below).

---

## Quickstart (Local Laptop, CPU Only)

No GPU is needed to run the unit test suite, rebuild figures, or inspect qualitative outputs:

```bash
uv sync                                                       # Python 3.11 env (transformers<5)
uv run pytest tests/                                          # CPU-only unit tests (~3s, 6 MoE archs + Scale-QAT + code grading)
uv run python -m easyep.viz results --runs runs/eval --out figs/
uv run python -m easyep.viz_cross --out figs/                 # rebuilds all 6 cross-architecture figures (PNG + PDF)
uv run python -m easyep.viz_slides --out figs/slides          # rebuilds presentation deck PDF + PNGs
```

## Running Experiments on Oscar (Brown HPC)

Scripts assume the repo is at `~/easyep` on Oscar and store heavy artifacts (`*.npz`, `*.jsonl`, checkpoints) in `/oscar/scratch/$USER/easyep*` (`slurm/common.sh`):

```bash
git clone https://github.com/kcho29/2470-final-project.git ~/easyep && cd ~/easyep
bash slurm/setup_env.sh                                       # builds .venv (HF) & .venv-vllm (vLLM 0.32)
sbatch slurm/download.sbatch                                  # downloads models + datasets
FORCE=condo slurm/submit.sh slurm/eval.sbatch math easyep 64 aime24 aime25 hmmt25
```

Multi-architecture Slurm suites are provided under [`slurm/`](slurm/):
`eval.sbatch` (Qwen3-30B), `code_eval_30b.sbatch`, `q30b_scaleqat.sbatch`, `olmoe_all.sbatch`, `olmoe_frontier_smash.sbatch`, `moonlight_all.sbatch`, `dsv2lite_all.sbatch`, `mixtral_all.sbatch`, and `q235_all.sbatch`. See [`docs/ARCHITECTURE_GUIDE.md`](docs/ARCHITECTURE_GUIDE.md) and [`AGENTS.md`](AGENTS.md) for all environment variables and cluster invariants.
