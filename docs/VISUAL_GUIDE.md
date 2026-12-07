# Visual Project Guide for Groupmates

*Last updated: 2026-12-03*

This is the detailed companion to the [`README.md`](../README.md). It has the same story with exact config tags and numbers, so you can write the paper or build slides without overclaiming. Every number here comes from `runs/**/*.summary.json`, `easyep_heal.json`, or [`runs/FINDINGS.md`](../runs/FINDINGS.md), which also has the paired bootstrap p-values.

> Also see [`docs/SAMPLE_OUTPUTS.md`](SAMPLE_OUTPUTS.md) for example outputs and [`docs/ARCHITECTURE_GUIDE.md`](ARCHITECTURE_GUIDE.md) for the code and math.

---

## How to present this work

- **Headline comparison: full model vs. EASY-EP vs. our method.** EASY-EP is the published domain-pruning baseline. "Our method" keeps the **same experts** as EASY-EP, then applies domain-calibrated 3-bit GPTQ and router-only healing. Keep the main story to these three.
- **Gating / Frequency / Random are appendix material.** They are the evidence for *why* the router fix is needed (routing collapse vs. capacity loss), not a headline comparison.
- **Same data for every step.** Choosing experts, GPTQ and router healing all use the same calibration set: the full model's own worked solutions to domain problems. There is no extra training data.

  | Models | Calibration set (shared by all steps) | Heal split |
  |---|---|---|
  | Qwen3-30B, Qwen3-235B | 25 problems (AIME 2023 / GPQA-Main minus Diamond / MedQA train / LiveCodeBench v3) | 20 train / 5 val |
  | OLMoE-1B-7B | GSM8K train (math); MedQA train (medical) | e.g. 240 / 60 |
  | Moonlight-16B, DeepSeek-V2-Lite | GSM8K train (math); MBPP train, 120 (code) | e.g. 96 / 24 |
  | Mixtral-8x7B | GSM8K train (math) | 160 / 40 |

  **One exception:** `medical_easyep_k64_g3-medical-160k` used 100 MedQA demos for GPTQ, because 25 short medical answers give only 57k tokens. The 25-demo version (`…-medical-57k`) scores 83.0%.
- **Not yet compared:** official quantized releases (e.g. the developers' own 4-bit/8-bit checkpoints). Our quantize-only baselines are our own RTN/GPTQ of the full model. Present this as future work.

```mermaid
flowchart TD
    A["Act 1: Headline<br/>Full vs. EASY-EP vs. our method, same experts<br/>5 models: our method is 3.5–4.3× smaller than EASY-EP"] --> B["Act 2: Why each step matters<br/>2×2 GPTQ × heal synergy (+4.9 math, +3.8 science)<br/>domain calibration; errn mixed precision"]
    A --> C["Act 3: Cross-architecture<br/>prune-vs-quantize depends on expert count"]
    A --> D["Act 4: Qwen3-235B<br/>470 → 185 GB, router fix within 2.2 pts"]
    A --> E["Act 5: Specialization cost<br/>OOD coding drop"]
    A -.-> F["Appendix A: Why pruned models break<br/>Gating / Frequency / Random + router healing"]
    A -.-> G["Appendix B: Scale-QAT, KL diagnostic,<br/>TV screen, negative results"]
```

---

## Act 1: Full vs. EASY-EP vs. our method

![Full model vs. EASY-EP vs. our method across five MoE models](../figs/main_comparison.png)

`viz_cross.plot_main_comparison`. Math, same experts kept by EASY-EP and our method:

| Model | Full | EASY-EP | Our method |
|---|---|---|---|
| Qwen3-30B, AIME24/25+HMMT25 mean | 67.6% · 61.1 GB | `math_easyep_k64` 62.2% · 32.1 GB | **64.6% · 8.8 GB** |
| OLMoE-1B-7B, GSM8K | 66.2% · 13.8 GB | `math_easyep_k48` 61.6% · 10.6 GB | **61.4% · 2.9 GB** |
| Moonlight-16B, GSM8K | 83.8% · 31.8 GB | `math_easyep_k48` 83.5% · 24.6 GB | **81.5% · 7.1 GB** |
| DeepSeek-V2-Lite, GSM8K | 69.6% · 31.3 GB | `math_easyep_k48` 62.1% · 24.1 GB | **61.5% · 6.6 GB** |
| Mixtral-8x7B, GSM8K | 78.1% · 94.1 GB | `math_easyep_k6` 76.2% · 71.4 GB | **74.1% · 16.5 GB** |

**How to say it:** our method is 3.5–4.3× smaller than EASY-EP and within 0.2–2.1 points of its accuracy. On Qwen3-30B it is also 2.4 points more accurate. Don't claim our method beats EASY-EP on accuracy in general: it is slightly lower on 4 of 5 models.

**Qwen3-30B in all four domains** (8.8 GB vs. EASY-EP 32.1 GB):

| Domain | Full | EASY-EP `k64` | Our method |
|---|---:|---:|---:|
| Math (AIME/HMMT mean) | 67.6 | 62.2 | **64.6** |
| Science (GPQA-D) | 63.3 | 63.0 | **63.4** |
| Medical (MedQA) | 86.6 | 84.7 | 83.7 (100-demo GPTQ) / 84.6 (`k64·errn`) |
| Code (HumanEval / MBPP) | 92.1 / 82.9 | 88.4 / 83.3 | 87.8 / 76.7 (router heal); 92.1 / 78.2 (Scale-QAT) |

At 48 experts, EASY-EP alone collapses (`math_easyep_k48`, 35.7%, 24.8 GB), while our method with the same experts scores 61.4% at 7.4 GB.

![Our method vs. EASY-EP on Qwen3-30B](../figs/slides/slide3_ours_vs_easyep.png)
![Smallest model that keeps ≥95% of full math accuracy](../figs/slides/slide8_min_memory_95pct.png)
![Accuracy vs. size on AIME 2024](../figs/slides/slide7_accuracy_vs_size.png)

---

## Act 2: Why each step matters

**2×2 at 8.8 GB (Qwen3-30B `k64`, 3-bit)**, replicated in two domains:

| | RTN | Domain GPTQ | RTN + heal | **GPTQ + heal** | GPTQ + heal vs. RTN |
|---|---:|---:|---:|---:|---|
| Math (AIME/HMMT) | 59.7 | 60.3 | 61.8 | **64.6** | +4.9 (p=0.003) |
| Science (GPQA-D) | 59.6 | 59.5 | 61.6 | **63.4** | +3.8 (p=0.010) |
| Medical (MedQA) | 83.1 | — | — | 83.0 (57k) / 83.7 (160k) | n.s.; `errn` 84.6 is best |

Medical didn't replicate because RTN only lost 1.6 points there and wasn't looping.

**Domain calibration matters.** On the full 3-bit model (14.5 GB), WikiText-2 GPTQ is worse than RTN (−0.65 pooled), while domain GPTQ beats WikiText-2 by +2.4 (z=3.69).

**Mixed precision (`errn`, goal B).** At matched memory, `errn` beats uniform 3-bit RTN by +1.07 ± 0.62 pooled over 12 pairs (z=3.37, 10/12 positive). At ~3.5 bits it matches uniform 4-bit while saving 0.9–1.9 GB (+0.56 ± 0.58, z=1.9). Medical `k64·errn` at 8.8 GB (84.6%) equals bf16 `k64` (84.7%, p=1.0) and beats wrong-domain math stats by +11.4 (p=3e-23). Caveats: it doesn't help near 2 bits, and it loops on math `k64` at 8.8 GB (56.8 vs. 59.7 RTN).

**No overfitting to 20 AIME 2023 demos.** The math pipeline at 8.8 GB, vs. `k64_q3`: MATH-500 89.6 → 95.6, GSM8K 92.5 → 93.6, off-domain GPQA-D 46.3 → 48.5.

![2×2 ablation](../figs/slides/slide5_ablation_8gb.png)
![Domain vs. generic GPTQ](../figs/gptq_domains.png)
![Matched 8.8 GB on five benchmarks](../figs/slides/slide4_matched_8gb_vs_easyep.png)

---

## Act 3: Cross-architecture trade-offs

The pattern generalizes, but the best prune-vs-quantize point depends on how many experts a model has. Don't claim a uniform "5–8×".

- **Qwen3-30B (128 experts):** pruning half + 3-bit (8.8 GB, 64.6) beats quantizing the full model to 3 bits (14.5 GB, 64.0 RTN / 65.1 GPTQ).
- **OLMoE (64 experts):** `k48_g3+heal` (2.85 GB, 61.4) vs. `full_g3+heal` (3.49 GB, 63.3): pruning buys a modest extra step. `k32` hits capacity loss (35.0 → 45.9 healed).
- **Moonlight vs. DeepSeek-V2-Lite (both 64 + 2 shared):** Moonlight absorbs `k32` (80.1 → 84.0 healed); DSV2-Lite doesn't (19.9 → 43.1). Pretraining also differs, so present this as a contrast, not a causal ablation.
- **Mixtral (8 experts):** quantize-only `full_g3+heal` (20.96 GB, 78.4) equals the full model (78.1, p=0.84) and is the best point. `k6_g3+heal` (16.52 GB, 74.1) saves 4.4 GB for about 4 points.

![Small MoE compression and GPU fit](../figs/small_models_compression.png)
![Accuracy vs. size across 6 models](../figs/frontier_6models_grid.png)
![OLMoE 2D sweep](../figs/olmoe_2d_frontier.png)

---

## Act 4: Qwen3-235B-A22B

- **Math, `K*=48` (62.5% pruned, ~185 GB):** EASY-EP `k48` 69.4 → **71.1** with router heal (full 73.3; AIME24 81.7, AIME25 78.3, HMMT25 53.3).
- **Medical:** `medical_easyep_k48` scores 59.0% strict but **87.5% lenient**: 401/1,273 answers wrote `boxed{X}` without the backslash. Router heal gives 90.4% strict and lenient, with 0 formatting errors, for a real gain of +2.9 points (full 91.2). **Do not cite a "+31 point" jump.**
- **Stage 3C** (`math_easyep_k48_g3-math-160k_heal-router-200`, 3-bit on 235B) has no results yet.

![Qwen3-235B](../figs/slides/slide9_scaling_235b.png)

---

## Act 5: The cost of specialization

- **Qwen3-30B:** full 92.1 HE / 82.9 MBPP. Math- or mix-compressed models drop to 0.6–1.8 / 0.0, writing math prose instead of Python. Code calibration (`lcb_v3`) restores 87.8–92.1 / 76.7–83.3 at 8.8–32.1 GB.
- **Moonlight (7.09 GB):** math-compressed `k48_g3+heal` keeps 55.5 / 47.1; code-compressed `code_easyep_k48_g3 + Scale-QAT` gets 65.9 / 61.5 (full 74.4 / 65.4).
- **DeepSeek-V2-Lite (6.58 GB):** math-compressed drops to 18.9 / 14.4. Code-compressed: `+ heal` 42.1 / 33.1, `+ Scale-QAT` 39.6 / 37.0. **Never mix numbers from the two configs.**
- **Confounds:** Qwen3 writes long reasoning chains (44–46% truncation out of domain) while Moonlight and DSV2-Lite write short answers, and the pruning fractions differ. Treat "shared experts protect against forgetting" as an observation, not a principle.

![OOD coding](../figs/ood_coding_cliff.png)
![Domain expert overlap](../figs/overlap_easyep_top64.png)

---

## Appendix A: Why pruned models break (Gating / Frequency / Random)

- **Qwen3-30B math `k64`:** unhealed, `gating` and `frequency` reach 3.5% (100% looping). Router-only heal (4.7M params, 20 demos, ~20 min) brings them to 61.4% / 62.5%, close to healed EASY-EP at 63.6%. `random k64 + heal` stays at 0.0%. `easyep k32 + heal` reaches 27.2% (true capacity loss). `easyep k48`: 35.7 → 63.3.
- **Science (GPQA-D):** gating 58.0 → 60.1, frequency 55.9 → 60.6; looping drops from 93–97% to near 0.
- **Code (new, `code_gating_k64_heal-router-200`):** HumanEval 68.9 → 81.7, MBPP 20.2 → 65.8 (MBPP truncation 83% → 8%; val KL 0.239 → 0.068). A gap to EASY-EP `k64` remains (88.4 / 83.3), larger than on math. No paired test yet.
- **Overlap:** gating and EASY-EP share 92% of their top-64 math experts, yet score 3.5% vs. 62% before healing.
- **Mechanism:** healing changes router weights by ~3.0–3.8% and flips 5–15% of top-8 assignments. Teacher-free CE recovers 92–97% of the KL gain.
- **Where selection matters again:** Qwen3-235B `k48` and Mixtral `k6/k4`. Every gating/frequency variant (± KL/CE heal) stays at 0.0–0.2%.

![Router healing](../figs/healsel_math.png)
![Scoring-rule overlap](../figs/method_overlap_math_top64.png)
![Across 6 models](../figs/router_arch_ab.png)
![Methods at k64](../figs/methods_at_k64.png)
![Experts kept](../figs/acc_vs_experts.png)

---

## Appendix B: Extra tools, diagnostics and negative results

- **Scale-QAT** (frozen integer codes, trainable fp16 scales + router + attention LoRA + norms, 0 extra bytes) is a targeted rescue. It helps degraded configs: OLMoE `k32_g3` 34.6 → 49.3, OLMoE `k40_2stage` 52.2 → 58.3, DSV2-Lite `k32_g3` 37.9 → 53.5. It slightly hurts healthy ones: Qwen3-30B `k48_g3` 61.4 → 57.8, OLMoE `k48_g3` 61.4 → 60.0, Mixtral `k6_g3` 74.1 → 72.9, Moonlight `k32_g3` 79.2 → 77.8. The 2-bit Qwen3-30B point (6.96 GB, 40.0) is dominated by 3-bit `k48` (7.36 GB, 61.4).
- **Post-heal validation KL** is a within-model rank signal for router-only KL healing (pooled ρ = −0.88), not a universal cutoff. Counterexamples: Moonlight `k48_g2` (20% retention at KL 0.056), Mixtral `k6_g2` (17% at 0.061), OLMoE medical (82% at 0.541). It is measured on the same 5 sequences used to pick the checkpoint.
- **Teacher-forced TV screen** flags collapses but misses fine rankings (<0.01 TV) and long-horizon looping. **Self-speculative acceptance:** 0.95 in-domain for math-pruned `k64`.
- **Negative results:** expert merging scores 7.6 vs. 35.7 for dropping (`math k48`, p<0.001). Layer dropping or tying costs ~30× more divergence per byte than expert pruning.

![Scale-QAT](../figs/scale_qat_breakthrough.png)
![235B + KL diagnostic](../figs/scaling_q235_and_law.png)
![TV vs. accuracy](../figs/tv_vs_accuracy_math.png)
![Acceptance matrix](../figs/acceptance_matrix.png)

---

## Limitations

- Sizes are weight-only and analytic. Quantization is simulated in the GPTQ g128 layout; KV cache is extra (see `small_models_compression.png`).
- Batch-1 speed is unchanged (0.94×). Throughput is 1.03–1.43× at batch 8–64.
- One calibration draw per checkpoint; variance across calibration sets and seeds is not measured.
- Qwen3-30B has the deepest evaluation (n=4/8). The other models use n=1 on GSM8K, MATH-500, HumanEval and MBPP.
- No comparison with official quantized releases yet.

---

## Figure catalog

| File | What it shows | Where it belongs |
|---|---|---|
| `figs/main_comparison.png` | Full vs. EASY-EP vs. our method, accuracy and size, 5 models | Headline |
| `figs/slides/slide3_ours_vs_easyep.png` | Full vs. EASY-EP vs. our method on Qwen3-30B (math k64/k48, science, medical) | Headline |
| `figs/slides/slide8_min_memory_95pct.png` | Smallest Qwen3-30B keeping ≥95% of full math accuracy | Headline |
| `figs/slides/slide7_accuracy_vs_size.png` | AIME 2024 accuracy vs. size, all approaches | Headline |
| `figs/slides/slide5_ablation_8gb.png` | 2×2 GPTQ × heal at 8.8 GB | Why each step matters |
| `figs/gptq_domains.png` | Domain vs. WikiText GPTQ vs. RTN (14.5 GB) | Why each step matters |
| `figs/slides/slide4_matched_8gb_vs_easyep.png` | 8.8 GB: EASY-EP + 3-bit vs. our method on 5 benchmarks | Generalization |
| `figs/small_models_compression.png` | Small MoEs + runtime VRAM fit | Cross-architecture |
| `figs/frontier_6models_grid.png` | Accuracy vs. size, 6 models | Cross-architecture |
| `figs/olmoe_2d_frontier.png` | OLMoE experts × bits grid | Cross-architecture |
| `figs/slides/slide9_scaling_235b.png` | Qwen3-235B at k48 | Scale |
| `figs/ood_coding_cliff.png` | OOD math vs. in-domain code compression | Specialization cost |
| `figs/overlap_easyep_top64.png` | Cross-domain expert overlap | Specialization cost |
| `figs/healsel_math.png`, `figs/slides/slide2_router_healing.png` | Router healing on gating/frequency/random | Appendix A |
| `figs/method_overlap_math_top64.png` | Overlap between scoring rules | Appendix A |
| `figs/router_arch_ab.png` | Pruning tolerance + healing, 6 models | Appendix A |
| `figs/slides/slide1_pruning_50pct.png`, `figs/methods_at_k64.png`, `figs/acc_vs_experts.png` | EASY-EP vs. gating/frequency/random | Appendix A |
| `figs/mixed_vs_specific_k64.png` | Mixed-domain vs. per-domain pruning | Appendix A |
| `figs/scale_qat_breakthrough.png` | Scale-QAT rescue vs. regression | Appendix B |
| `figs/scaling_q235_and_law.png` | 235B + within-model KL diagnostic | Appendix B |
| `figs/tv_vs_accuracy_math.png`, `figs/acceptance_matrix.png` | TV screen, speculative acceptance | Appendix B |
| `figs/overlap_vs_demos_*`, `figs/ablation_math_k64.png`, `figs/gate_vs_gnorm_*`, `figs/per_layer_overlap_*`, `figs/token_sim_*`, `figs/importance_*` | Selection stability, score ablation, layer analyses | Appendix C (README) |
| `figs/frontier.png`, `figs/slides/slide6_low_memory_comparison.png` | Full Qwen3-30B frontier; 2-bit comparison | Extra |
