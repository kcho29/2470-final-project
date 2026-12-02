# Progress Update Deck Outline (6 Slides)

All figures live in `figs/slides/` as 300 DPI `.png` (for Google Slides / Keynote / PowerPoint) and vector `.pdf` (for LaTeX / Beamer). Regenerate anytime after new Oscar runs land via:

```bash
.venv/bin/python -m easyep.viz_slides --out figs/slides
```

---

## Slide 1 — Problem & 3-Stage Domain-Aware MoE Compression Pipeline
**Visual:** `slide1_pipeline.png`

- **Motivation:** 95% of `Qwen3-30B-A3B` weights (58.0 / 61.1 GB) reside in 48 × 128 routed experts (and 95%+ of `Qwen3-235B-A22B`'s 470 GB).
- **Pipeline (25 domain calibration demos, zero eval leakage):**
  1. **EASY-EP Pruning** ($g \cdot \|e\| \cdot (1 - \cos)$) → 50% experts kept (`32.1 GB`, 1.9×).
  2. **Domain-Calibrated 3-bit GPTQ** (routed Hessians $\sum g^2 x x^\top$) → `8.8 GB` (7.0× smaller).
  3. **Router Healing** (200 steps on 20 demos, 4.7M router params) → eliminates routing collapse & looping.
- **Headline result:** **7× memory reduction (61.1 → 8.8 GB)** retaining **64.6%** vs 67.6% on Math (AIME24/25+HMMT25) and **63.4%** vs 63.3% on Science (GPQA-D).

---

## Slide 2 — Phase 1 Reproduction: EASY-EP vs. Simple Pruning Baselines
**Visual:** `slide2_phase1_repro.png`

- **Clean from-scratch reproduction** of EASY-EP (arXiv 2504.06792, no public code) on `Qwen3-30B-A3B` across Math, Science, and Medical.
- **At 50% pruning (`k=64`, 32.1 GB):** EASY-EP preserves domain quality (Math **62.2%** vs 67.6% full; Science **63.0%** vs 63.3%; Medical **84.7%** vs 86.6%), while Gating and Frequency collapse on Math (**3.5%**, 100% truncated at 32K).
- **Sharp pruning cliffs:** Gating fails already at `k=80` (7.5%); EASY-EP holds through `k=64` before degrading at `k=48` (35.7%, 87% truncated) and collapsing at `k=32` (1.5%).

---

## Slide 3 — Key Discovery: Pruning Collapse Is Primarily a Routing Failure
**Visual:** `slide3_routing_collapse.png`

- **Selection vs. Routing confound (H-sel):** Retraining **only the router** (4.7M params, 20 demos, ~20 min) closes ~95% of EASY-EP's headline gap over Gating (**3.5% → 61.4%**, +57.9) and Frequency (**3.5% → 62.5%**, +59.0), and rescues `EASY-EP k=48` (**35.7% → 63.3%**, +27.6).
- **Controls separate routing from capacity:** `Random k=64` stays at **0.0%** (selection still beats random); `EASY-EP k=32` reaches only **27.2%** (true capacity cliff).
- **Cross-domain replication & mechanism:** On Science (`GPQA-D`), router healing eliminates 93–97% looping (**3.6–3.9× shorter outputs**). Mechanistically, it is a surgical **~3% router weight change** flipping 5–15% of top-8 routes — and **teacher-free CE** (`--loss ce`) already recovers 92–97% of the gain without loading a teacher model.

---

## Slide 4 — Domain-Calibrated GPTQ & 2×2 Synergy with Router Healing
**Visual:** `slide4_gptq_synergy.png`

- **Calibration domain matters (full 3-bit, 14.5 GB):** Generic WikiText GPTQ *underperforms* RTN (−0.65 pooled), whereas target-domain GPTQ beats WikiText by **+2.4 pts (`z=3.69`)** and RTN by **+1.3 pts**, with zero off-domain penalty.
- **Synergy at 8.8 GB (`k=64`, 3-bit, 7× smaller):** Replicated 2×2 interaction across both Math and Science:
  - GPTQ alone adds ~0 pts (+0.6 Math, −0.1 Science); Router healing alone adds ~+2 pts (+2.1 Math, +2.0 Science).
  - **Combined:** **+4.9 pts on Math** (`59.7 → 64.6%`, `p=0.003`) and **+3.8 pts on Science** (`59.6 → 63.4%`, `p=0.010`), matching/beating even 32 GB bf16 `k=64`.
- **Shifted & off-domain transfer:** On MATH-500, the 8.8 GB math pipeline boosts accuracy **89.6% → 95.6%** (15.4% → 1.0% truncation) while slightly *improving* off-domain GPQA (46.3% → 48.5%).

---

## Slide 5 — Accuracy-vs-Memory Pareto Frontier (61.1 GB → 7.4 GB)
**Visual:** `slide5_frontier.png`

- **Below ~15 GB, joint pruning + quantization dominates either axis alone** across all three domains (6–8× compression regime).
- **Domain nuance:** Our 3-stage pipeline sets the frontier on **Math** (8.8 GB `64.6%`, 7.4 GB `61.4%`) and **Science** (8.8 GB `63.4%`). On **Medical**, where 3-bit RTN doesn't loop, error-guided mixed precision (`k64·errn`, 8.8 GB `84.6%`) remains best.
- **Ruled-out axes (rigorous negative results):**
  - *Expert Merging:* **−28 pts** vs dropping (Qwen3's 128 experts are near-orthogonal, post-alignment cos ≈ 0.15–0.27).
  - *Depth / Layer Looping:* **~30× worse divergence per byte** than expert pruning without uptraining.
- **Serving speed (H100, TP=1):** Pruned checkpoints yield up to **1.26–1.43×** higher throughput at batch 8–64 (plus 3–4× fewer generated tokens when de-looped).

---

## Slide 6 — Scaling 8× to Qwen3-235B-A22B (470 GB) & Next Steps
**Visual:** `slide6_scaling_235b.png`

- **Scale shifts the pruning cliff:** Unlike 30B (where Gating collapses by `k=80`), 235B's redundancy absorbs 50% pruning across methods and hits a sharp **6.3× divergence cliff at `k=48`** (62.5% pruned: EASY-EP `0.079` vs Gating `0.496` / Frequency `0.513`).
- **First 235B eval landed (`EASY-EP k=48`, ~185 GB, 1.5× faster at 1,120 tok/s):** Ties full 470 GB model on AIME24 (**82.5% vs 82.5%**), with 3-bench mean **69.4% vs 73.3%**.
- **In flight right now (Oscar 8× GPU, job `9853786`):** `235B Gating k=48 + Router Heal` (18.5M router params) — val KL already dropped **2.00 → 0.72** in the first 50/200 steps.
- **Immediate next steps:** Finish 235B H-sel (`gating` ± heal, `easyep` + heal) on Math & MedQA, then finalize paper/final presentation figures.
