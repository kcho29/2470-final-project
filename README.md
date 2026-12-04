# Domain-Aware MoE Compression

**Big language models are expensive to run, yet many deployments only need one skill, like solving math problems or answering medical questions. Can we shrink a big model into a small specialist for that one domain, using nothing more than a handful of example problems?**

For Mixture-of-Experts (MoE) models, mostly yes. Our method makes models **3.5–4.3× smaller than EASY-EP**, the published domain-pruning method we started from, while usually staying within about 2 points of its accuracy. On Qwen3-30B math it is both smaller and more accurate.

![Full model vs. EASY-EP vs. our method across six MoE models](figs/main_comparison.png)

*Six MoE models compressed with our full pipeline. Blue: the original model. Orange: EASY-EP, which deletes experts. Green: our method, which keeps the same experts as EASY-EP, then stores them in 3 bits and retrains the router. Left: blended accuracy relative to the full model (labels show raw accuracy). Right: size relative to the full model (labels show GB).*

---

## The idea in one minute

A **Mixture-of-Experts** model is built from many small sub-networks called **experts**. In Qwen3-30B, each layer has 128 experts, but each word (token) only passes through 8 of them, chosen by a small **router**. The experts hold about 95% of the model's weights.

That suggests two ways to shrink a model meant for a single domain:

1. **Delete the experts the domain rarely uses** ("pruning"). A math model probably doesn't need the experts that specialize in medical vocabulary.
2. **Store the remaining weights with fewer bits** ("quantization"): 3 bits per weight instead of 16.

[EASY-EP](https://arxiv.org/abs/2504.06792) does step 1. It roughly halves the model, but pruning harder makes it collapse. Our question was how much further you can go, and what you need to fix along the way.

---

## How we went about it

### Setup

**Models.** One main test model, plus five others to check that the results generalize:

| Model | Made by | Full size | Experts per layer | Role in this project |
|---|---|---:|---|---|
| Qwen3-30B-A3B | Alibaba | 61 GB | 128 (8 used per token) | Main test model, most thorough experiments |
| Qwen3-235B-A22B | Alibaba | 470 GB | 128 (8 used) | Does it hold at much larger scale? |
| OLMoE-1B-7B | AllenAI | 14 GB | 64 (8 used) | Small model |
| Moonlight-16B-A3B | Moonshot AI | 32 GB | 64 (6 used) + 2 always on | Different router design |
| DeepSeek-V2-Lite | DeepSeek | 31 GB | 64 (6 used) + 2 always on | Different router design |
| Mixtral-8x7B (Nous-Hermes-2 DPO) | Mistral / Nous | 94 GB | 8 (2 used) | Very few, large experts |

**Domains and tests.** For each domain, a few example problems are used to build the compressed model. A separate test set, never seen during compression, measures accuracy:

| Domain | Example problems drawn from | Tested on |
|---|---|---|
| Math (Qwen models) | AIME 2023 | AIME 2024, AIME 2025, HMMT Feb 2025, plus MATH-500 and GSM8K |
| Math (smaller models) | GSM8K training set | GSM8K test set, MATH-500 |
| Science | GPQA-Main minus GPQA-Diamond | GPQA-Diamond |
| Medicine | MedQA training set | MedQA test set |
| Code | LiveCodeBench (Qwen) / MBPP training set (others) | HumanEval, MBPP |

**The example data.** We let the full model solve the example problems and keep its worked solutions. Every step of our method uses this same set: choosing which experts to keep, quantizing, and retraining the router. No extra data is involved. For the Qwen models that set is 25 problems, since their solutions are long reasoning chains. The smaller models write short answers, so they get a few hundred.

**Measuring.** Accuracy is the percentage of test problems solved, checked automatically (code is run against unit tests). The small competition sets (30 problems each) are run 4–8 times and averaged. Sampling settings follow the EASY-EP paper. Size is the GB needed to store the weights. Where we say a difference is significant, we used a paired bootstrap test over individual problems.

### Our method

```mermaid
flowchart LR
    A["Worked solutions to<br/>a few domain problems"] --> B["1. Choose experts<br/>(EASY-EP scoring)<br/>delete the rest"]
    A --> C
    A --> D
    B --> C["2. Store in 3 bits<br/>(GPTQ, tuned on<br/>the same solutions)"]
    C --> D["3. Retrain the router<br/>(0.03% of weights,<br/>~20 minutes)"]
    D --> E["Small domain<br/>specialist"]
```

1. **Choose experts (EASY-EP).** Run the worked solutions through the model. For every expert, add up how strongly the router picks it, how large its output is, and how much it changes each token. Keep the top-scoring experts in each layer and delete the rest.
2. **Store the survivors in 3 bits (GPTQ).** Plain rounding to 3 bits adds noise everywhere. GPTQ rounds more carefully: it adjusts each weight to keep the expert's outputs on the example solutions as close to the original as possible.
3. **Retrain the router.** After experts are deleted, the router is miscalibrated. Pushed far enough, models start repeating themselves until they hit the length limit. We retrain only the router layers (0.03% of the weights) so the compressed model's next-word predictions match the full model's on the same example solutions. It takes about 20 minutes on one GPU.

### How the project unfolded

1. **Reproduce EASY-EP** on Qwen3-30B. The paper released no code, so we wrote it from scratch. It works at 50% pruning, but that's only about 2× smaller, and it collapses when pushed further.
2. **Find out why it collapses.** The collapsed models loop endlessly. Retraining just the router fixed most of it, which became step 3 of our method. ([Appendix A](#appendix-a-why-pruned-models-break) compares this with simpler pruning rules.)
3. **Go smaller with quantization.** Plain 3-bit rounding lost accuracy. GPTQ tuned on the domain, together with the router fix, recovered it, bringing Qwen3-30B to 8.8 GB.
4. **Check that it generalizes:** five more models, a fourth domain (code), and what the specialist loses outside its domain.

---

## Results

### Qwen3-30B: 7× smaller than the full model, as accurate as EASY-EP

![Full model vs. EASY-EP vs. our method on Qwen3-30B](figs/slides/slide3_ours_vs_easyep.png)

*Our method (green) is 3.5× smaller than EASY-EP (orange) and matches or beats it in math and science. It is 1 point lower in medicine. In the second group, both keep only 48 experts: EASY-EP alone collapses to 35.7% (24.8 GB), while our method scores 61.4% at 7.4 GB.*

![Smallest Qwen3-30B model that keeps at least 95% of full math accuracy](figs/slides/slide8_min_memory_95pct.png)

*The smallest model of each kind that still scores at least 95% of the full model on competition math. EASY-EP alone reaches 39 GB. Our method reaches 8.8 GB. The middle bars show quantizing alone and EASY-EP with plain 3-bit rounding.*

![Accuracy vs. model size on AIME 2024](figs/slides/slide7_accuracy_vs_size.png)

*The whole trade-off on one chart. EASY-EP (blue) falls off a cliff below about 30 GB. Only by combining expert removal with quantization (green, red) do you get below 10 GB, and our full method (red) is the best of those.*

### Why each step matters

![Ablation at 8.8 GB](figs/slides/slide5_ablation_8gb.png)

*All four bars are the same size (8.8 GB) with the same experts kept. Better quantization alone (orange) or the router fix alone (green) adds 0–2 points. Together (red) they add about 4–5. The effect appears in both math and science and is statistically significant (math p=0.003, science p=0.010).*

![Domain-tuned GPTQ vs. generic tuning](figs/gptq_domains.png)

*GPTQ only helps when it's tuned on your domain. Tuned on the domain's example solutions (blue), it beats GPTQ tuned on generic Wikipedia text (orange), which is often no better than plain rounding (green). Shown on the full, unpruned model at 3 bits.*

**Mixed precision.** A teammate's variant gives more bits to the experts whose rounding error hurts the domain most, instead of a flat 3 bits for all. At equal size this beat uniform 3-bit in 10 of 12 comparisons (average +1.1 points, z = 3.4). It was the best 8.8 GB medical model: 84.6% on MedQA, the same as EASY-EP's 32 GB model (84.7%).

### It doesn't overfit to the example problems

![Matched 8.8 GB comparison on five benchmarks](figs/slides/slide4_matched_8gb_vs_easyep.png)

*The math model was built from only 25 AIME 2023 problems. Compared with EASY-EP plus plain 3-bit rounding at the same 8.8 GB (orange), our method (green) is also better on easier math benchmarks it never saw (MATH-500: 89.6% → 95.6%).*

### Other models: small specialists that fit on consumer GPUs

![Small MoE compression and GPU memory fit](figs/small_models_compression.png)

*Left: three smaller MoEs. Our method (green) brings each to 3–7 GB. Light blue bars quantize the full model without deleting experts. Right: estimated total GPU memory once you add the attention cache and runtime overhead. A compressed OLMoE fits on an 8 GB GPU. Moonlight and DeepSeek-V2-Lite fit on 12 GB. Qwen3-30B just fits on 12 GB at 16K-token context (11.8 GB estimated).*

![Accuracy vs. size across 6 MoE models](figs/frontier_6models_grid.png)

*Each panel shows one model's accuracy against size (log scale). Grey: deleting experts only (EASY-EP). Green: our method. Orange: EASY-EP plus plain 3-bit rounding. How much expert deletion helps depends on the model:*
- *Qwen3-30B (128 experts): deleting half and quantizing is the best trade-off.*
- *Models with 64 experts: deleting a quarter is safe. Deleting half hurts OLMoE and DeepSeek-V2-Lite, but not Moonlight.*
- *Mixtral (8 experts): it's better to quantize without deleting any experts (21 GB, 78.4%, the same as the full 94 GB model).*

![OLMoE: accuracy vs. memory and a grid of experts × bits](figs/olmoe_2d_frontier.png)

*A complete sweep on the smallest model. Right: each cell combines a number of experts kept (rows) with bits per weight (columns). Deleting experts (moving down) hurts faster than using fewer bits (moving right), until 2 bits.*

### Qwen3-235B: 470 GB down to 49.5 GB (9.5× smaller)

![Qwen3-235B after removing 62.5% of experts and 3-bit GPTQ](figs/scaling_q235_and_law.png)

*Deleting 62.5% of the experts with EASY-EP takes the model from 470 GB to ~189 GB (69.4% math). Adding 3-bit Domain GPTQ and the 200-step router fix shrinks weights **9.5× to 49.5 GB** while **improving** accuracy to **71.1%** (AIME 2024: 81.7%, AIME 2025: 75.0%, HMMT 2025: 56.7%) — matching the 189 GB bf16 healed model (71.1%), staying within 2.2 points of the 470 GB full model (73.3%), and **beating full bf16 Qwen3-30B-A3B (67.6% at 61.1 GB) by +3.5 points while being 11.6 GB smaller**. With 32K KV cache (~6 GB), weights + KV (~58 GB) fit on a single 80 GB GPU instead of eight. On MedQA, pruning + router fix reaches 90.4% vs. 91.2% for the full model. (The red "Gating/Freq" bars are simpler pruning rules, which score 0% here even after healing; see Appendix A.)*

### The cost: a specialist forgets other skills

![Coding after compressing for math vs. for code](figs/ood_coding_cliff.png)

*Compress Qwen3-30B for math and it can no longer code (92% → about 1% on HumanEval): it writes math prose instead of Python ([examples](docs/SAMPLE_OUTPUTS.md)). Compress it for code instead and it nearly matches the full model at 8.8 GB. (This bar uses the Scale-QAT variant from Appendix B. The standard method scores 87.8% / 76.7%.) Moonlight keeps more of its coding ability, but that comparison is confounded: it writes short answers while Qwen3 writes long reasoning chains.*

![How many experts different domains share](figs/overlap_easyep_top64.png)

*Domains share 64–82% of their most important experts. Math and medicine overlap least.*

---

## Headline numbers

| Model | Domain (test) | Full model | EASY-EP (pruning only) | Our method |
|---|---|---|---|---|
| Qwen3-30B | Math (AIME/HMMT) | 67.6% · 61.1 GB | 62.2% · 32.1 GB | **64.6% · 8.8 GB** |
| Qwen3-30B | Science (GPQA-Diamond) | 63.3% · 61.1 GB | 63.0% · 32.1 GB | **63.4% · 8.8 GB** |
| Qwen3-30B | Medicine (MedQA) | 86.6% · 61.1 GB | 84.7% · 32.1 GB | **83.7% · 8.8 GB**¹ |
| Qwen3-30B | Code (HumanEval / MBPP) | 92.1 / 82.9% · 61.1 GB | 88.4 / 83.3% · 32.1 GB | **87.8 / 76.7% · 8.8 GB** |
| Qwen3-235B | Math (AIME/HMMT) | 73.3% · 470 GB | 69.4% · 189 GB | **71.1% · 49.5 GB** (9.5×) |
| Qwen3-235B | Medicine (MedQA) | 91.2% · 470 GB | 87.5% · 189 GB³ | **90.4% · 189 GB**² |
| OLMoE-1B-7B | Math (GSM8K) | 66.2% · 13.8 GB | 61.6% · 10.6 GB | **61.4% · 2.9 GB** |
| Moonlight-16B | Math (GSM8K) | 83.8% · 31.8 GB | 83.5% · 24.6 GB | **81.5% · 7.1 GB** |
| DeepSeek-V2-Lite | Math (GSM8K) | 69.6% · 31.3 GB | 62.1% · 24.1 GB | **61.5% · 6.6 GB** |
| Mixtral-8x7B | Math (GSM8K) | 78.1% · 94.1 GB | 76.2% · 71.4 GB | **74.1% · 16.5 GB** |

EASY-EP and our method keep the same experts in each row.
¹ The medical GPTQ step used 100 MedQA training solutions instead of 25, because 25 short answers gave too few tokens. With mixed precision instead of GPTQ, this model scores 84.6%.
² Router fix only (bf16); 3-bit Domain GPTQ + heal was run on 235B math (49.5 GB, 71.1%).
³ Scored 59.0% under strict grading: 401 answers wrote `boxed{}` without the backslash. 87.5% counts those answers as correct. The router fix removed the formatting errors.

Exact configurations, p-values and every other run are in [`runs/FINDINGS.md`](runs/FINDINGS.md).

## Limitations and next steps

- **No comparison with official quantized releases yet.** We compare against EASY-EP and against quantizing the full model ourselves, but not against the compressed versions model developers publish (for example their own 4-bit or 8-bit releases). That's the next comparison to add.
- **Sizes count weights only (real packed INT4 sanity-checked).** Most quantized runs use fake-quantization in the standard group-128 GPTQ layout so vLLM measures exact accuracy across all 6 architectures, and sizes are computed analytically for that layout. To verify real packing and GPU memory, we exported a real 4-bit AWQ/`MoeWNA16` packed checkpoint of `Qwen3-30B math_easyep_k64_q4` ([`pack_gptq.py`](src/easyep/pack_gptq.py)): on-disk safetensors landed at **10.60 GB** (vs. **10.61 GB** analytic), real vLLM GPU consumption dropped to **11.79 GiB** (weights + CUDA context, vs. 31.76 GiB for bf16 `k64`), and AIME 2024 pass@1 matched simulated fake-quant (**77.9%** packed vs. **76.7%** fake-quant, $n=8$). Running any model also requires memory for the KV cache (~1.5–3.0 GB/seq at 16K–32K on Qwen3-30B, ~0.12–0.97 GB/seq on MLA models Moonlight/DeepSeek-V2-Lite, ~6.0 GB/seq at 32K on Qwen3-235B).
- **No speed-up for a single user.** Each token still uses the same number of experts, so batch-1 speed is unchanged (0.94×). Throughput improves 1.03–1.43× at batch sizes 8–64.
- **Specialists only.** Compressed models lose skills outside their domain.
- **One calibration draw.** Each model was built once from one set of example solutions. We haven't measured how much results vary with a different set.
- **Thinner testing on the smaller models.** Qwen3-30B has the most thorough evaluation. The other models use one sample per question on GSM8K, MATH-500, HumanEval and MBPP.

---

## Appendix A: Why pruned models break

This is the investigation that led to the router fix. It compares EASY-EP with two simpler rules for choosing experts: **Gating** keeps the experts the router picks most strongly, and **Frequency** keeps the ones it picks most often. **Random** is a control.

<details>
<summary>Simpler pruning rules collapse at 50% on math</summary>

![Accuracy after pruning 50% of experts](figs/slides/slide1_pruning_50pct.png)

*Qwen3-30B, 64 of 128 experts kept. EASY-EP stays close to the full model. Gating and Frequency collapse on math (3.5%) by looping until the 32K-token limit.*

![Accuracy as more experts are removed](figs/acc_vs_experts.png)

*Every rule has a cliff. EASY-EP's comes much later on math. Science and medicine are more forgiving.*

</details>

<details>
<summary>Retraining only the router rescues them, so the collapse is mostly a routing problem</summary>

![Router healing rescues collapsed models](figs/healsel_math.png)

*After retraining only the router, Gating and Frequency jump from 3.5% to 61–63%, close to EASY-EP. Random experts stay at 0%, so the choice of experts still matters. At 32 experts the model only recovers to 27%: real capacity is gone.*

The same holds for code: on Qwen3-30B with 64 experts, the router fix lifts Gating from 68.9% to 81.7% on HumanEval and from 20.2% to 65.8% on MBPP. Unlike math, a gap to EASY-EP remains (88.4% / 83.3%), so the choice of experts matters more for code.

![Overlap between the experts each rule keeps](figs/method_overlap_math_top64.png)

*Gating and EASY-EP keep 92% of the same experts, yet scored 3.5% vs. 62% before the router fix.*

![Pruning tolerance and router-healing recovery across 6 models](figs/router_arch_ab.png)

*The same pattern across six models, as % of full accuracy. The exceptions are Mixtral (8 experts) and Qwen3-235B at 62.5% pruning: there Gating scores 0% even after the router fix, while EASY-EP keeps 84–97%. With aggressive pruning, the choice of experts matters again.*

![One mixed-domain model vs. separate specialists](figs/mixed_vs_specific_k64.png)

*One model pruned for math, science and medicine together (light blue) loses a few points per domain compared with a dedicated specialist (dark blue).*

</details>

## Appendix B: Extra tools and negative results

<details>
<summary>Scale-QAT: a rescue for badly damaged models</summary>

![Scale-QAT rescues degraded models but slightly hurts healthy ones](figs/scale_qat_breakthrough.png)

*Scale-QAT goes one step beyond the router fix: it also fine-tunes the stored scale factors of the 3-bit weights, at no extra storage cost. It rescues badly damaged models (+6 to +16 points, left) but costs 1–4 points on models that were already fine (right).*

</details>

<details>
<summary>Cheap checks that predict accuracy before running benchmarks</summary>

![Qwen3-235B results and post-fix KL vs. accuracy](figs/scaling_q235_and_law.png)

*Right: after the router fix, how far the model's predictions are from the full model's (KL divergence on 5 held-out examples) predicts accuracy well within one model. No single cutoff works across models. Left: the 235B MedQA formatting issue described in the table footnote.*

![Cheap divergence check vs. real accuracy](figs/tv_vs_accuracy_math.png)

*Comparing next-word predictions with the full model on a few examples reliably flags collapsed models (bottom right), but can't rank close competitors.*

![Speculative-decoding acceptance](figs/acceptance_matrix.png)

*A pruned model could also act as a fast "draft" model for the full one. The math-pruned model's guesses match the full model 95% of the time on math, but only 74% on medicine.*

</details>

<details>
<summary>What didn't work</summary>

- **Merging experts** instead of deleting them scored 7.6% vs. 35.7% for simply deleting. Qwen3's experts are too different from one another to average.
- **Removing whole layers** costs about 30× more accuracy per GB saved than removing experts.

</details>

## Appendix C: Under the hood

<details>
<summary>How stable is the choice of experts?</summary>

![Overlap of selected experts vs. number of example problems](figs/overlap_vs_demos_math_top64.png)

*Choosing experts from only 5 example problems picks about 95% of the same experts as using all 25. Other domains: `figs/overlap_vs_demos_{science,medical,code}_top64.png`.*

</details>

<details>
<summary>Which parts of the EASY-EP score matter?</summary>

![Ablating EASY-EP's scoring terms](figs/ablation_math_k64.png)

*Dropping the expert-output-size term ("w/o norm") collapses the model. Dropping the per-token term ("w/o token") loses about 20 points.*

![Router weight vs. output-aware importance](figs/gate_vs_gnorm_math_top64.png)

*Each dot is one expert, scored by router weight alone (x-axis) and by router weight × expert output size (y-axis). The two rules agree on almost every expert: only 142 of the 3,072 kept experts differ.*

</details>

<details>
<summary>Where in the network do domains differ?</summary>

![Cross-domain expert overlap by layer](figs/per_layer_overlap_easyep_top64.png)

*Overlap between domains, layer by layer. Math and medicine (red) differ most throughout.*

![How much each MoE layer changes each token](figs/token_sim_math.png)

*Darker means the layer changes that token more. The first few layers and the last one do the most work.*

![Per-layer expert importance by domain](figs/importance_easyep.png)

*Importance of each expert (columns) in each layer (rows). Each layer has a handful of dominant experts (dark cells), and they differ by domain.*

</details>

<details>
<summary>More charts</summary>

![Full accuracy-vs-size picture for Qwen3-30B](figs/frontier.png)

*Every Qwen3-30B configuration we tried, by domain. Upper left is best. "k64" means 64 experts kept per layer, and "q3"/"g3" mean 3-bit with plain rounding or GPTQ.*

![Low-memory comparison](figs/slides/slide6_low_memory_comparison.png)

All figures are in [`figs/`](figs/) and [`figs/slides/`](figs/slides/), with PDF versions for papers and slides.

</details>

---

## Reproduce

No GPU needed to run the tests or rebuild the figures:

```bash
uv sync                                         # Python 3.11 environment
uv run pytest tests/                            # CPU-only unit tests
uv run python -m easyep.viz results --runs runs/eval --out figs/
uv run python -m easyep.viz_cross --out figs/   # cross-model figures, including main_comparison
uv run python -m easyep.viz_slides --out figs/slides
```

Experiments ran on Brown's Oscar cluster:

```bash
git clone https://github.com/kcho29/2470-final-project.git ~/easyep && cd ~/easyep
bash slurm/setup_env.sh                         # builds the HF and vLLM environments
sbatch slurm/download.sbatch                    # downloads models and datasets
FORCE=condo slurm/submit.sh slurm/eval.sbatch math easyep 64 aime24 aime25 hmmt25
```

Per-model job scripts live in [`slurm/`](slurm/) (`olmoe_all`, `moonlight_all`, `dsv2lite_all`, `mixtral_all`, `q235_all`, …).

## More detail

- [`docs/VISUAL_GUIDE.md`](docs/VISUAL_GUIDE.md): the full research story with exact numbers and caveats
- [`runs/FINDINGS.md`](runs/FINDINGS.md): lab notebook with every result and significance test
- [`docs/ARCHITECTURE_GUIDE.md`](docs/ARCHITECTURE_GUIDE.md): how the code works, including the math
- [`docs/SAMPLE_OUTPUTS.md`](docs/SAMPLE_OUTPUTS.md): example model outputs, in and out of domain
- [`AGENTS.md`](AGENTS.md) and [`docs/AGENT_PLAYBOOK.md`](docs/AGENT_PLAYBOOK.md): cluster setup and run recipes
