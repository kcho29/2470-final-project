# Domain-Aware MoE Compression

[Final report (PDF)](dl_final_project.pdf) · [Visual guide](docs/VISUAL_GUIDE.md) · [Reproduction instructions](#reproduce)

How much smaller can a mixture-of-experts (MoE) model get if it only needs to do one job? With 25 worked examples per domain, we compressed Qwen3-30B from **61.1 GB to an estimated 8.8 GB per specialist**. Across math, science, medicine, and code, the four specialists averaged **73.3% pass@1** compared with **76.3%** for the full model.

We reproduced [EASY-EP](https://arxiv.org/abs/2504.06792) to rank and prune experts in each layer. We then used the same examples to quantize the surviving experts with 3-bit GPTQ and fine-tune the router to match the full model's predictions. On Qwen3-30B, this leaves 64 of 128 experts per layer and still routes each token to eight.

![Accuracy and weight size across six models evaluated in all four domains](figs/main_comparison.png)

## Results

We studied ten MoE checkpoints. Six have full-model, pruning-only (EASY-EP), and compressed specialist results across all four domains. The [ten-model comparison](runs/compression_tradeoff_analysis/) also covers OLMoE, Moonlight, DeepSeek-V2-Lite, and Mixtral on a subset of domains.

| Model | Full | EASY-EP | Our method |
|---|---:|---:|---:|
| Qwen3-30B-A3B | 76.3% · 61.1 GB | 73.9% · 32.1 GB | **73.3% · 8.8 GB** |
| Qwen4-35B-A3B | 87.6% · 70.1 GB | 87.6% · 37.9 GB | **84.7% · 12.0 GB** |
| MiniCPM5-15B-A2.5B | 86.2% · 30.0 GB | 72.8% · 16.4 GB | **77.5% · 5.4 GB** |
| LFM2.5-8B-A1B | 62.3% · 16.9 GB | 59.0% · 13.1 GB | **57.4% · 3.7 GB** |
| GPT-OSS-20B | 77.8% · 13.8 GB | 74.3% · 8.7 GB | **68.0% · 7.5 GB** |
| Qwen3-235B-A22B | 82.7% · 470.2 GB | 54.4% · 188.8 GB | **77.7% · 60.6 GB** |

Each score averages benchmarks within a domain and weights the four domains equally. **Each domain uses its own specialist.** The table reports the largest specialist's weight size for each method. The math score averages AIME 2024, AIME 2025, and HMMT 2025. We report MATH-500 and GSM8K separately. [Per-domain scores](figs/domain_heatmap.png) · [Scores and storage estimates (CSV)](runs/compression_tradeoff_analysis/tradeoff_summary.csv)

Qwen3-235B keeps 48 experts per layer for math and medicine and 64 for science and code. Its EASY-EP comparison uses 48 in each domain and strict grading, which penalizes missing answer delimiters in science and medicine. Qwen4 math skips router fine-tuning. GPT-OSS ships in MXFP4, which leaves less room for further weight compression.

### What changes at the same weight size?

- **Router fine-tuning** raised Qwen3-30B competition math from 60.3% to 64.6% at 8.8 GB. Pruning alone scored 62.2% at 32.1 GB. [Ablation results](figs/slides/slide5_ablation_8gb.png)
- **Domain choice** mattered on HumanEval. The 8.8 GB Qwen3-30B math specialist passed one of 164 tasks (0.6%), the code specialist passed 87.8%, and the full model passed 92.1%. The math specialist hit the output limit on 18.3% of tasks, so truncation alone cannot explain the gap. [Coding analysis](runs/ood_coding_analysis/) · [Three-model comparison](figs/talk_ood_code.png)
- **Starting model** mattered too. At similar sizes, MiniCPM5-15B specialists averaged 77.5% at 5.4 GB versus 67.9% for MiniCPM5-2B at 5.0 GB. Qwen3-235B specialists averaged 77.7% at up to 60.6 GB versus 76.3% for full Qwen3-30B at 61.1 GB. The 49.5 GB Qwen3-235B math specialist scored 71.1% versus 73.3% for the 470.2 GB original. [Official releases](figs/talk_big_vs_small.png) · [Qwen4 FP8 comparison](figs/qwen4_vs_official.png)

### Can one checkpoint cover several domains?

On DeepSeek-V2-Lite we compared four specialists with all 11 combinations of two, three, or four domains. Each compressed checkpoint kept 48 of 64 routed experts per layer and used an estimated 6.58 GB. We mixed domains during expert selection, GPTQ, and router fine-tuning.

| DeepSeek-V2-Lite pass@1 | GSM8K | MATH-500 | GPQA Diamond | MedQA | HumanEval | MBPP |
|---|---:|---:|---:|---:|---:|---:|
| Full model | 67.9% | 26.2% | 17.7% | 36.8% | 54.3% | 42.4% |
| Specialist for each domain | 60.7% | 17.2% | 18.7% | 25.8% | 40.2% | 32.7% |
| One four-domain model | 58.3% | 16.6% | 16.7% | 32.8% | 36.0% | 32.7% |

The four-domain model gained 7.1 percentage points on MedQA over the medical specialist. Only that difference among these six comparisons remained significant after Holm correction across all 42 mix-versus-specialist tests. [All combinations](runs/olmoe_robustness/figs/mixed_vs_specialists.png) · [Paired tests](runs/olmoe_robustness/stats.csv) · [Run summaries](runs/dsv2lite_mixed/eval/)

### How many calibration examples are enough?

On OLMoE math, five GSM8K training responses picked 96.5% of the same experts as 300 responses. The 3-bit model still benefited from more examples. GSM8K pass@1 rose from 53.6% with five to 60.4% with 100 and 60.0% with 300. These were nested subsets of one pool of short responses. [Calibration-size study](runs/olmoe_calibsize/olmoe_calibsize_experiment.md)

In a separate study with three calibration seeds and 300 responses each, router fine-tuning improved GSM8K on every seed. Average pass@1 rose from 56.4% after pruning and GPTQ to 59.4% after tuning, compared with 61.5% for pruning alone. [Seed-by-seed results](runs/olmoe_robustness/results.csv) · [Stability plots](runs/olmoe_robustness/figs/stability_by_seed.png)

## Experimental setup

| Domain | Calibration source | Held-out evaluation |
|---|---|---|
| Math | AIME 2023 or GSM8K train | AIME 2024/25, HMMT Feb. 2025, MATH-500, GSM8K test |
| Science | GPQA Main excluding Diamond | GPQA Diamond |
| Medicine | MedQA train | MedQA test |
| Code | LiveCodeBench v3 additions or sanitized MBPP train | HumanEval, sanitized MBPP test |

The standard Qwen3 setup uses 25 seeded calibration questions per domain and one full-model response per question. Router healing uses 20 responses for training and five for validation. Some runs use all 30 AIME 2023 questions, 100 MedQA questions, or larger pools of short GSM8K and MBPP responses. Evaluation measures pass@1, with unit tests for code. See the [calibration and evaluation notes](docs/VISUAL_GUIDE.md#calibration-and-evaluation) for counts and run-specific settings.

The charts report weight storage in decimal GB. Most low-bit results use simulated quantization and analytic storage estimates. One packed INT4 Qwen3-30B checkpoint measured 10.60 GB on disk versus 10.61 GB estimated. Runtime memory also depends on the KV cache and serving overhead. [Packed INT4 verification](runs/eval/math_easyep_k64_q4_packed/)

## Discussion and future work

Aggressive pruning can cause repetitive generation. Router fine-tuning can recover much of the lost accuracy, although very small expert budgets still limit performance. Open questions include whether the mixed-domain results hold on larger models, how to distribute experts across layers at a fixed size, and how packed 3-bit checkpoints perform under realistic serving loads.

## Reproduce

Run the tests and rebuild the figures and analyses from saved summaries on CPU.

```bash
uv sync
uv run pytest tests/
uv run python -m easyep.viz results --runs runs/eval --out figs/
uv run python -m easyep.viz_cross --out figs/
uv run python -m easyep.viz_slides --out figs/slides
uv run python -m easyep.robustness_plots
uv run python scripts/analyze_compression_tradeoff.py --root .
uv run python scripts/analyze_ood_coding.py --root .
uv run python scripts/plot_ood_coding.py
```

GPU experiments use separate Hugging Face and vLLM environments. Reproducing generation requires the model checkpoints and benchmark datasets. Recomputing the paired tests also requires per-problem generations, which are excluded from Git. See the [run guide](AGENTS.md) and [experiment recipes](docs/AGENT_PLAYBOOK.md).

On Oscar, submit through [`slurm/submit.sh`](slurm/submit.sh). It defaults to the preemptible scavenger queue unless both `CONDO_ACCOUNT` and `CONDO_QOS` are set. The study scripts cover [calibration size](slurm/olmoe_calib_size.sbatch), [calibration seeds](slurm/olmoe_example_seeds.sbatch), and [mixed domains](slurm/dsv2lite_mixed_domains.sbatch).

- [Visual guide and results](docs/VISUAL_GUIDE.md)
- [Architecture and implementation](docs/ARCHITECTURE_GUIDE.md)
- [Findings and statistical tests](runs/FINDINGS.md)
- [Qualitative examples](docs/SAMPLE_OUTPUTS.md)
- [Presentation figure outline](figs/slides/OUTLINE.md)
