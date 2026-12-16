# Cross-domain coding failure analysis

| Model | Benchmark | Pass@1 (%) | Truncated (%) | Mean output tokens |
|---|---|---:|---:|---:|
| Full Qwen3-30B | humaneval | 92.07 | 3.66 | 3433.7 |
| Full Qwen3-30B | mbpp | 82.88 | 1.95 | 2835.9 |
| Math-pruned (64 experts) | humaneval | 1.83 | 46.34 | 8737.4 |
| Math-pruned (64 experts) | mbpp | 0.00 | 43.58 | 8060.2 |
| Math-pruned + GPTQ + router healing | humaneval | 0.61 | 18.29 | 5475.7 |
| Math-pruned + GPTQ + router healing | mbpp | 0.00 | 36.96 | 7490.5 |
| Code-pruned + GPTQ + router healing | humaneval | 87.80 | 7.32 | 4176.7 |
| Code-pruned + GPTQ + router healing | mbpp | 76.65 | 5.84 | 3526.1 |

Source: existing evaluation summaries in runs/eval. No new model inference.
Interpretation: higher truncation and longer outputs are associated with the observed coding failures,
but summary-level statistics alone cannot establish why individual answers failed.
