# Cross-model compression tradeoff analysis

Source: saved project evaluation summaries and the project's own `easyep.viz_cross._blended_rows` aggregation.
No new model inference was run.

| Model | Accuracy retention | Storage reduction | Compression | vs EASY-EP (accuracy pts) |
|---|---:|---:|---:|---:|
| Qwen3-30B | 96.13% | 85.61% | 6.95x | -0.63 |
| Qwen4-35B | 96.74% | 82.92% | 5.86x | -2.84 |
| MiniCPM5-15B | 89.85% | 82.01% | 5.56x | +4.69 |
| LFM2.5-8B | 92.21% | 78.03% | 4.55x | -1.61 |
| GPT-OSS-20B | 87.37% | 45.26% | 1.83x | -6.25 |
| OLMoE-1B-7B | 88.84% | 79.37% | 4.85x | -0.68 |
| Moonlight-16B | 89.77% | 77.74% | 4.49x | -7.27 |
| DeepSeek-V2-Lite | 78.69% | 79.00% | 4.76x | +0.92 |
| Mixtral-8x7B | 82.61% | 82.45% | 5.70x | -3.26 |
| Qwen3-235B | 93.91% | 87.10% | 7.75x | +23.27 |

## Interpretation and limitations

- Higher accuracy retention and greater storage reduction indicate a better tradeoff, but there is no single universally optimal point.
- Each domain is evaluated with a **separately domain-specialized compressed model**. These averages do not show the general-purpose accuracy of one compressed checkpoint.
- The script reproduces the repository's **equal-weight mean of domain accuracies**; benchmark accuracies are averaged within each domain.
- For each model, reported storage is the **largest specialist configuration** among its evaluated domains, not an average and not measured peak GPU RAM.
- Some architectures are evaluated on fewer domains, so their accuracy averages are not directly comparable; check `domains_tested`.
- GPT-OSS-20B ships with quantized experts already; its original storage baseline differs from 16-bit models.
- This is a secondary analysis of existing evaluations, not a fresh independent experimental replication.
