## Robustness: OLMoE Example-Set Stability (only on this model and the math domain)

"Example-Set Stability": seeing if the results still hold across different calibration seeds of example problems.
- Question: Do the headline math result and its comparison to EASY-EP hold up when the example problems are drawn with a different seed?
- Take OLMoE (48 experts). Domain: math (GSM8K), with 3-bit GPTQ capped at 160k tokens.
- Across two other seeds, compare performance across EASY-EP, EASY-EP + 3-bit GPTQ, and our Full Method.

---

## Baselines (existing seed-0 results from the team, GSM8K / MATH-500 pass@1 %)

The full model is not built from the example problems, so it is the same reference for every seed and every run.

| Role | Run name | GSM8K | MATH-500 | Size |
|---|---|---|---|---|
| Reference | `full` | 66.2 | 23.2 | 13.84 GB |

### Example-Set Stability (48 experts)

| Method | Run name | GSM8K | MATH-500 | Size |
|---|---|---|---|---|
| EASY-EP alone | `math_easyep_k48` | 61.6 | 19.2 | — |
| EASY-EP + 3-bit GPTQ | `math_easyep_k48_g3-math-160k` | 57.4 | 18.0 | 2.85 GB |
| Full method (+ router healing) | `math_easyep_k48_g3-math-160k_heal-router-200` | 61.4 | 18.0 | 2.85 GB |

All of these come from `runs/olmoe/eval/<run name>/`. I rerun seed 0 myself as a reproducibility check, so every
comparison uses my own setup and my own per-problem files; the team's numbers above are what my seed-0 rerun should
reproduce (within noise).

---

## Fixed settings (same for every run)

- Tests: GSM8K (1,319 problems) and MATH-500 (500 problems), one try per question.
- Answer length limit: 4,096 tokens. Sampling: temperature 0.6, top-p 0.95, top-k 20 (project defaults).
- Example problems: 300 drawn from GSM8K train, one solution each.
- Router healing: router only, KL to the full model, 200 steps, healing seed 0, 4:1 train:validation split.
- Testing seed: 0 for every run, so only the example set differs between seeds.

## Seeds

- Seeds 0, 1 and 2. Seed 0 is my reproducibility rerun of the team's result.
- The seed changes two things: which 300 problems are drawn, and how the full model writes their solutions.
- Each seed gets its own working folder on Oscar (otherwise the scripts skip "finished" work, and healing stops with
  an error because its cached teacher predictions came from a different example set).

## What I measure

- Accuracy (pass@1) on GSM8K and MATH-500.
- Looping rate (`truncated_frac`) and average answer length (`mean_tokens`).
- Overlap of drawn problems between seeds, overlap of kept experts between seeds, and token count of each
  seed's example set.
- Add-on (no GPU): re-select experts from the first 10, 25, 50 and 100 of each seed's 300 examples and compare with
  the 300-example selection.

## How I judge noise

- Paired tests (`easyep.paired`) on my own per-problem files.
- Standard error of a single run: about ±1.3 points on GSM8K, about ±1.3–1.7 on MATH-500.
- Report each method as mean ± standard deviation across the 3 seeds, and check whether the ranking of methods
  stays the same in every seed.

## Known limitations

- Math only, one model (OLMoE).
- The seed changes both the problem draw and the written solutions, so these two effects are not separated.
