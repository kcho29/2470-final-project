"""Significance tests for the Example-Set Stability study (OLMoE) and the mixed-domain study (DeepSeek-V2-Lite).

Three families of comparisons, all written to runs/olmoe_robustness/stats.csv:

    mixed_vs_specialist   each DeepSeek mix vs. the specialist of one of its domains, on that domain's benchmarks
                          (42 comparisons). Paired: the same problems, so the test uses per-problem results.
    seed_vs_seed          OLMoE, 48 experts: every pair of example-set seeds (0-1, 0-2, 1-2) at each step
                          (EASY-EP, + 3-bit, full method), on GSM8K and MATH-500 (18 comparisons). Paired.
    rerun_vs_team         my seed-0 rerun vs. the team's seed-0 numbers at each step (8 comparisons). NOT paired:
                          the team's per-problem files are not in the repo, only their summaries, so this uses the
                          two runs' standard errors (normal approximation).

Columns: diff = a - b in accuracy points (pass@1, %), [lo, hi] = 95% interval, p = two-sided p-value,
p_holm = p adjusted with Holm's method within the family (for reading many comparisons at once).
Paired tests use the team's easyep.paired (problem-level bootstrap, 10,000 resamples).

usage (on the laptop, from the repo root):
    uv run python -m easyep.robustness_stats
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .paired import paired
from .robustness_analysis import RUNS, load_results, load_team_baselines, standard_error
from .robustness_plots import MIXED_EVAL

DOMAINS = ["math", "science", "medical", "code"]
DOMAIN_BENCHES = {"math": ["gsm8k", "math500"], "science": ["gpqa_diamond"], "medical": ["medqa_test"],
                  "code": ["humaneval", "mbpp"]}
MIXED_SUFFIX = "_easyep_k48_g3-{name}-160k_heal-router-200"
STEP_TAGS = {"easyep": "math_easyep_k48", "g3": "math_easyep_k48_g3-math-160k",
             "heal": "math_easyep_k48_g3-math-160k_heal-router-200"}
OLMOE_BENCHES = ["gsm8k", "math500"]


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment (controls the chance of any false positive within one family)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def _paired_row(family: str, eval_dir: Path, a: str, b: str, bench: str, **extra) -> dict:
    r = paired(eval_dir, a, b, [bench])
    return {"family": family, **extra, "bench": bench, "a": a, "b": b, "n": r["n"],
            "acc_a": r["acc_a"], "acc_b": r["acc_b"], "diff": r["diff"], "lo": r["lo"], "hi": r["hi"],
            "p": r["p_boot"]}


def mixed_vs_specialist() -> list[dict]:
    """Every mix vs. each of its domains' specialists, on that domain's benchmarks."""
    rows = []
    mixes = sorted(p.name for p in MIXED_EVAL.glob("mix-*") if p.is_dir())
    for mix in mixes:
        domains = mix.split("_")[0].removeprefix("mix-").split("-")
        for d in domains:
            spec = d + MIXED_SUFFIX.format(name=d)
            for bench in DOMAIN_BENCHES[d]:
                rows.append(_paired_row("mixed_vs_specialist", MIXED_EVAL, mix, spec, bench,
                                        domain=d, n_domains=len(domains), mixed_with="+".join(x for x in domains if x != d)))
    return rows


def seed_vs_seed() -> list[dict]:
    """OLMoE: every pair of example-set seeds at each step (paired on the same test problems)."""
    rows = []
    for step, tag in STEP_TAGS.items():
        for sa, sb in [(1, 0), (2, 0), (2, 1)]:
            for bench in OLMOE_BENCHES:
                rows.append(_paired_row("seed_vs_seed", RUNS, f"seed{sa}/{tag}", f"seed{sb}/{tag}", bench,
                                        step=step, seeds=f"{sa} vs {sb}"))
    return rows


def rerun_vs_team() -> list[dict]:
    """My seed-0 rerun vs. the team's seed 0 (unpaired: only the team's summaries exist)."""
    mine = load_results()
    mine = mine[mine.seed == 0]
    team = load_team_baselines()
    rows = []
    for _, t in team.iterrows():
        m = mine[(mine.tag == t.tag) & (mine.bench == t.bench)]
        if m.empty:
            continue
        m = m.iloc[0]
        diff = m.acc - t.acc
        se = math.hypot(standard_error(m.acc, m.n_problems), standard_error(t.acc, t.n_problems))
        p = math.erfc(abs(diff) / se / math.sqrt(2)) if se > 0 else 1.0
        rows.append({"family": "rerun_vs_team", "step": t.step, "bench": t.bench, "a": f"seed0/{t.tag}",
                     "b": f"team/{t.tag}", "n": int(m.n_problems), "acc_a": m.acc, "acc_b": t.acc, "diff": diff,
                     "lo": diff - 1.96 * se, "hi": diff + 1.96 * se, "p": p})
    return rows


def main():
    families = []
    if MIXED_EVAL.is_dir():
        families.append(mixed_vs_specialist())
    else:
        print(f"[stats] no mixed-domain results ({MIXED_EVAL}); skipping that family")
    families += [seed_vs_seed(), rerun_vs_team()]

    rows = []
    for fam in families:
        for r, ph in zip(fam, holm([r["p"] for r in fam])):
            rows.append({**r, "p_holm": ph})
    df = pd.DataFrame(rows)
    cols = ["family", "domain", "mixed_with", "n_domains", "step", "seeds", "bench", "a", "b", "n",
            "acc_a", "acc_b", "diff", "lo", "hi", "p", "p_holm"]
    df = df[[c for c in cols if c in df.columns]]
    out = RUNS / "stats.csv"
    df.to_csv(out, index=False, float_format="%.4f")

    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.max_columns", 20):
        for fam, g in df.groupby("family", sort=False):
            show = [c for c in ["domain", "mixed_with", "step", "seeds", "bench", "acc_a", "acc_b", "diff", "lo", "hi", "p",
                                "p_holm"] if c in g and g[c].notna().any()]
            print(f"\n== {fam} ({len(g)} comparisons; diff = a - b, points)")
            print(g[show].round(2).to_string(index=False))
    print(f"\n[stats] wrote {out}")


if __name__ == "__main__":
    main()
