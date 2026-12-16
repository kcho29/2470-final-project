"""Figures for my two studies, in the project's figure style (easyep.viz palette and fonts).

Example-Set Stability (OLMoE, 48 of 64 experts, seeds 0-2):
    stability_by_seed       accuracy of each step of the method (EASY-EP, + 3-bit, full method) for every seed,
                            mean +- std across seeds, full model as a dashed line; one panel per benchmark
    reproducibility_seed0   my seed-0 rerun vs the team's seed-0 results, +-1 standard error
    expert_overlap          kept experts shared between seeds, and when re-selecting from the first n examples

Mixed domains (DeepSeek-V2-Lite, 48 of 64 experts, full method):
    mixed_vs_specialists    for each benchmark, the specialist of that domain next to every mix that contains the
                            domain (pairs, triples, all four), full model as a dashed line, +-1 standard error
    mixed_gap               mix minus specialist (points) for every mix and benchmark, by number of domains mixed

Inputs (on the laptop):
    runs/olmoe_robustness/results.csv            from easyep.robustness_analysis
    runs/olmoe_robustness/robustness_overlap.json from easyep.robustness_overlap
    runs/dsv2lite_mixed/eval/<run name>/<bench>.summary.json
        = the contents of /oscar/scratch/$USER/easyep_dsv2lite_mixed/eval/
Figures go to runs/olmoe_robustness/figs/ (never the shared figs/ folder), as .png and .pdf.

usage (on the laptop, from the repo root):
    uv run python -m easyep.robustness_plots            # every figure whose inputs exist
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .robustness_analysis import FIGS, RUNS, load_results, load_team_baselines, standard_error
from .viz import INK, INK2, MUTED, SEQ, SERIES, _save

ROOT = Path(__file__).resolve().parents[2]
MIXED_EVAL = ROOT / "runs" / "dsv2lite_mixed" / "eval"
OVERLAP_JSON = RUNS / "robustness_overlap.json"

STEP_ORDER = ["easyep", "g3", "heal"]
STEP_LABEL = {"easyep": "EASY-EP\n(48 experts)", "g3": "+ 3-bit", "heal": "Full method\n(+ healing)", "full": "Full model"}
BENCH_LABEL = {"gsm8k": "GSM8K", "math500": "MATH-500", "gpqa_diamond": "GPQA Diamond", "medqa_test": "MedQA",
               "humaneval": "HumanEval", "mbpp": "MBPP"}
DOMAINS = ["math", "science", "medical", "code"]
DOMAIN_BENCHES = {"math": ["gsm8k", "math500"], "science": ["gpqa_diamond"], "medical": ["medqa_test"],
                  "code": ["humaneval", "mbpp"]}
DOMAIN_OF = {b: d for d, bs in DOMAIN_BENCHES.items() for b in bs}
MIX_COLOR = {1: SEQ[7], 2: SEQ[5], 3: SEQ[3], 4: SEQ[2]}            # specialist (darkest) -> all four (lightest)
MIX_LABEL = {1: "Specialist", 2: "Mix of 2", 3: "Mix of 3", 4: "Mix of all 4"}


# ---- Example-Set Stability ------------------------------------------------------------------------------------------

def fig_stability_by_seed(df: pd.DataFrame, out: Path) -> None:
    benches = [b for b in ("gsm8k", "math500") if b in set(df.bench)]
    seeds = sorted(df.seed.unique())
    w = 0.8 / len(seeds)
    fig, axes = plt.subplots(1, len(benches), figsize=(4.2 * len(benches), 3.2), squeeze=False)
    for ax, b in zip(axes[0], benches):
        d = df[df.bench == b]
        for i, s in enumerate(seeds):
            for j, step in enumerate(STEP_ORDER):
                r = d[(d.seed == s) & (d.step == step)]
                if len(r):
                    ax.bar(j - 0.4 + w * (i + 0.5), r.acc.iloc[0], width=w - 0.03, color=SERIES[i],
                           label=f"Seed {s}" if j == 0 else None)
        for j, step in enumerate(STEP_ORDER):
            v = d[d.step == step].acc
            if len(v) > 1:
                ax.errorbar(j, v.mean(), yerr=v.std(ddof=1), fmt="D", color=INK, markersize=4, capsize=3,
                            label="Mean ± std" if j == 0 else None)
        full = d[d.step == "full"].acc
        if len(full):
            ax.axhline(full.iloc[0], color=INK, linestyle="--", linewidth=1.2, label="Full model")
        ax.set_xticks(range(len(STEP_ORDER)), [STEP_LABEL[s] for s in STEP_ORDER])
        ax.set_ylabel("pass@1 (%)")
        ax.set_title(BENCH_LABEL[b], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("OLMoE: each step of the method, rebuilt from 3 example sets", x=0.01, ha="left",
                 fontweight="semibold")
    fig.tight_layout()
    _save(fig, out, "stability_by_seed")


def fig_reproducibility(mine: pd.DataFrame, team: pd.DataFrame, out: Path) -> None:
    steps = ["full"] + STEP_ORDER
    benches = [b for b in ("gsm8k", "math500") if b in set(mine.bench)]
    fig, axes = plt.subplots(1, len(benches), figsize=(4.2 * len(benches), 3.2), squeeze=False)
    for ax, b in zip(axes[0], benches):
        for i, (label, color, src) in enumerate([("Team (seed 0)", MUTED, team), ("My rerun (seed 0)", SERIES[0],
                                                                                    mine[mine.seed == 0])]):
            for j, step in enumerate(steps):
                r = src[(src.bench == b) & (src.step == step)]
                if not len(r):
                    continue
                v, n = r.acc.iloc[0], r.n_problems.iloc[0]
                ax.bar(j - 0.2 + 0.4 * i, v, width=0.37, color=color, label=label if j == 0 else None,
                       yerr=standard_error(v, n), capsize=2, error_kw={"ecolor": INK2, "elinewidth": 0.8})
        ax.set_xticks(range(len(steps)), [STEP_LABEL[s] for s in steps])
        ax.set_ylabel("pass@1 (%)")
        ax.set_title(BENCH_LABEL[b], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("OLMoE: seed-0 rerun vs. the team's seed-0 results (±1 standard error)", x=0.01, ha="left",
                 fontweight="semibold")
    fig.tight_layout()
    _save(fig, out, "reproducibility_seed0")


def fig_expert_overlap(ov: dict, out: Path) -> None:
    k = ov["k"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.0))
    pairs = list(ov["expert_overlap_between_seeds"].items())
    names = [p.replace("easyep_olmoe_", "").replace(" vs ", " vs\n") for p, _ in pairs]
    means = [v["mean_shared"] for _, v in pairs]
    lo = [v["mean_shared"] - v["min_shared"] for _, v in pairs]
    hi = [v["max_shared"] - v["mean_shared"] for _, v in pairs]
    a1.bar(range(len(pairs)), means, color=SERIES[0], width=0.6, yerr=[lo, hi], capsize=3,
           error_kw={"ecolor": INK2, "elinewidth": 0.8})
    a1.axhline(k, color=INK, linestyle="--", linewidth=1.2)
    a1.set_xticks(range(len(pairs)), names)
    a1.set_ylim(k - 6, k + 0.5)
    a1.set_ylabel(f"kept experts shared (of {k})")
    a1.set_title("Between seeds (mean; bars = min–max layer)", loc="left")
    a1.grid(axis="x", visible=False)
    for i, (seed, by_n) in enumerate(ov["subset_vs_all"].items()):
        ns = sorted(int(n) for n in by_n)
        a2.plot(ns, [by_n[str(n)]["mean_shared"] for n in ns], marker="o", color=SERIES[i],
                label=seed.replace("easyep_olmoe_", ""))
    a2.axhline(k, color=INK, linestyle="--", linewidth=1.2, label="All 300 (reference)")
    a2.set_xscale("log")
    a2.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    a2.set_xlabel("examples used to select experts")
    a2.set_ylabel(f"shared with the 300-example choice (of {k})")
    a2.set_title("Re-selecting from the first n examples", loc="left")
    a2.legend(loc="lower right")
    _save(fig, out, "expert_overlap")


# ---- Mixed domains --------------------------------------------------------------------------------------------------

_MIX_TAG = re.compile(r"^(?P<name>math|science|medical|code|mix-[a-z-]+)_easyep_k48_g3-(?P=name)-160k_heal-router-200$")


def load_mixed(eval_dir: Path = MIXED_EVAL) -> pd.DataFrame:
    """One row per (model, benchmark): the full model, the 4 specialists and the 11 mixes."""
    rows = []
    for run_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        if run_dir.name == "full":
            name, domains = "full", []
        else:
            m = _MIX_TAG.match(run_dir.name)
            if not m:
                continue
            name = m["name"]
            domains = name.removeprefix("mix-").split("-")
        for f in sorted(run_dir.glob("*.summary.json")):
            s = json.loads(f.read_text())
            rows.append({"model": name, "domains": "+".join(domains), "n_domains": len(domains),
                         "bench": f.name.removesuffix(".summary.json"),
                         "acc": s["pass@1"], "trunc": s["truncated_frac"], "n_problems": s["num_problems"]})
    df = pd.DataFrame(rows)
    if len(df):
        assert df.acc.between(0, 100).all() and df.trunc.between(0, 1).all(), "unit check failed"
    return df


def _short(domains: str, own: str) -> str:
    """Bar label: the domains mixed in besides this benchmark's own domain."""
    others = [d for d in domains.split("+") if d != own]
    return "alone" if not others else "+ " + " + ".join(others)


def fig_mixed_vs_specialists(df: pd.DataFrame, out: Path) -> None:
    benches = [b for b in BENCH_LABEL if b in set(df.bench)]
    ncol = 3
    nrow = math.ceil(len(benches) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), squeeze=False)
    seen = set()
    for ax, b in zip(axes.flat, benches):
        own = DOMAIN_OF[b]
        d = df[(df.bench == b) & (df.n_domains > 0) & df.domains.str.split("+").apply(lambda ds: own in ds)]
        d = d.sort_values(["n_domains", "domains"])
        for x, r in enumerate(d.itertuples()):
            lab = MIX_LABEL[r.n_domains] if r.n_domains not in seen else None
            seen.add(r.n_domains)
            ax.bar(x, r.acc, width=0.75, color=MIX_COLOR[r.n_domains], label=lab,
                   yerr=standard_error(r.acc, r.n_problems), capsize=2, error_kw={"ecolor": INK2, "elinewidth": 0.8})
        full = df[(df.model == "full") & (df.bench == b)]
        if len(full):
            ax.axhline(full.acc.iloc[0], color=INK, linestyle="--", linewidth=1.2,
                       label="Full model" if "full" not in seen else None)
            seen.add("full")
        ax.set_xticks(range(len(d)), [_short(s, own) for s in d.domains], rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("pass@1 (%)")
        ax.set_title(f"{BENCH_LABEL[b]} ({own})", loc="left")
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(benches):]:
        ax.axis("off")
    fig.legend(loc="upper left", bbox_to_anchor=(1.0, 0.98), frameon=False)
    fig.suptitle("DeepSeek-V2-Lite, 48 of 64 experts, full method: mixes vs. the specialist (±1 standard error)",
                 x=0.01, ha="left", fontweight="semibold")
    fig.tight_layout()
    _save(fig, out, "mixed_vs_specialists")


def fig_mixed_gap(df: pd.DataFrame, out: Path) -> None:
    spec = df[df.n_domains == 1].set_index("bench").acc
    rows = []
    for r in df[df.n_domains > 1].itertuples():
        if DOMAIN_OF.get(r.bench) in r.domains.split("+") and r.bench in spec.index:
            rows.append({"bench": r.bench, "n_domains": r.n_domains, "gap": r.acc - spec[r.bench]})
    g = pd.DataFrame(rows)
    if g.empty:
        return
    benches = [b for b in BENCH_LABEL if b in set(g.bench)]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    rng = np.random.default_rng(0)
    for i, b in enumerate(benches):
        for n in (2, 3, 4):
            v = g[(g.bench == b) & (g.n_domains == n)].gap
            x = i + (n - 3) * 0.22
            ax.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=14, color=MIX_COLOR[n],
                       label=MIX_LABEL[n] if i == 0 else None, zorder=3)
            if len(v):
                ax.hlines(v.mean(), x - 0.08, x + 0.08, color=INK, linewidth=1.5, zorder=4)
    ax.axhline(0, color=INK, linestyle="--", linewidth=1.0)
    ax.set_xticks(range(len(benches)), [BENCH_LABEL[b] for b in benches])
    ax.set_ylabel("mix − specialist (points)")
    ax.set_title("Accuracy change from mixing, by number of domains (line = mean)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="x", visible=False)
    _save(fig, out, "mixed_gap")


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    mine = load_results()
    if not mine.empty:
        fig_stability_by_seed(mine, FIGS)
        fig_reproducibility(mine, load_team_baselines(), FIGS)
    if OVERLAP_JSON.exists():
        fig_expert_overlap(json.loads(OVERLAP_JSON.read_text()), FIGS)
    if MIXED_EVAL.is_dir():
        mixed = load_mixed()
        if not mixed.empty:
            fig_mixed_vs_specialists(mixed, FIGS)
            fig_mixed_gap(mixed, FIGS)
    else:
        print(f"[plots] no mixed-domain results yet ({MIXED_EVAL}); skipping those figures")


if __name__ == "__main__":
    main()
