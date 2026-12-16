"""Overlap checks for the Example-Set Stability study (CPU only; no model, no GPU).

Reads each seed's working folder (from slurm/olmoe_example_seeds.sbatch) and reports:
  1. problem overlap:  how many of the 300 drawn GSM8K-train problems each pair of seeds shares
                       (vs. the ~N*N/pool expected by chance)
  2. token counts:     total and completion tokens in each seed's example set
  3. expert overlap:   how many of the K kept experts per layer each pair of seeds shares
  4. subset add-on:    for each seed, re-select K experts from only the first n examples (n = 10, 25, 50, 100)
                       and compare with the selection from all examples

Everything is written to one JSON file and printed.

usage (on Oscar, after slurm/olmoe_example_seeds.sbatch has run for all seeds):
    $HF_PY -m easyep.robustness_overlap \
        --seed-dirs /oscar/scratch/$USER/easyep_olmoe_seed0 /oscar/scratch/$USER/easyep_olmoe_seed1 \
                    /oscar/scratch/$USER/easyep_olmoe_seed2 \
        --out /oscar/scratch/$USER/easyep_olmoe_seed0/robustness_overlap.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from easyep.select import load_scores, method_scores, topm

CALIB_REL = Path("calib/math/gsm8k_train.jsonl")
SCORES_REL = Path("scores/math.npz")


def read_calib(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def per_layer_overlap(a: list[list[int]], b: list[list[int]]) -> list[int]:
    """Number of shared experts on each layer."""
    return [len(set(x) & set(y)) for x, y in zip(a, b)]


def summarize(shared: list[int], k: int) -> dict:
    arr = np.array(shared)
    return {"mean_shared": float(arr.mean()), "min_shared": int(arr.min()), "max_shared": int(arr.max()),
            "mean_fraction": float(arr.mean() / k), "per_layer": arr.tolist()}


def select_experts(scores_path: Path, k: int, demos=None) -> list[list[int]]:
    """EASY-EP selection exactly as easyep.select does it, optionally from a subset of the examples."""
    return topm(method_scores(load_scores(scores_path, demos), "easyep"), k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed-dirs", nargs="+", required=True, help="working folders, one per seed")
    ap.add_argument("--k", type=int, default=48, help="experts kept per layer (headline setup: 48)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 25, 50, 100], help="subset sizes for the add-on")
    ap.add_argument("--pool-size", type=int, default=7473,
                    help="problems in the pool the 300 are drawn from (GSM8K train; used for the chance estimate)")
    ap.add_argument("--out", required=True, help="output JSON")
    args = ap.parse_args()

    dirs = {Path(d).name: Path(d) for d in args.seed_dirs}
    report: dict = {"k": args.k, "seed_dirs": {n: str(d) for n, d in dirs.items()}}

    # 1 + 2: problems drawn and token counts
    calib = {name: read_calib(d / CALIB_REL) for name, d in dirs.items()}
    ids = {name: {r["id"] for r in rows} for name, rows in calib.items()}
    report["tokens"] = {
        name: {"n_examples": len(rows),
               "total_tokens": int(sum(len(r["prompt_token_ids"]) + len(r["output_token_ids"][0]) for r in rows)),
               "completion_tokens": int(sum(len(r["output_token_ids"][0]) for r in rows))}
        for name, rows in calib.items()}
    report["problem_overlap"] = {}
    for a, b in itertools.combinations(dirs, 2):
        expected = len(ids[a]) * len(ids[b]) / args.pool_size
        report["problem_overlap"][f"{a} vs {b}"] = {"shared": len(ids[a] & ids[b]),
                                                     "expected_by_chance": round(expected, 1)}

    # 3: kept experts across seeds (all examples)
    full_sel = {name: select_experts(d / SCORES_REL, args.k) for name, d in dirs.items()}
    report["expert_overlap_between_seeds"] = {
        f"{a} vs {b}": summarize(per_layer_overlap(full_sel[a], full_sel[b]), args.k)
        for a, b in itertools.combinations(dirs, 2)}

    # 4: add-on, selection from the first n examples vs. from all examples
    report["subset_vs_all"] = {}
    for name, d in dirs.items():
        n_rows = len(calib[name])
        report["subset_vs_all"][name] = {
            str(n): summarize(per_layer_overlap(select_experts(d / SCORES_REL, args.k, slice(0, n)), full_sel[name]),
                              args.k)
            for n in args.sizes if n < n_rows}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"[overlap] problems shared between seeds (of {len(next(iter(ids.values())))}):")
    for pair, v in report["problem_overlap"].items():
        print(f"  {pair}: {v['shared']} shared (about {v['expected_by_chance']} expected by chance)")
    print("[overlap] tokens per example set:")
    for name, v in report["tokens"].items():
        print(f"  {name}: {v['total_tokens']} total, {v['completion_tokens']} completion")
    print(f"[overlap] kept experts shared between seeds (of {args.k} per layer):")
    for pair, v in report["expert_overlap_between_seeds"].items():
        print(f"  {pair}: mean {v['mean_shared']:.1f}, min {v['min_shared']}")
    print(f"[overlap] selection from the first n examples vs. all (shared of {args.k} per layer):")
    for name, by_n in report["subset_vs_all"].items():
        print(f"  {name}: " + ", ".join(f"n={n}: {v['mean_shared']:.1f}" for n, v in by_n.items()))
    print(f"[overlap] wrote {args.out}")


if __name__ == "__main__":
    main()
