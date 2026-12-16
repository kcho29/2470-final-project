"""Analysis setup for the OLMoE Example-Set Stability study.

This file does the setup: finding the result files, reading them into one tidy table, checking units, and
loading the team's seed-0 baselines.

Expected layout on the laptop (copy from Oscar; only the small files are needed):
    runs/olmoe_robustness/seed<N>/<run name>/<bench>.summary.json
    runs/olmoe_robustness/seed<N>/<run name>/easyep_quant.json     (3-bit runs)
    runs/olmoe_robustness/seed<N>/<run name>/easyep_heal.json      (healed runs)
where seed<N>/ is the contents of /oscar/scratch/$USER/easyep_olmoe_seed<N>/eval/.

Run names follow the project's pattern (full, math_easyep_k48, ..._g3-math-160k, ..._heal-router-200). Only the
48-expert runs belong to this study; other run folders are ignored.

usage (on the laptop, from the repo root):
    uv run python -m easyep.robustness_analysis
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "olmoe_robustness"
TEAM_EVAL = ROOT / "runs" / "olmoe" / "eval"      # the team's seed-0 results (read only)
FIGS = RUNS / "figs"                               # my figures (never the shared figs/ folder)
BENCHES = ["gsm8k", "math500"]

TEAM_BASELINES = [
    "full",
    "math_easyep_k48",
    "math_easyep_k48_g3-math-160k",
    "math_easyep_k48_g3-math-160k_heal-router-200",
]

_TAG_RE = re.compile(r"^math_easyep_k(?P<k>48)(?P<g3>_g3-math-160k)?(?P<heal>_heal-router-200)?$")


def parse_tag(tag: str) -> dict | None:
    """Run name -> fields (the full model gets k=None). Returns None for runs outside this study."""
    if tag == "full":
        return {"k": None, "bits": 16, "healed": False, "step": "full"}
    m = _TAG_RE.match(tag)
    if not m:
        return None
    healed = m["heal"] is not None
    step = "heal" if healed else ("g3" if m["g3"] else "easyep")
    return {"k": int(m["k"]), "bits": 3 if m["g3"] else 16, "healed": healed, "step": step}


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def read_run(run_dir: Path) -> list[dict]:
    """One row per benchmark for one run folder."""
    tag = run_dir.name
    fields = parse_tag(tag)
    if fields is None:
        return []
    quant = _read_json(run_dir / "easyep_quant.json")
    heal = _read_json(run_dir / "easyep_heal.json")
    rows = []
    for bench in BENCHES:
        summary = _read_json(run_dir / f"{bench}.summary.json")
        if summary is None:
            continue
        rows.append({
            "tag": tag,
            **fields,
            "bench": bench,
            "acc": summary["pass@1"],                  # already a percentage (0-100)
            "trunc": summary["truncated_frac"],        # a fraction (0-1)
            "mean_tokens": summary["mean_tokens"],
            "n_problems": summary["num_problems"],
            "size_gb": quant.get("model_gb") if quant else None,
            "val_kl_after": heal.get("val_kl_after") if heal else None,
        })
    return rows


def load_results() -> pd.DataFrame:
    """All of my runs: runs/olmoe_robustness/seed<N>/<run name>/..."""
    rows = []
    for seed_dir in sorted(RUNS.glob("seed*")):
        seed = int(seed_dir.name.removeprefix("seed"))
        for run_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
            rows += [{"seed": seed, **r} for r in read_run(run_dir)]
    return pd.DataFrame(rows)


def load_team_baselines() -> pd.DataFrame:
    """The team's seed-0 results for the runs I compare against (my seed-0 rerun should reproduce these)."""
    rows = []
    for tag in TEAM_BASELINES:
        run_dir = TEAM_EVAL / tag
        if not run_dir.is_dir():
            raise FileNotFoundError(f"team baseline missing: {run_dir}")
        rows += [{"seed": 0, "source": "team", **r} for r in read_run(run_dir)]
    return pd.DataFrame(rows)


def check_units(df: pd.DataFrame) -> None:
    """Fail loudly if a number is outside its expected range (the project's percent-vs-fraction trap)."""
    if df.empty:
        return
    assert df["acc"].between(0, 100).all(), "accuracy should be a percentage (0-100)"
    assert df["trunc"].between(0, 1).all(), "truncated_frac should be a fraction (0-1)"
    assert (df["n_problems"] > 0).all(), "every summary should report its number of problems"


def standard_error(acc_percent: float, n_problems: int) -> float:
    """Standard error of one run's accuracy, in percentage points (one try per question)."""
    p = acc_percent / 100
    return 100 * math.sqrt(p * (1 - p) / n_problems)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    mine = load_results()
    team = load_team_baselines()
    check_units(mine)
    check_units(team)

    print(f"[analysis] my results: {len(mine)} rows from {mine['tag'].nunique() if not mine.empty else 0} runs")
    print(f"[analysis] team baselines: {len(team)} rows")
    if not mine.empty:
        mine.to_csv(RUNS / "results.csv", index=False)
        print(f"[analysis] wrote {RUNS / 'results.csv'}")


if __name__ == "__main__":
    main()
