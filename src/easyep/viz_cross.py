"""Cross-architecture visual figures: OLMoE 2D (k x bits) frontier/heatmap,
Qwen3-235B Stage 3A scaling, and the universal post-heal val_kl_after threshold law.

Usage:
    uv run python -m easyep.viz_cross --out figs/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Consistent, crisp publication style
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.fontsize": 8.8,
        "savefig.dpi": 240,
    }
)

# OLMoE-1B-7B-0125-Instruct analytic bf16 size (GB): non-expert = 0.88 GB, 64 experts = 12.96 GB
OLMOE_NON_EXPERT_GB = 0.88
OLMOE_ALL_EXPERT_BF16_GB = 12.96


def _olmoe_bf16_gb(k: int) -> float:
    return OLMOE_NON_EXPERT_GB + OLMOE_ALL_EXPERT_BF16_GB * (k / 64.0)


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _olmoe_point(root: Path, tag: str) -> dict | None:
    d = root / tag
    g = _load_json(d / "gsm8k.summary.json")
    m = _load_json(d / "math500.summary.json")
    if g is None:
        return None
    q = _load_json(d / "easyep_quant.json")
    h = _load_json(d / "easyep_heal.json")
    gb = q.get("model_gb") if q else None
    if gb is None:
        if tag == "full":
            gb = 13.84
        elif "_k" in tag:
            k = int(tag.split("_k")[1].split("_")[0])
            gb = _olmoe_bf16_gb(k)
    return {
        "tag": tag,
        "gb": gb,
        "gsm8k": float(g["pass@1"]),
        "math500": float(m["pass@1"]) if m else None,
        "kl_after": float(h["val_kl_after"]) if (h and "val_kl_after" in h) else None,
        "kl_before": float(h["val_kl_before"]) if (h and "val_kl_before" in h) else None,
    }


def plot_olmoe_2d(olmoe_eval: Path, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # --- Left: Accuracy vs Model Size (GB) Pareto ---
    def _series(tags: list[str]):
        pts = [p for t in tags if (p := _olmoe_point(olmoe_eval, t)) is not None]
        return sorted(pts, key=lambda p: p["gb"])

    prune_only = _series(["math_easyep_k16", "math_easyep_k24", "math_easyep_k32", "math_easyep_k40", "math_easyep_k48", "full"])
    quant_rtn = _series(["full_q3", "full_q4", "full_q6", "full_q8", "full"])
    prune_rtn3 = _series(["math_easyep_k24_q3", "math_easyep_k32_q3", "math_easyep_k40_q3", "math_easyep_k48_q3", "full_q3"])
    ours_g3 = _series([
        "math_easyep_k24_g3-math-160k_heal-router-200",
        "math_easyep_k32_g3-math-160k_heal-router-200",
        "math_easyep_k40_g3-math-160k_heal-router-200",
        "math_easyep_k48_g3-math-160k_heal-router-200",
        "full_g3-math-160k_heal-router-200",
    ])
    ours_g4 = _series([
        "math_easyep_k32_g4-math-160k_heal-router-200",
        "math_easyep_k40_g4-math-160k_heal-router-200",
        "math_easyep_k48_g4-math-160k_heal-router-200",
        "full_g4-math-160k_heal-router-200",
    ])

    ax1.plot([p["gb"] for p in prune_only], [p["gsm8k"] for p in prune_only], "o--", color="#64748b", lw=1.6, ms=5.5, label="Pruning Only (EASY-EP, bf16)")
    ax1.plot([p["gb"] for p in quant_rtn], [p["gsm8k"] for p in quant_rtn], "s:", color="#f59e0b", lw=1.6, ms=5.5, label="Quantization Only (RTN 3/4/6/8b)")
    ax1.plot([p["gb"] for p in prune_rtn3], [p["gsm8k"] for p in prune_rtn3], "^--", color="#ef4444", lw=1.6, ms=5.5, label="EASY-EP + 3-bit RTN")
    ax1.plot([p["gb"] for p in ours_g3], [p["gsm8k"] for p in ours_g3], "D-", color="#2563eb", lw=2.3, ms=6.5, label="Ours: EASY-EP + 3-bit GPTQ + Heal")
    ax1.plot([p["gb"] for p in ours_g4], [p["gsm8k"] for p in ours_g4], "P-", color="#0d9488", lw=2.0, ms=7.0, label="Ours: EASY-EP + 4-bit GPTQ + Heal")

    # Full baseline reference line
    full_pt = _olmoe_point(olmoe_eval, "full")
    if full_pt:
        ax1.axhline(full_pt["gsm8k"], color="#1e293b", ls="-.", lw=1.0, alpha=0.55)
        ax1.text(14.5, full_pt["gsm8k"] + 1.4, f"Full bf16 ({full_pt['gsm8k']:.1f}%, 13.8 GB)", ha="right", fontsize=8.3, color="#1e293b")

    # Callouts (placed in clear whitespace)
    p48_g3 = _olmoe_point(olmoe_eval, "math_easyep_k48_g3-math-160k_heal-router-200")
    p48_g4 = _olmoe_point(olmoe_eval, "math_easyep_k48_g4-math-160k_heal-router-200")
    p48_q3 = _olmoe_point(olmoe_eval, "math_easyep_k48_q3")
    if p48_g3 and p48_q3:
        ax1.annotate(
            f"k48 + 3b GPTQ+Heal\n2.85 GB (4.9x smaller)\n61.4% (+8.9 vs RTN)",
            xy=(p48_g3["gb"], p48_g3["gsm8k"]),
            xytext=(3.7, 36.5),
            fontsize=8.2,
            fontweight="bold",
            color="#1d4ed8",
            arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"),
        )
    if p48_g4:
        ax1.annotate(
            f"k48 + 4b GPTQ+Heal\n3.46 GB: 63.1%",
            xy=(p48_g4["gb"], p48_g4["gsm8k"]),
            xytext=(2.15, 70.0),
            fontsize=8.2,
            color="#0f766e",
            arrowprops=dict(arrowstyle="->", color="#0d9488", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec="#5eead4"),
        )

    ax1.set_xscale("log")
    ax1.set_xticks([2, 3, 4, 6, 8, 10, 14])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(1.6, 15.2)
    ax1.set_ylim(-2, 79)
    ax1.set_xlabel("Model Size (GB, log scale)")
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_title("OLMoE-1B-7B: Accuracy vs. Memory (13.8 GB -> 1.9 GB)")
    ax1.legend(loc="lower right")

    # --- Right: 2D (k x bit-width) Heatmap for Pipeline (GPTQ + Heal) ---
    ks = [64, 48, 40, 32]
    bits = [("bf16", None), ("6-bit", "g6"), ("4-bit", "g4"), ("3-bit", "g3"), ("2-bit", "g2")]
    mat = np.full((len(ks), len(bits)), np.nan)
    ann = [["" for _ in bits] for _ in ks]

    for i, k in enumerate(ks):
        for j, (_, btag) in enumerate(bits):
            if k == 64:
                if btag is None:
                    tag = "full"
                elif btag == "g6":
                    tag = "full_q6"
                else:
                    tag = f"full_{btag}-math-160k_heal-router-200"
            else:
                if btag is None:
                    tag = f"math_easyep_k{k}_heal-router-200"
                else:
                    tag = f"math_easyep_k{k}_{btag}-math-160k_heal-router-200"
            p = _olmoe_point(olmoe_eval, tag)
            if p is not None:
                mat[i, j] = p["gsm8k"]
                ann[i][j] = f"{p['gsm8k']:.1f}%\n({p['gb']:.1f}G)"
            else:
                ann[i][j] = "—"

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#f1f5f9")
    im = ax2.imshow(mat, cmap=cmap, vmin=0, vmax=67, aspect="auto")
    ax2.grid(False)
    ax2.set_xticks(range(len(bits)), [b[0] for b in bits])
    ax2.set_yticks(range(len(ks)), [f"k={k}\n({100*(64-k)//64}% pruned)" for k in ks])
    for i in range(len(ks)):
        for j in range(len(bits)):
            val = mat[i, j]
            color = "white" if (not np.isnan(val) and val > 46) else "#0f172a"
            ax2.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.3, fontweight="bold" if not np.isnan(val) else "normal", color=color)

    ax2.set_title("2D Grid: Experts Kept (k) x Precision (GPTQ+Heal)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("GSM8K (%)")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"olmoe_2d_frontier.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[viz_cross] wrote olmoe_2d_frontier.{png,pdf}")


def _collect_kl_law(eval30: Path, eval235: Path, eval_olmoe: Path) -> list[dict]:
    """Collect (model, domain, tag, val_kl_after, retention_pct) across all 3 models."""
    rows: list[dict] = []

    def _mean_bench(root: Path, tag: str, benches: list[str]) -> float | None:
        vals = []
        for b in benches:
            j = _load_json(root / tag / f"{b}.summary.json")
            if j is None:
                return None
            vals.append(float(j["pass@1"]))
        return float(np.mean(vals))

    # 1. Qwen3-30B-A3B
    full30 = {
        "math": _mean_bench(eval30, "full", ["aime24", "aime25", "hmmt25"]),
        "science": _mean_bench(eval30, "full", ["gpqa_diamond"]),
        "medical": _mean_bench(eval30, "full", ["medqa_test"]),
    }
    dom_benches_30 = {
        "math": ["aime24", "aime25", "hmmt25"],
        "science": ["gpqa_diamond"],
        "medical": ["medqa_test"],
    }
    for d in sorted(eval30.iterdir()):
        if not d.is_dir():
            continue
        h = _load_json(d / "easyep_heal.json")
        if not h or "val_kl_after" not in h:
            continue
        tag = d.name
        dom = tag.split("_")[0]
        if dom not in dom_benches_30 or full30[dom] is None:
            continue
        acc = _mean_bench(eval30, tag, dom_benches_30[dom])
        if acc is None:
            continue
        rows.append(
            {
                "model": "Qwen3-30B-A3B",
                "tag": tag,
                "kl": float(h["val_kl_after"]),
                "ret": 100.0 * acc / full30[dom],
            }
        )

    # 2. Qwen3-235B-A22B
    full235_math = _mean_bench(eval235, "full", ["aime24", "aime25", "hmmt25"])
    for d in sorted(eval235.iterdir()):
        if not d.is_dir():
            continue
        h = _load_json(d / "easyep_heal.json")
        if not h or "val_kl_after" not in h:
            continue
        acc = _mean_bench(eval235, d.name, ["aime24", "aime25", "hmmt25"])
        if acc is None or full235_math is None:
            continue
        rows.append(
            {
                "model": "Qwen3-235B-A22B",
                "tag": d.name,
                "kl": float(h["val_kl_after"]),
                "ret": 100.0 * acc / full235_math,
            }
        )

    # 3. OLMoE-1B-7B (math GSM8K + medical MedQA)
    full_o_math = _mean_bench(eval_olmoe, "full", ["gsm8k"])
    full_o_med = _mean_bench(eval_olmoe, "full", ["medqa_test"])
    for d in sorted(eval_olmoe.iterdir()):
        if not d.is_dir():
            continue
        h = _load_json(d / "easyep_heal.json")
        if not h or "val_kl_after" not in h:
            continue
        tag = d.name
        if tag.startswith("medical_") and full_o_med:
            acc = _mean_bench(eval_olmoe, tag, ["medqa_test"])
            ref = full_o_med
        elif full_o_math:
            acc = _mean_bench(eval_olmoe, tag, ["gsm8k"])
            ref = full_o_math
        else:
            continue
        if acc is None:
            continue
        rows.append(
            {
                "model": "OLMoE-1B-7B",
                "tag": tag,
                "kl": float(h["val_kl_after"]),
                "ret": 100.0 * acc / ref,
            }
        )

    return rows


def plot_scaling_and_law(eval30: Path, eval235: Path, eval_olmoe: Path, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Left: Qwen3-235B-A22B Stage 3A Math (K*=48, 62.5% pruned) ---
    def _m3(tag: str) -> list[float]:
        bs = ["aime24", "aime25", "hmmt25"]
        vals = [float(_load_json(eval235 / tag / f"{b}.summary.json")["pass@1"]) for b in bs]
        return vals + [float(np.mean(vals))]

    series = [
        ("Full (470 GB)", "full", "#1e293b"),
        ("EASY-EP k48 (185 GB)", "math_easyep_k48", "#3b82f6"),
        ("EASY-EP k48 + Heal", "math_easyep_k48_heal-router-200", "#10b981"),
        ("Gating/Freq k48 (±Heal)", "math_gating_k48_heal-router-200", "#ef4444"),
    ]
    x = np.arange(4)
    w = 0.20
    for i, (lab, tag, col) in enumerate(series):
        vals = _m3(tag)
        offset = (i - 1.5) * w
        bars = ax1.bar(x + offset, vals, w, color=col, label=lab, edgecolor="white", lw=0.5)
        ax1.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.8)

    ax1.set_xticks(x, ["AIME 2024", "AIME 2025", "HMMT 2025", "3-Bench Mean"])
    ax1.set_ylabel("Math Accuracy (pass@1 %)")
    ax1.set_ylim(0, 106)
    ax1.set_title("Qwen3-235B-A22B at 62.5% Pruning (K*=48, ~185 GB)")
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.text(
        0.02,
        0.96,
        "All 4 naive controls score 0.0%:\nGating, Gating+KL, Gating+CE, Freq+KL",
        transform=ax1.transAxes,
        va="top",
        fontsize=8.1,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fecaca"),
    )

    # --- Right: Universal val_kl_after Threshold Law across 3 models ---
    rows = _collect_kl_law(eval30, eval235, eval_olmoe)

    # Shaded regimes
    ax2.axvspan(0.004, 0.07, color="#dcfce7", alpha=0.45, zorder=0)
    ax2.axvspan(0.07, 0.15, color="#fef9c3", alpha=0.50, zorder=0)
    ax2.axvspan(0.15, 6.0, color="#fee2e2", alpha=0.42, zorder=0)
    ax2.axvline(0.07, color="#15803d", ls="--", lw=1.1, alpha=0.75)
    ax2.axvline(0.15, color="#b91c1c", ls="--", lw=1.1, alpha=0.75)

    styles = {
        "OLMoE-1B-7B": ("o", "#2563eb", 54),
        "Qwen3-30B-A3B": ("s", "#ea580c", 56),
        "Qwen3-235B-A22B": ("*", "#7c3aed", 130),
    }
    for mname, (mk, col, sz) in styles.items():
        pts = [r for r in rows if r["model"] == mname]
        if not pts:
            continue
        ax2.scatter(
            [r["kl"] for r in pts],
            [r["ret"] for r in pts],
            marker=mk,
            c=col,
            s=sz,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
            label=f"{mname} (n={len(pts)})",
            zorder=3,
        )

    # Key point annotations
    ax2.annotate("235B EASY-EP k48+Heal\n(0.051 -> 97% ret)", xy=(0.0509, 97.0), xytext=(0.012, 74),
                 fontsize=7.8, color="#5b21b6", arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0))
    ax2.annotate("235B Gating/Freq k48+Heal\n(0.59-0.93 -> 0%)", xy=(0.587, 0.0), xytext=(0.45, 22),
                 fontsize=7.8, color="#991b1b", arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0))

    ax2.text(0.017, 105, "Zone 1: Healthy\n(KL <= 0.07)", ha="center", fontsize=8.5, fontweight="bold", color="#166534")
    ax2.text(0.103, 105, "Edge\n(.07-.15)", ha="center", fontsize=8.0, fontweight="bold", color="#854d0e")
    ax2.text(0.95, 105, "Zone 3: Capacity Cliff\n(KL >= 0.15)", ha="center", fontsize=8.5, fontweight="bold", color="#991b1b")

    ax2.set_xscale("log")
    ax2.set_xlim(0.0045, 5.2)
    ax2.set_ylim(-5, 114)
    ax2.set_xlabel("Post-Heal Validation KL to Full Model (val_kl_after, log scale)")
    ax2.set_ylabel("Accuracy Retention (% of Full Model)")
    ax2.set_title(f"Universal Post-Heal KL Law Across 3 Architectures (n={len(rows)} healed runs)")
    ax2.legend(loc="lower left")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"scaling_q235_and_law.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[viz_cross] wrote scaling_q235_and_law.{{png,pdf}} (n={len(rows)} healed runs)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval30", default="runs/eval")
    ap.add_argument("--eval235", default="runs/q235/eval")
    ap.add_argument("--eval-olmoe", default="runs/olmoe/eval")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_olmoe_2d(Path(args.eval_olmoe), out)
    plot_scaling_and_law(Path(args.eval30), Path(args.eval235), Path(args.eval_olmoe), out)


if __name__ == "__main__":
    main()
