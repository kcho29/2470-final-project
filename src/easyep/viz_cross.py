"""Cross-architecture figures styled to match the lab presentation theme:
clean 4-sided axes, pure white canvas, muted Tableau/Seaborn palette
(#3b75af blue, #ef8636 orange, #519e3e green, #c53932 red, #8d6bb8 purple),
crisp direct value labels, and uncluttered legends.

Generates 6 publication & presentation figures (PNG + PDF):
  1. olmoe_2d_frontier.{png,pdf}     — OLMoE-1B-7B Accuracy vs Memory + 2D (k x bits) Heatmap
  2. scaling_q235_and_law.{png,pdf}  — Qwen3-235B (Math + Medical) & Post-Heal KL vs Retention (Router-Only KL)
  3. frontier_6models_grid.{png,pdf} — 2x3 Accuracy vs Memory Pareto curves across all 6 MoEs
  4. scale_qat_breakthrough.{png,pdf}— Scale-QAT: Degraded Rescues vs. Already-Healthy Regimes
  5. ood_coding_cliff.{png,pdf}      — OOD Coding Cliff vs Shared-Expert Safety Net (HumanEval & MBPP)
  6. router_arch_ab.{png,pdf}        — Router Architecture A/B across all 6 MoEs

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
import matplotlib.ticker as mticker
import numpy as np

# Presentation-matched palette (same Tableau/Seaborn colors as viz_slides.py)
BLUE = "#3b75af"
ORANGE = "#ef8636"
GREEN = "#519e3e"
RED = "#c53932"
PURPLE = "#8d6bb8"
BROWN = "#8c564b"
GRAY = "#7f7f7f"
DARK = "#222222"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "normal",
        "axes.titlepad": 10,
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cccccc",
        "legend.framealpha": 0.95,
        "legend.fontsize": 9.0,
        "savefig.dpi": 240,
        "savefig.facecolor": "white",
    }
)

# Exact bf16 non-expert & routed-expert sizes (GB) matching quant.model_bytes
ARCH_SIZES: dict[str, tuple[float, float, int]] = {
    "olmoe": (0.88, 12.96, 64),
    "q30b": (3.09, 57.97, 128),
    "q235b": (20.0, 450.2, 128),
    "moonlight": (2.841, 29.008, 64),
    "dsv2lite": (2.334, 29.008, 64),
    "mixtral": (3.208, 90.912, 8),
}


def _bf16_gb(arch: str, k: int | None = None) -> float:
    non_exp, exp_gb, n_exp = ARCH_SIZES[arch]
    frac = 1.0 if k is None else (k / n_exp)
    return non_exp + exp_gb * frac


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _mean_bench(root: Path, tag: str, benches: list[str]) -> float | None:
    vals = []
    for b in benches:
        j = _load_json(root / tag / f"{b}.summary.json")
        if j is None:
            return None
        vals.append(float(j["pass@1"]))
    return float(np.mean(vals))


def _tag_gb(root: Path, tag: str, arch: str) -> float:
    q = _load_json(root / tag / "easyep_quant.json")
    if q and q.get("model_gb") is not None:
        return float(q["model_gb"])
    if tag == "full":
        return _bf16_gb(arch, None)
    if "_k" in tag:
        k_str = tag.split("_k")[1].split("_")[0]
        if k_str.isdigit():
            return _bf16_gb(arch, int(k_str))
    return _bf16_gb(arch, None)


def _point(root: Path, tag: str, arch: str, benches: list[str]) -> dict | None:
    acc = _mean_bench(root, tag, benches)
    if acc is None:
        return None
    h = _load_json(root / tag / "easyep_heal.json")
    return {
        "tag": tag,
        "gb": _tag_gb(root, tag, arch),
        "acc": acc,
        "kl_after": float(h["val_kl_after"]) if (h and "val_kl_after" in h) else None,
        "kl_before": float(h["val_kl_before"]) if (h and "val_kl_before" in h) else None,
    }


def _save(fig: plt.Figure, out: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[viz_cross] wrote {stem}.{{png,pdf}}")


def _soft_grid(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="-", alpha=0.18, color="#888888", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: OLMoE-1B-7B 2D Frontier + Heatmap
# ---------------------------------------------------------------------------
def plot_olmoe_2d(olmoe_eval: Path, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.28, 1.0]})

    def _series(tags: list[str]):
        pts = [p for t in tags if (p := _point(olmoe_eval, t, "olmoe", ["gsm8k"])) is not None]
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
    scale_qat = _series([
        "math_easyep_k40_g2-math-160k_heal-router+attn+scales+norms-300",
        "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300",
        "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300",
        "math_easyep_k48_g3-math-160k_heal-router-200",
    ])

    _soft_grid(ax1)
    ax1.plot([p["gb"] for p in prune_only], [p["acc"] for p in prune_only], "o--", color=GRAY, lw=1.6, ms=5.2, label="Pruning Only (bf16)")
    ax1.plot([p["gb"] for p in quant_rtn], [p["acc"] for p in quant_rtn], "s:", color=ORANGE, lw=1.6, ms=5.2, label="Quantization Only (RTN 3–8b)")
    ax1.plot([p["gb"] for p in prune_rtn3], [p["acc"] for p in prune_rtn3], "^--", color=RED, lw=1.6, ms=5.5, label="EASY-EP + Standard 3-Bit")
    ax1.plot([p["gb"] for p in ours_g3], [p["acc"] for p in ours_g3], "D-", color=BLUE, lw=2.1, ms=6.0, label="Our Method (3-Bit GPTQ + Heal)")
    ax1.plot([p["gb"] for p in ours_g4], [p["acc"] for p in ours_g4], "P-", color=GREEN, lw=1.9, ms=6.5, label="Our Method (4-Bit GPTQ + Heal)")
    if scale_qat:
        ax1.plot([p["gb"] for p in scale_qat], [p["acc"] for p in scale_qat], "*-", color=PURPLE, lw=2.2, ms=10.5, zorder=5, label="Scale-QAT / 2-Stage (Ours+)")

    full_pt = _point(olmoe_eval, "full", "olmoe", ["gsm8k"])
    if full_pt:
        ax1.axhline(full_pt["acc"], color=DARK, ls="--", lw=1.1, alpha=0.75)
        ax1.text(14.5, full_pt["acc"] + 1.5, f"Full Model ({full_pt['acc']:.1f}%, 13.8 GB)", ha="right", fontsize=8.8, color=DARK)

    # Clean minimal pointer labels (no heavy colored boxes)
    p32_sq = _point(olmoe_eval, "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300", "olmoe", ["gsm8k"])
    p48_g3 = _point(olmoe_eval, "math_easyep_k48_g3-math-160k_heal-router-200", "olmoe", ["gsm8k"])
    if p32_sq:
        ax1.annotate(
            f"k32 Scale-QAT\n2.22 GB: {p32_sq['acc']:.1f}%",
            xy=(p32_sq["gb"], p32_sq["acc"]),
            xytext=(1.67, 55.5),
            fontsize=8.3,
            color=PURPLE,
            arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.1),
        )
    if p48_g3:
        ax1.annotate(
            f"k48 3-bit GPTQ+Heal\n2.85 GB (4.9x): {p48_g3['acc']:.1f}%",
            xy=(p48_g3["gb"], p48_g3["acc"]),
            xytext=(3.75, 70.5),
            fontsize=8.5,
            color=BLUE,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1),
        )

    ax1.set_xscale("log")
    ax1.set_xticks([2, 3, 4, 6, 8, 10, 14])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlim(1.6, 15.2)
    ax1.set_ylim(-2, 79)
    ax1.set_xlabel("Model Size (GB, log scale)")
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_title("OLMoE-1B-7B: Accuracy vs. Memory (13.8 GB to 1.9 GB)")
    ax1.legend(loc="lower right", fontsize=8.2)

    # --- Right: Clean 2D (k x bit-width) Heatmap ---
    ks = [64, 48, 40, 32]
    bits = [("bf16", None), ("6-bit", "g6"), ("4-bit", "g4"), ("3-bit", "g3"), ("2-bit", "g2")]
    mat = np.full((len(ks), len(bits)), np.nan)
    ann = [["" for _ in bits] for _ in ks]

    for i, k in enumerate(ks):
        for j, (_, btag) in enumerate(bits):
            if k == 64:
                cands = ["full"] if btag is None else (["full_q6"] if btag == "g6" else [
                    f"full_{btag}-math-160k_heal-router-200",
                    f"full_{btag}-math-160k_heal-router+attn+scales+norms-300",
                ])
            else:
                cands = [f"math_easyep_k{k}_heal-router-200"] if btag is None else [
                    f"math_easyep_k{k}_{btag}-math-160k_heal-router-200",
                    f"math_easyep_k{k}_{btag}-math-160k_heal-router+attn+scales+norms-300",
                    f"math_easyep_k{k}_2stage-{btag}_heal-router+attn+scales+norms-300",
                ]
            pts = [p for c in cands if (p := _point(olmoe_eval, c, "olmoe", ["gsm8k"])) is not None]
            if pts:
                best = max(pts, key=lambda p: p["acc"])
                mat[i, j] = best["acc"]
                star = "*" if ("scales" in best["tag"] or "2stage" in best["tag"]) else ""
                ann[i][j] = f"{best['acc']:.1f}%{star}\n({best['gb']:.2f}G)"
            else:
                ann[i][j] = "—"

    cmap = plt.cm.Blues.copy()
    cmap.set_bad("#f5f5f5")
    im = ax2.imshow(mat, cmap=cmap, vmin=0, vmax=72, aspect="auto")
    ax2.set_xticks(range(len(bits)), [b[0] for b in bits])
    ax2.set_yticks(range(len(ks)), [f"k={k}\n({100*(64-k)//64}% pruned)" for k in ks])
    for i in range(len(ks)):
        for j in range(len(bits)):
            val = mat[i, j]
            color = "white" if (not np.isnan(val) and val > 45) else DARK
            ax2.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.4, color=color)

    ax2.set_title("2D Grid: Experts Kept x Precision (* = Scale-QAT)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("GSM8K Accuracy (%)")

    fig.tight_layout()
    _save(fig, out, "olmoe_2d_frontier")


# ---------------------------------------------------------------------------
# Figure 2: Qwen3-235B (Math + Medical) & Post-Heal KL vs. Retention (Router-Only KL)
# ---------------------------------------------------------------------------
Q235_MEDQA_UNHEALED_LENIENT = 87.5  # Audit of Oscar .jsonl: 401/1,273 responses missing leading `\` in `boxed{X}`


def _average_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def _spearman_rho(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    rx = _average_ranks(np.asarray(x, dtype=float))
    ry = _average_ranks(np.asarray(y, dtype=float))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _is_router_only_kl_tag(tag: str, heal_meta: dict) -> bool:
    """Strictly filter to router-only KL-healed runs (no CE, no Scale-QAT/attn/2-stage)."""
    if "heal-router" not in tag:
        return False
    if any(tok in tag for tok in ("heal-ce", "scales", "attn", "2stage")):
        return False
    if heal_meta.get("loss") == "ce":
        return False
    return True


def _collect_kl_law_all6(roots: dict[str, Path], router_only_kl: bool = True) -> list[dict]:
    rows: list[dict] = []

    def _add(model: str, root: Path, tag: str, acc: float | None, ref: float | None):
        if acc is None or ref is None or ref <= 0:
            return
        h = _load_json(root / tag / "easyep_heal.json")
        if not h or "val_kl_after" not in h:
            return
        if router_only_kl and not _is_router_only_kl_tag(tag, h):
            return
        kl = float(h["val_kl_after"])
        if not np.isfinite(kl) or kl <= 0:
            return
        rows.append({"model": model, "tag": tag, "kl": kl, "ret": 100.0 * acc / ref})

    r30 = roots["q30b"]
    dom_b30 = {
        "math": ["aime24", "aime25", "hmmt25"],
        "science": ["gpqa_diamond"],
        "medical": ["medqa_test"],
        "code": ["humaneval", "mbpp"],
    }
    full30 = {d: _mean_bench(r30, "full", bs) for d, bs in dom_b30.items()}
    for d in sorted(r30.iterdir()):
        if d.is_dir() and d.name.split("_")[0] in dom_b30:
            dom = d.name.split("_")[0]
            _add("Qwen3-30B-A3B", r30, d.name, _mean_bench(r30, d.name, dom_b30[dom]), full30[dom])

    r235 = roots["q235b"]
    f235_m = _mean_bench(r235, "full", ["aime24", "aime25", "hmmt25"])
    f235_med = _mean_bench(r235, "full", ["medqa_test"])
    for d in sorted(r235.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("medical_"):
            _add("Qwen3-235B-A22B", r235, d.name, _mean_bench(r235, d.name, ["medqa_test"]), f235_med)
        else:
            _add("Qwen3-235B-A22B", r235, d.name, _mean_bench(r235, d.name, ["aime24", "aime25", "hmmt25"]), f235_m)

    rol = roots["olmoe"]
    fol_m = _mean_bench(rol, "full", ["gsm8k"])
    fol_med = _mean_bench(rol, "full", ["medqa_test"])
    for d in sorted(rol.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("medical_"):
            _add("OLMoE-1B-7B", rol, d.name, _mean_bench(rol, d.name, ["medqa_test"]), fol_med)
        else:
            _add("OLMoE-1B-7B", rol, d.name, _mean_bench(rol, d.name, ["gsm8k"]), fol_m)

    for key, label in [("moonlight", "Moonlight-16B"), ("dsv2lite", "DeepSeek-V2-Lite")]:
        r = roots[key]
        if not r.exists():
            continue
        fm = _mean_bench(r, "full", ["gsm8k"])
        fc = _mean_bench(r, "full", ["humaneval", "mbpp"])
        for d in sorted(r.iterdir()):
            if not d.is_dir():
                continue
            if d.name.startswith("code_"):
                _add(label, r, d.name, _mean_bench(r, d.name, ["humaneval", "mbpp"]), fc)
            else:
                _add(label, r, d.name, _mean_bench(r, d.name, ["gsm8k"]), fm)

    rmx = roots["mixtral"]
    if rmx.exists():
        fmx = _mean_bench(rmx, "full", ["gsm8k"])
        for d in sorted(rmx.iterdir()):
            if d.is_dir():
                _add("Mixtral-8x7B", rmx, d.name, _mean_bench(rmx, d.name, ["gsm8k"]), fmx)

    return rows


def plot_scaling_and_law(roots: dict[str, Path], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.3), gridspec_kw={"width_ratios": [1.14, 1.22]})

    # --- Left: Qwen3-235B-A22B Math + Medical (K*=48, 62.5% pruned) ---
    r235 = roots["q235b"]

    def _vals_235(mtag: str, medtag: str | None) -> list[float]:
        bs = ["aime24", "aime25", "hmmt25"]
        vs = [float((_load_json(r235 / mtag / f"{b}.summary.json") or {"pass@1": 0.0})["pass@1"]) for b in bs]
        mean_m = float(np.mean(vs))
        med_v = np.nan
        if medtag:
            mj = _load_json(r235 / medtag / "medqa_test.summary.json")
            if mj:
                med_v = float(mj["pass@1"])
        return vs + [mean_m, med_v]

    series = [
        ("Full Model (470 GB)", "full", "full", BLUE),
        ("EASY-EP k48 (185 GB)", "math_easyep_k48", "medical_easyep_k48", ORANGE),
        ("EASY-EP k48 + Heal (185 GB)", "math_easyep_k48_heal-router-200", "medical_easyep_k48_heal-router-200", GREEN),
        ("k48 + 3-Bit GPTQ + Heal (49.5 GB)", "math_easyep_k48_g3-math-160k_heal-router-200", None, PURPLE),
        ("Gating/Freq k48 (±Heal)", "math_gating_k48_heal-router-200", None, RED),
    ]
    x = np.arange(5)
    w = 0.162
    for i, (lab, mtag, medtag, col) in enumerate(series):
        vals = _vals_235(mtag, medtag)
        offset = (i - 2.0) * w
        for xi, v in enumerate(vals):
            if np.isnan(v):
                continue
            bx = xi + offset
            # On MedQA unhealed EASY-EP, show solid strict bar (59.0%) + hatched lenient extension (87.5%)
            if xi == 4 and medtag == "medical_easyep_k48":
                ax1.bar(bx, v, w, color=col)
                lenient = Q235_MEDQA_UNHEALED_LENIENT
                ax1.bar(
                    bx,
                    lenient - v,
                    w,
                    bottom=v,
                    facecolor="#fde0c5",
                    edgecolor=col,
                    hatch="///",
                    linewidth=0.9,
                )
                ax1.annotate(
                    f"{lenient:.1f}*\n({v:.1f} strict)",
                    xy=(bx, lenient + 0.4),
                    xytext=(bx, 100.5),
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#b85b14",
                    arrowprops=dict(arrowstyle="-", color="#b85b14", lw=0.9),
                )
            else:
                bar = ax1.bar(bx, v, w, color=col, label=lab if xi == 0 else None)
                ax1.bar_label(bar, fmt="%.1f", padding=2, fontsize=6.8)

    ax1.axvline(3.5, color="#bbbbbb", ls="--", lw=1.0)
    ax1.set_xticks(x, ["AIME24", "AIME25", "HMMT25", "Math\nMean", "MedQA\n(USMLE)"])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 121)
    ax1.set_title("Qwen3-235B-A22B: 62.5% Pruned (185 GB) & 3-Bit GPTQ (49.5 GB)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.4)
    ax1.text(
        0.99,
        -0.145,
        r"*87.5% lenient; 401 missing \ in boxed{}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        color="#555555",
    )

    # --- Right: Post-Heal Validation KL vs. Accuracy Retention (Router-Only KL Healing) ---
    rows = _collect_kl_law_all6(roots, router_only_kl=True)
    _soft_grid(ax2)

    styles = {
        "OLMoE-1B-7B": ("o", BLUE, 44),
        "Qwen3-30B-A3B": ("s", ORANGE, 46),
        "Moonlight-16B": ("^", GREEN, 52),
        "DeepSeek-V2-Lite": ("D", RED, 44),
        "Mixtral-8x7B": ("P", BROWN, 60),
        "Qwen3-235B-A22B": ("*", PURPLE, 145),
    }
    for mname, (mk, col, sz) in styles.items():
        pts = [r for r in rows if r["model"] == mname]
        if not pts:
            continue
        kls = [r["kl"] for r in pts]
        rets = [r["ret"] for r in pts]
        if len(pts) >= 4:
            rho = _spearman_rho(kls, rets)
            lbl = f"{mname} (n={len(pts)}, \u03c1={rho:.2f})"
            print(f"[viz_cross] KL-vs-Retention {mname}: n={len(pts)}, spearman_rho={rho:.4f}")
        else:
            lbl = f"{mname} (n={len(pts)})"
            print(f"[viz_cross] KL-vs-Retention {mname}: n={len(pts)}")
        ax2.scatter(
            kls,
            rets,
            marker=mk,
            c=col,
            s=sz,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.5,
            label=lbl,
            zorder=3,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.0009, 5.5)
    ax2.set_ylim(-5, 110)
    ax2.set_xlabel("Post-Heal Validation KL to Full Model (log scale)")
    ax2.set_ylabel("Accuracy Retention (% of Full Model)")
    ax2.set_title("Post-Heal Validation KL vs. Accuracy Retention (Router-Only KL Healing)")
    ax2.legend(loc="lower left", fontsize=8.2, ncol=1)

    fig.tight_layout()
    _save(fig, out, "scaling_q235_and_law")


# ---------------------------------------------------------------------------
# Figure 3: 2x3 Accuracy vs. Memory Pareto Frontiers Across All 6 Models
# ---------------------------------------------------------------------------
def plot_frontier_6models(roots: dict[str, Path], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4))
    axes = axes.ravel()

    specs = [
        {
            "title": "Qwen3-30B-A3B (128 exp, Math M3)",
            "arch": "q30b",
            "root": roots["q30b"],
            "benches": ["aime24", "aime25", "hmmt25"],
            "ylabel": "Math M3 Accuracy (%)",
            "prune": ["math_easyep_k32", "math_easyep_k48", "math_easyep_k64", "full"],
            "rtn": ["math_easyep_k48_q3", "math_easyep_k64_q3", "full_q3", "full_q4", "full_q8"],
            "ours": ["math_easyep_k48_g3-math-160k_heal-router-200", "math_easyep_k64_g3-math-160k_heal-router-200", "full_g3-math-160k"],
            "sq": [
                "math_easyep_k64_g2-math-160k_heal-router+attn+scales+norms-300",
                "math_easyep_k64_g3-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [7, 10, 15, 30, 60],
        },
        {
            "title": "OLMoE-1B-7B (64 exp, GSM8K)",
            "arch": "olmoe",
            "root": roots["olmoe"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k24", "math_easyep_k32", "math_easyep_k40", "math_easyep_k48", "full"],
            "rtn": ["math_easyep_k32_q3", "math_easyep_k40_q3", "math_easyep_k48_q3", "full_q3", "full_q4"],
            "ours": [
                "math_easyep_k32_g3-math-160k_heal-router-200",
                "math_easyep_k40_g3-math-160k_heal-router-200",
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "math_easyep_k48_g4-math-160k_heal-router-200",
            ],
            "sq": [
                "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300",
                "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300",
            ],
            "xticks": [2, 3, 5, 8, 14],
        },
        {
            "title": "Moonlight-16B (DS-V3 · 2 shared, GSM8K)",
            "arch": "moonlight",
            "root": roots["moonlight"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k32", "math_easyep_k48", "full"],
            "rtn": ["math_easyep_k32_q3", "math_easyep_k48_q3", "full_q3"],
            "ours": [
                "math_easyep_k32_g3-math-160k_heal-router-200",
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "full_g3-math-160k_heal-router-200",
            ],
            "sq": [
                "math_easyep_k48_g2-math-160k_heal-router+attn+scales+norms-250",
                "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [5, 7, 10, 18, 32],
        },
        {
            "title": "DeepSeek-V2-Lite (DS-V2 · 2 shared, GSM8K)",
            "arch": "dsv2lite",
            "root": roots["dsv2lite"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k32", "math_easyep_k48", "full"],
            "rtn": ["math_easyep_k32_q3", "math_easyep_k48_q3", "full_q3"],
            "ours": [
                "math_easyep_k32_g3-math-160k_heal-router-200",
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "full_g3-math-160k_heal-router-200",
            ],
            "sq": [
                "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250",
                "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [5, 7, 10, 18, 32],
        },
        {
            "title": "Mixtral-8x7B (8 exp, top-2, GSM8K)",
            "arch": "mixtral",
            "root": roots["mixtral"],
            "benches": ["gsm8k"],
            "ylabel": "GSM8K Accuracy (%)",
            "prune": ["math_easyep_k4", "math_easyep_k6", "full"],
            "rtn": ["math_easyep_k6_q3", "full_q3"],
            "ours": ["math_easyep_k6_g3-math-160k_heal-router-200", "full_g3-math-160k_heal-router-200"],
            "sq": [
                "math_easyep_k4_g3-math-160k_heal-router+attn+scales+norms-250",
                "math_easyep_k6_g2-math-160k_heal-router+attn+scales+norms-250",
                "full_g2-math-160k_heal-router+attn+scales+norms-250",
            ],
            "xticks": [12, 16, 25, 50, 95],
        },
        {
            "title": "Qwen3-235B-A22B (94L x 128, Math & MedQA)",
            "arch": "q235b",
            "root": roots["q235b"],
            "benches": ["aime24", "aime25", "hmmt25"],
            "ylabel": "Accuracy (%)",
            "prune": ["math_easyep_k48", "full"],
            "rtn": [],
            "ours": [
                "math_easyep_k48_g3-math-160k_heal-router-200",
                "math_easyep_k48_heal-router-200",
            ],
            "sq": [],
            "xticks": [50, 100, 185, 300, 470],
        },
    ]

    for idx, (ax, sp) in enumerate(zip(axes, specs)):
        _soft_grid(ax)

        def _s(tags):
            pts = [p for t in tags if (p := _point(sp["root"], t, sp["arch"], sp["benches"])) is not None]
            return sorted(pts, key=lambda p: p["gb"])

        pr, rt, ou, sq = _s(sp["prune"]), _s(sp["rtn"]), _s(sp["ours"]), _s(sp["sq"])

        if pr:
            ax.plot([p["gb"] for p in pr], [p["acc"] for p in pr], "o--", color=GRAY, lw=1.6, ms=5.5, label="Pruning Only (bf16)")
        if rt:
            ax.plot([p["gb"] for p in rt], [p["acc"] for p in rt], "^--", color=ORANGE, lw=1.6, ms=6.0, label="EASY-EP + Standard 3-Bit")
        if ou:
            ou_lbl = "EASY-EP + Router Heal" if sp["arch"] == "q235b" else "Our Method (GPTQ + Heal)"
            ax.plot([p["gb"] for p in ou], [p["acc"] for p in ou], "D-", color=GREEN, lw=2.2, ms=6.2, label=ou_lbl)
        if sq:
            ax.scatter([p["gb"] for p in sq], [p["acc"] for p in sq], marker="*", color=PURPLE, s=140, zorder=5, edgecolors="white", lw=0.4, label="Scale-QAT / 2-Stage")

        if sp["arch"] == "q235b":
            med_full = _point(sp["root"], "full", "q235b", ["medqa_test"])
            med_pr = _point(sp["root"], "medical_easyep_k48", "q235b", ["medqa_test"])
            med_hl = _point(sp["root"], "medical_easyep_k48_heal-router-200", "q235b", ["medqa_test"])
            if med_full and med_pr and med_hl:
                lenient = Q235_MEDQA_UNHEALED_LENIENT
                ax.plot(
                    [med_pr["gb"], med_full["gb"]],
                    [lenient, med_full["acc"]],
                    "s:",
                    color=BLUE,
                    lw=1.5,
                    ms=5.5,
                    label="MedQA (Lenient -> Full)",
                )
                ax.plot([med_pr["gb"], med_pr["gb"]], [med_pr["acc"], lenient], ":", color=BLUE, lw=1.1, alpha=0.75)
                ax.scatter([med_pr["gb"]], [med_pr["acc"]], marker="s", facecolors="white", edgecolors=BLUE, s=34, linewidths=1.3, zorder=5)
                ax.scatter([med_hl["gb"]], [med_hl["acc"]], marker="D", color=GREEN, s=62, zorder=6)
                ax.text(med_hl["gb"] * 1.05, med_hl["acc"] + 2.5, f"MedQA + Heal: {med_hl['acc']:.1f}%", fontsize=8.2, color=GREEN)
                ax.text(
                    med_pr["gb"] * 1.06,
                    med_pr["acc"] - 4.0,
                    f"Unhealed MedQA: {lenient:.1f}% lenient\n({med_pr['acc']:.1f}% strict, boxed{{}} fmt)",
                    fontsize=7.6,
                    color=BLUE,
                    va="center",
                )
            gat = _point(sp["root"], "math_gating_k48_heal-router-200", "q235b", sp["benches"])
            if gat:
                ax.scatter([gat["gb"]], [gat["acc"]], marker="X", color=RED, s=85, zorder=6, label="Gating/Freq (±Heal): 0%")

        full_pt = _point(sp["root"], "full", sp["arch"], sp["benches"])
        if full_pt:
            ax.axhline(full_pt["acc"], color=DARK, ls="--", lw=1.0, alpha=0.6)
            ax.text(full_pt["gb"] * 0.99, full_pt["acc"] + 2.2, f"Full {full_pt['acc']:.1f}%", ha="right", fontsize=8.3, color=DARK)

        ax.set_xscale("log")
        ax.set_xticks(sp["xticks"])
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(-4, 104)
        ax.set_xlabel("Model Size (GB, log scale)")
        ax.set_ylabel(sp["ylabel"])
        ax.set_title(sp["title"], fontsize=11.0)
        if idx in (0, 5):
            ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Accuracy vs. Model Size Across 6 MoE Architectures (5 Labs, 7B to 235B)", fontsize=13.2, y=1.01)
    fig.tight_layout()
    _save(fig, out, "frontier_6models_grid")


# ---------------------------------------------------------------------------
# Figure 4: Scale-QAT — Degraded Rescues vs. Already-Healthy Regimes
# ---------------------------------------------------------------------------
def plot_scale_qat_breakthrough(roots: dict[str, Path], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.4, 5.15),
        sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )

    def _bar_val_label(ax: plt.Axes, x_pos: float, val: float) -> None:
        if val >= 14.0:
            ax.text(x_pos, val - 2.0, f"{val:.1f}", ha="center", va="top", fontsize=8.5, color="white", fontweight="bold")
        else:
            ax.text(x_pos, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, color=DARK)

    # --- Left panel: Degraded Regimes (Statistically Significant Rescues, p <= 0.0001) ---
    degraded_specs = [
        (
            "OLMoE k32 3b",
            "GSM8K",
            "olmoe",
            ["gsm8k"],
            "math_easyep_k32_q3",
            "math_easyep_k32_g3-math-160k_heal-router-200",
            "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300",
            "p < 0.0001",
            False,
        ),
        (
            "OLMoE k40 3b*",
            "GSM8K",
            "olmoe",
            ["gsm8k"],
            "math_easyep_k40_q3",
            "math_easyep_k40_g3-math-160k_heal-router-200",
            "math_easyep_k40_2stage-g3_heal-router+attn+scales+norms-300",
            "p = 0.0001",
            True,
        ),
        (
            "DSV2-Lite k32 3b",
            "GSM8K",
            "dsv2lite",
            ["gsm8k"],
            "math_easyep_k32_q3",
            "math_easyep_k32_g3-math-160k_heal-router-200",
            "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250",
            "p < 0.0001",
            False,
        ),
    ]

    w1 = 0.25
    x1 = np.arange(len(degraded_specs))
    labels1 = []
    for i, (title, bname, arch, bs, t_rtn, t_rh, t_sq, p_txt, _) in enumerate(degraded_specs):
        r = roots[arch]
        v_rtn = _mean_bench(r, t_rtn, bs)
        v_rh = _mean_bench(r, t_rh, bs)
        v_sq = _mean_bench(r, t_sq, bs)
        v_full = _mean_bench(r, "full", bs)
        gb = _tag_gb(r, t_sq, arch)
        labels1.append(f"{title}\n{bname} ({gb:.2f}G)")

        if v_rtn is not None:
            ax1.bar(i - w1, v_rtn, w1, color=ORANGE, label="Matched 3-Bit RTN" if i == 0 else None)
            _bar_val_label(ax1, i - w1, v_rtn)
        if v_rh is not None:
            ax1.bar(i, v_rh, w1, color=BLUE, label="Domain GPTQ + Router Heal" if i == 0 else None)
            _bar_val_label(ax1, i, v_rh)
        if v_sq is not None:
            ax1.bar(i + w1, v_sq, w1, color=GREEN, label="Domain GPTQ + Scale-QAT (0 extra bytes)" if i == 0 else None)
            _bar_val_label(ax1, i + w1, v_sq)
        if v_full is not None:
            ax1.hlines(v_full, i - 1.55 * w1, i + 1.55 * w1, colors=DARK, linestyles="--", lw=1.1, label="Full Model (bf16)" if i == 0 else None)
            ax1.text(i, v_full + 1.5, f"Full {v_full:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#444444")
        if v_rh is not None and v_sq is not None:
            delta = v_sq - v_rh
            y_ann = (v_full if v_full is not None else v_sq) + 8.5
            ax1.text(
                i,
                y_ann,
                f"{delta:+.1f} pts\n({p_txt})",
                ha="center",
                va="bottom",
                fontsize=8.6,
                color="#2b6e29",
                fontweight="bold",
            )

    _soft_grid(ax1)
    ax1.set_xticks(x1, labels1, fontsize=9.1)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Degraded Regimes: Scale-QAT Rescues")
    ax1.text(
        0.01,
        -0.145,
        "*OLMoE k40 uses 2-Stage Scale-QAT; p-values from paired bootstrap sign-flip test (n=10,000).",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        color="#555555",
    )

    # --- Right panel: Already-Healthy Regimes (Slight Non-Significant Regression) ---
    healthy_specs = [
        (
            "Qwen3-30B k48 3b",
            "Math M3",
            "q30b",
            ["aime24", "aime25", "hmmt25"],
            "math_easyep_k48_g3-math-160k_heal-router-200",
            "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-250",
            None,
        ),
        (
            "OLMoE k48 3b",
            "GSM8K",
            "olmoe",
            ["gsm8k"],
            "math_easyep_k48_g3-math-160k_heal-router-200",
            "math_easyep_k48_g3-math-160k_heal-router+attn+scales+norms-300",
            "p = 0.32",
        ),
        (
            "Mixtral k6 3b",
            "GSM8K",
            "mixtral",
            ["gsm8k"],
            "math_easyep_k6_g3-math-160k_heal-router-200",
            "math_easyep_k6_g3-math-160k_heal-router+attn+scales+norms-250",
            "p = 0.37",
        ),
        (
            "Moonlight k32 3b",
            "GSM8K",
            "moonlight",
            ["gsm8k"],
            "math_easyep_k32_g3-math-160k_heal-router-200",
            "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250",
            "p = 0.26",
        ),
    ]

    w2 = 0.32
    x2 = np.arange(len(healthy_specs))
    labels2 = []
    for i, (title, bname, arch, bs, t_rh, t_sq, p_txt) in enumerate(healthy_specs):
        r = roots[arch]
        v_rh = _mean_bench(r, t_rh, bs)
        v_sq = _mean_bench(r, t_sq, bs)
        v_full = _mean_bench(r, "full", bs)
        gb = _tag_gb(r, t_sq, arch)
        labels2.append(f"{title}\n{bname} ({gb:.2f}G)")

        if v_rh is not None:
            ax2.bar(i - w2 / 2, v_rh, w2, color=BLUE)
            _bar_val_label(ax2, i - w2 / 2, v_rh)
        if v_sq is not None:
            ax2.bar(i + w2 / 2, v_sq, w2, color=GREEN)
            _bar_val_label(ax2, i + w2 / 2, v_sq)
        if v_full is not None:
            ax2.hlines(v_full, i - 1.15 * w2, i + 1.15 * w2, colors=DARK, linestyles="--", lw=1.1)
            ax2.text(i, v_full + 1.5, f"Full {v_full:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#444444")
        if v_rh is not None and v_sq is not None:
            delta = v_sq - v_rh
            y_ann = (v_full if v_full is not None else max(v_rh, v_sq)) + 8.5
            ann_txt = f"{delta:+.1f} pts\n({p_txt})" if p_txt else f"{delta:+.1f} pts"
            ax2.text(
                i,
                y_ann,
                ann_txt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=RED,
            )

    _soft_grid(ax2)
    ax2.set_xticks(x2, labels2, fontsize=9.1)
    ax2.set_title("Already-Healthy Regimes: Slight Regression")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.suptitle("Scale-QAT Rescues Degraded Configs but Slightly Regresses on Already-Healthy Ones", fontsize=12.8, y=1.01)
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, fontsize=8.8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
    _save(fig, out, "scale_qat_breakthrough")


# ---------------------------------------------------------------------------
# Figure 5: OOD Coding Cliff vs. Shared-Expert Safety Net (HumanEval & MBPP)
# ---------------------------------------------------------------------------
def plot_ood_coding_cliff(roots: dict[str, Path], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), sharey=True)

    panels = [
        (
            "Qwen3-30B (0 Shared Experts)",
            roots["q30b"],
            [
                ("Full\n(61.1G)", "full"),
                ("OOD Math\nk64 (32G)", "math_easyep_k64"),
                ("OOD Mix\nk64 (32G)", "mix_easyep_k64"),
                ("OOD Math\n3b (8.8G)", "math_easyep_k64_g3-math-160k_heal-router-200"),
                ("In-Dom Code\n3b (8.8G)", "code_easyep_k64_g3-code-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
        (
            "Moonlight-16B (2 Shared, Sigmoid)",
            roots["moonlight"],
            [
                ("Full\n(31.9G)", "full"),
                ("OOD Math\nk32 (17G)", "math_easyep_k32"),
                ("OOD Math\n3b (7.1G)", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("In-Dom Code\nk48 (25G)", "code_easyep_k48"),
                ("In-Dom Code\n3b (7.1G)", "code_easyep_k48_g3-code-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
        (
            "DeepSeek-V2-Lite (2 Shared, Softmax)",
            roots["dsv2lite"],
            [
                ("Full\n(31.3G)", "full"),
                ("OOD Math\nk32 (17G)", "math_easyep_k32"),
                ("OOD Math\n3b (6.6G)", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("In-Dom Code\n3b Heal (6.6G)", "code_easyep_k48_g3-code-160k_heal-router-200"),
                ("In-Dom Code\n3b SQ (6.6G)", "code_easyep_k48_g3-code-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
    ]

    for idx, (ax, (title, root, bars)) in enumerate(zip(axes, panels)):
        x = np.arange(len(bars))
        w = 0.36
        he_vals = [_mean_bench(root, t, ["humaneval"]) or 0.0 for _, t in bars]
        mb_vals = [_mean_bench(root, t, ["mbpp"]) or 0.0 for _, t in bars]

        b1 = ax.bar(x - w / 2, he_vals, w, color=BLUE, label="HumanEval" if idx == 0 else None)
        b2 = ax.bar(x + w / 2, mb_vals, w, color=ORANGE, label="MBPP" if idx == 0 else None)
        ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=7.6)
        ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=7.6)

        ax.set_xticks(x, [lbl for lbl, _ in bars], fontsize=8.2)
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=11.0)
        if idx == 0:
            ax.set_ylabel("Code Execution Pass@1 (%)")
            ax.legend(loc="upper center", fontsize=8.8)

    fig.suptitle("Coding Performance: Out-of-Domain Math Compression vs. In-Domain Code Compression", fontsize=12.6, y=1.02)
    fig.tight_layout()
    _save(fig, out, "ood_coding_cliff")


# ---------------------------------------------------------------------------
# Figure 6: Router Architecture A/B Across All 6 Models
# ---------------------------------------------------------------------------
def plot_router_arch_ab(roots: dict[str, Path], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.4, 5.0))

    models = [
        (
            "Moonlight-16B\nSigmoid + 2 Shared\n(50% pruned)",
            roots["moonlight"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k32",
                "EASY-EP + Heal": "math_easyep_k32_heal-router-200",
                "Gating": "math_gating_k32",
                "Gating + Heal": "math_gating_k32_heal-router-200",
                "Random + Heal": "math_random_k32_heal-router-200",
            },
        ),
        (
            "DeepSeek-V2-Lite\nSoftmax + 2 Shared\n(50% pruned)",
            roots["dsv2lite"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k32",
                "EASY-EP + Heal": "math_easyep_k32_heal-router-200",
                "Gating": "math_gating_k32",
                "Gating + Heal": "math_gating_k32_heal-router-200",
                "Random + Heal": "math_random_k32_heal-router-200",
            },
        ),
        (
            "OLMoE-1B-7B\nSoftmax, No Shared\n(50% pruned)",
            roots["olmoe"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k32",
                "EASY-EP + Heal": "math_easyep_k32_heal-router-200",
                "Gating": "math_gating_k32",
                "Gating + Heal": "math_gating_k32_heal-router-200",
                "Random + Heal": "math_random_k32_heal-router-200",
            },
        ),
        (
            "Qwen3-30B-A3B\nSoftmax, No Shared\n(50% pruned)",
            roots["q30b"],
            ["aime24", "aime25", "hmmt25"],
            {
                "EASY-EP": "math_easyep_k64",
                "EASY-EP + Heal": "math_easyep_k64_heal-router-200",
                "Gating": "math_gating_k64",
                "Gating + Heal": "math_gating_k64_heal-router-200",
                "Random + Heal": "math_random_k64_heal-router-200",
            },
        ),
        (
            "Mixtral-8x7B\nCoarse Top-2\n(50% pruned)",
            roots["mixtral"],
            ["gsm8k"],
            {
                "EASY-EP": "math_easyep_k4",
                "EASY-EP + Heal": "math_easyep_k4_heal-router-200",
                "Gating": "math_gating_k4",
                "Gating + Heal": "math_gating_k4_heal-router-200",
                "Random + Heal": None,
            },
        ),
        (
            "Qwen3-235B-A22B\n94L x 128 Experts\n(62.5% pruned)",
            roots["q235b"],
            ["aime24", "aime25", "hmmt25"],
            {
                "EASY-EP": "math_easyep_k48",
                "EASY-EP + Heal": "math_easyep_k48_heal-router-200",
                "Gating": "math_gating_k48",
                "Gating + Heal": "math_gating_k48_heal-router-200",
                "Random + Heal": None,
            },
        ),
    ]

    methods = [
        ("EASY-EP", BLUE),
        ("EASY-EP + Heal", GREEN),
        ("Gating", ORANGE),
        ("Gating + Heal", RED),
        ("Random + Heal", PURPLE),
    ]
    x = np.arange(len(models))
    w = 0.16

    for mi, (mname, col) in enumerate(methods):
        vals, valid_x = [], []
        for xi, (_, root, benches, tmap) in enumerate(models):
            tag = tmap.get(mname)
            full_v = _mean_bench(root, "full", benches)
            if tag is None or full_v is None or full_v <= 0:
                continue
            v = _mean_bench(root, tag, benches)
            if v is None:
                continue
            valid_x.append(xi + (mi - 2.0) * w)
            vals.append(100.0 * v / full_v)
        bars = ax.bar(valid_x, vals, w, color=col, label=mname)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=7.6)

    ax.axhline(100.0, color=DARK, ls="--", lw=1.1, alpha=0.75)
    ax.text(len(models) - 0.55, 102.0, "Full Model (100%)", ha="right", fontsize=8.8, color=DARK)
    ax.set_xticks(x, [m[0] for m in models], fontsize=8.8)
    ax.set_ylabel("Accuracy Retention (% of Full Model)")
    ax.set_ylim(0, 120)
    ax.set_title("Pruning Tolerance and Router-Healing Recovery Across 6 MoE Architectures")
    ax.legend(loc="upper center", ncol=5, fontsize=8.8)
    fig.tight_layout()
    _save(fig, out, "router_arch_ab")


# ---------------------------------------------------------------------------
# Figure 7: Small & Edge MoE Compression Summary + Consumer-GPU VRAM Budget
# ---------------------------------------------------------------------------
def plot_small_models_summary(roots: dict[str, Path], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    # --- Left: Grouped GSM8K Accuracy + Exact Weight Size across 3 Small MoEs ---
    groups = [
        (
            "OLMoE-1B-7B\n(64 exp, 0 shared\n13.8 GB full)",
            "olmoe",
            roots["olmoe"],
            [
                ("Full bf16", "full"),
                ("Full + 3-Bit GPTQ+Heal", "full_g3-math-160k_heal-router-200"),
                ("k48 + 3-Bit RTN", "math_easyep_k48_q3"),
                ("k48 + 3-Bit GPTQ+Heal", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("k32 + 3-Bit Best*", "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-300"),
            ],
        ),
        (
            "DeepSeek-V2-Lite\n(64 exp, 2 shared\n31.3 GB full)",
            "dsv2lite",
            roots["dsv2lite"],
            [
                ("Full bf16", "full"),
                ("Full + 3-Bit GPTQ+Heal", "full_g3-math-160k_heal-router-200"),
                ("k48 + 3-Bit RTN", "math_easyep_k48_q3"),
                ("k48 + 3-Bit GPTQ+Heal", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("k32 + 3-Bit Best*", "math_easyep_k32_g3-math-160k_heal-router+attn+scales+norms-250"),
            ],
        ),
        (
            "Moonlight-16B\n(64 exp, 2 shared\n31.9 GB full)",
            "moonlight",
            roots["moonlight"],
            [
                ("Full bf16", "full"),
                ("Full + 3-Bit GPTQ+Heal", "full_g3-math-160k_heal-router-200"),
                ("k48 + 3-Bit RTN", "math_easyep_k48_q3"),
                ("k48 + 3-Bit GPTQ+Heal", "math_easyep_k48_g3-math-160k_heal-router-200"),
                ("k32 + 3-Bit Best*", "math_easyep_k32_g3-math-160k_heal-router-200"),
            ],
        ),
    ]

    bar_labels = [
        ("Full bf16", BLUE),
        ("Full + 3b GPTQ+Heal (Quant Only)", "#6aa3d5"),
        ("k48 + 3b Standard RTN", ORANGE),
        ("k48 + 3b GPTQ+Heal (25% Pruned)", GREEN),
        ("k32 + 3b Best* (50% Pruned)", PURPLE),
    ]
    x = np.arange(len(groups))
    w = 0.165

    for bi, (blab, col) in enumerate(bar_labels):
        vals, gbs, xpos = [], [], []
        for gi, (_, arch, root, cfgs) in enumerate(groups):
            tag = cfgs[bi][1]
            pt = _point(root, tag, arch, ["gsm8k"])
            if pt is None:
                continue
            xpos.append(gi + (bi - 2.0) * w)
            vals.append(pt["acc"])
            gbs.append(pt["gb"])
        bars = ax1.bar(xpos, vals, w, color=col, label=blab)
        for rect, v, gb in zip(bars, vals, gbs):
            gstr = f"{gb:.1f}G" if gb >= 10 else f"{gb:.2f}G"
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}\n{gstr}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=DARK,
            )

    ax1.set_xticks(x, [g[0] for g in groups], fontsize=9.2)
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Small MoE Compression: Accuracy & Weight Footprint")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.9)
    ax1.text(
        0.01,
        -0.19,
        "*k32 3-bit uses Scale-QAT on OLMoE (2.22G) & DSV2-Lite (5.17G) and router-only heal on Moonlight (5.67G).",
        transform=ax1.transAxes,
        fontsize=7.6,
        color="#555555",
    )

    # --- Right: Consumer-GPU Runtime VRAM Budget (Weights + 1 Seq KV + 1.5 GB Overhead) ---
    # Exact bf16 KV sizes computed from HF config.json:
    # OLMoE: 128 KiB/tok @ 4K = 0.50 GB; Moonlight/DSV2 (MLA): 30.4 KiB/tok @ 4K = 0.12 GB;
    # Qwen3-30B: 96 KiB/tok @ 16K = 1.50 GB; Mixtral: 128 KiB/tok @ 4K = 0.50 GB.
    vram_rows = [
        ("OLMoE k48_g3+heal\n(61.4% GSM8K)", 2.85, 0.50, 1.50, "4K"),
        ("Moonlight k32_g3+heal\n(79.2% GSM8K)", 5.67, 0.12, 1.50, "4K"),
        ("DSV2-Lite k48_g3+heal\n(61.5% GSM8K)", 6.58, 0.12, 1.50, "4K"),
        ("Qwen3-30B k48_g3+heal\n(61.4% Math M3)", 7.36, 1.50, 1.50, "16K"),
        ("Qwen3-30B k64_g3+heal\n(64.6% Math M3)", 8.80, 1.50, 1.50, "16K"),
        ("Mixtral k6_g3+heal\n(74.1% GSM8K)", 16.52, 0.50, 1.50, "4K"),
    ]
    y = np.arange(len(vram_rows))
    wts = np.array([r[1] for r in vram_rows])
    kvs = np.array([r[2] for r in vram_rows])
    ovh = np.array([r[3] for r in vram_rows])
    tot = wts + kvs + ovh

    ax2.barh(y, wts, height=0.58, color=BLUE, label="Compressed Weights (3-bit)")
    ax2.barh(y, kvs, left=wts, height=0.58, color=ORANGE, label="1 Seq KV Cache (bf16)")
    ax2.barh(y, ovh, left=wts + kvs, height=0.58, color="#cbd5e1", label="CUDA / Activation (~1.5 GB)")

    for yi, t, ctx in zip(y, tot, [r[4] for r in vram_rows]):
        ax2.text(t + 0.35, yi, f"{t:.1f} GB ({ctx})", va="center", ha="left", fontsize=8.3, color=DARK)

    for tier, col in [(8, GREEN), (12, "#2b6cb0"), (16, ORANGE), (24, RED)]:
        ax2.axvline(tier, color=col, ls="--", lw=1.0, alpha=0.7)
        ax2.text(tier + 0.2, -0.58, f"{tier}G", ha="left", va="center", fontsize=7.9, color=col)

    ax2.set_yticks(y, [r[0] for r in vram_rows], fontsize=8.5)
    ax2.set_ylim(len(vram_rows) - 0.35, -0.95)
    ax2.set_xlim(0, 26.2)
    ax2.set_xlabel("Estimated Single-GPU Runtime VRAM (GB)")
    ax2.set_title("Runtime VRAM Fit: Weights + KV Cache + Overhead")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=8.0)

    fig.tight_layout()
    _save(fig, out, "small_models_compression")


# Blended headline: per model, each domain is scored with its own specialist (same experts kept by EASY-EP and
# ours); domains weigh equally and benchmarks weigh equally within a domain. Only benchmarks that exist for all
# three configs are used. "tok" is the GPTQ calibration-token tag; Qwen medical uses the 57k run because it was
# built from the same 25 demos as pruning (the 160k run used 100 demos).
MAIN_SPECS: list[tuple[str, str, list[tuple[str, int, str, list[str]]]]] = [
    ("Qwen3-30B", "q30b", [
        ("math", 64, "160k", ["aime24", "aime25", "hmmt25"]),
        ("science", 64, "160k", ["gpqa_diamond"]),
        ("medical", 64, "57k", ["medqa_test"]),
        ("code", 64, "160k", ["humaneval", "mbpp"]),
    ]),
    ("OLMoE-1B-7B", "olmoe", [("math", 48, "160k", ["gsm8k", "math500"])]),
    ("Moonlight-16B", "moonlight", [
        ("math", 48, "160k", ["gsm8k", "math500"]),
        ("code", 48, "160k", ["humaneval", "mbpp"]),
    ]),
    ("DeepSeek-V2-Lite", "dsv2lite", [
        ("math", 48, "160k", ["gsm8k", "math500"]),
        ("code", 48, "160k", ["humaneval", "mbpp"]),
    ]),
    ("Mixtral-8x7B", "mixtral", [("math", 6, "160k", ["gsm8k", "math500"])]),
]
MAIN_SERIES = [("Full model", BLUE), ("EASY-EP (pruning only)", ORANGE), ("Our method (prune + 3-bit + router fix)", GREEN)]
DOMAIN_SHORT = {"math": "math", "science": "science", "medical": "medicine", "code": "code"}
Q235_NOTE = ("Qwen3-235B: competition math (AIME 2024/2025 + HMMT 2025) with 62.5% of experts pruned (k=48). "
             "3-bit Domain GPTQ + router fix shrinks weights 9.5x (470 GB -> 49.5 GB) at 71.1% vs. 73.3% full.")
BLEND_NOTE = ("Blended accuracy = average over each model's tested domains (equal weight per domain; benchmarks averaged "
              "within a domain), each domain scored with its own specialist.\nMath: AIME 2024/2025 + HMMT 2025 "
              "(Qwen3-30B) or GSM8K + MATH-500. Science: GPQA-Diamond. Medicine: MedQA. Code: HumanEval + MBPP.")


def _main_tag(which: int, dom: str, k: int, tok: str) -> str:
    return ["full", f"{dom}_easyep_k{k}", f"{dom}_easyep_k{k}_g3-{dom}-{tok}_heal-router-200"][which]


def _blended_rows(roots: dict[str, Path]) -> list[dict]:
    rows = []
    for name, arch, spec in MAIN_SPECS:
        accs, gbs, ok = [], [], True
        for which in range(3):
            dom_scores = [_mean_bench(roots[arch], _main_tag(which, d, k, t), b) for d, k, t, b in spec]
            if any(v is None for v in dom_scores):
                ok = False
                break
            accs.append(float(np.mean(dom_scores)))
            d, k, t, _ = spec[0]
            gbs.append(_tag_gb(roots[arch], _main_tag(which, d, k, t), arch))
        if not ok:
            print(f"[viz_cross] main_comparison: skipping {arch} (missing summaries)")
            continue
        doms = [DOMAIN_SHORT[d] for d, *_ in spec]
        dom_lbl = " + ".join(doms) if len(doms) <= 2 else ", ".join(doms[:2]) + ",\n" + ", ".join(doms[2:])
        rows.append({"name": name, "domains": dom_lbl, "acc": accs, "gb": gbs, "partial": False})
    q = _q235_row(roots)
    if q is not None:
        rows.append(q)
    return rows


def _q235_row(roots: dict[str, Path]) -> dict | None:
    """Qwen3-235B competition math at k=48 (62.5% pruned): full (470 GB) vs EASY-EP (189 GB) vs
    full 3-stage pipeline (k48 + 3-bit Domain GPTQ + router heal, 49.5 GB)."""
    root = roots.get("q235b")
    if root is None:
        return None
    math_b = ["aime24", "aime25", "hmmt25"]
    g3_tag = "math_easyep_k48_g3-math-160k_heal-router-200"
    has_g3 = _mean_bench(root, g3_tag, math_b) is not None
    ours_tag = g3_tag if has_g3 else "math_easyep_k48_heal-router-200"
    tags = ["full", "math_easyep_k48", ours_tag]
    accs = [_mean_bench(root, t, math_b) for t in tags]
    if any(v is None for v in accs):
        print("[viz_cross] main_comparison: skipping q235b (missing summaries)")
        return None
    gbs = [_tag_gb(root, t, "q235b") for t in tags]
    return {"name": "Qwen3-235B", "domains": "math", "acc": accs, "gb": gbs, "partial": not has_g3}


def plot_main_comparison(roots: dict[str, Path], out: Path) -> None:
    """Headline bars: full vs. EASY-EP vs. ours, blended accuracy (left) and size (right), 5 models."""
    data = _blended_rows(roots)
    if not data:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 6.2))
    x = np.arange(len(data))
    w = 0.26
    for si, (name, color) in enumerate(MAIN_SERIES):
        off = (si - 1) * w
        b1 = ax1.bar(x + off, [r["acc"][si] / r["acc"][0] * 100 for r in data], w, color=color, label=name, zorder=3)
        b2 = ax2.bar(x + off, [r["gb"][si] / r["gb"][0] * 100 for r in data], w, color=color, label=name, zorder=3)
        if si == 2:
            for bar, r in [*zip(b1, data), *zip(b2, data)]:
                if r["partial"]:
                    bar.set_facecolor("white"); bar.set_edgecolor(color); bar.set_hatch("///"); bar.set_linewidth(1.5)
        for bar, r in zip(b1, data):
            ax1.text(bar.get_x() + w / 2, bar.get_height() + 1.2, f"{r['acc'][si]:.1f}",
                     ha="center", va="bottom", fontsize=7.4, color=DARK)
        for bar, r in zip(b2, data):
            ax2.text(bar.get_x() + w / 2, bar.get_height() + 1.2, f"{r['gb'][si]:.0f}" if r["gb"][si] >= 100 else f"{r['gb'][si]:.1f}",
                     ha="center", va="bottom", fontsize=7.4, color=DARK)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['name']}\n{r['domains']}" + ("\n(ours = router fix only;\n3-bit still running)" if r["partial"] else "")
                            for r in data], fontsize=9)
        ax.set_ylim(0, 118)
        ax.axhline(100, color=GRAY, linestyle="--", linewidth=1.0, zorder=2)
        _soft_grid(ax)
    ax1.set_ylabel("Blended accuracy (% of full model)")
    ax1.set_title("Blended accuracy across each model's domains (labels = raw score)")
    ax2.set_ylabel("Model size (% of full model)")
    ratios = [r["gb"][1] / r["gb"][2] for r in data if not r["partial"]]
    ax2.set_title(f"Size: our method is {min(ratios):.1f}-{max(ratios):.1f}x smaller than EASY-EP (labels = GB)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.95), fontsize=9.5)
    fig.suptitle("Full model vs. EASY-EP vs. our method (same experts kept by both compressed models)", fontsize=13, y=1.0)
    fig.text(0.5, 0.005, BLEND_NOTE + "\n" + Q235_NOTE, ha="center", va="bottom", fontsize=8, color=GRAY)
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    _save(fig, out, "main_comparison")


def plot_main_tradeoff(roots: dict[str, Path], out: Path) -> None:
    """One chart with both axes: size (% of full) vs. blended accuracy (% of full), split into four labelled
    quadrants at the axis midpoints, one EASY-EP -> ours arrow per model. Qwen3-235B is drawn hollow because its
    3-bit step has not run yet (its "ours" point is the router fix only, at EASY-EP's size)."""
    data = _blended_rows(roots)
    if not data:
        return
    x_mid, y_lo, y_hi = 50.0, 50.0, 105.0
    y_mid = (y_lo + 100.0) / 2
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    # quadrants: shade the two that matter, label all four
    ax.axvspan(0, x_mid, ymin=(y_mid - y_lo) / (y_hi - y_lo), ymax=1, color=GREEN, alpha=0.07, zorder=0)
    ax.axvspan(x_mid, 105, ymin=0, ymax=(y_mid - y_lo) / (y_hi - y_lo), color="#c0392b", alpha=0.06, zorder=0)
    ax.axvline(x_mid, color="#bbbbbb", linewidth=1.0, zorder=1)
    ax.axhline(y_mid, color="#bbbbbb", linewidth=1.0, zorder=1)
    ax.axhline(100, color=GRAY, linestyle="--", linewidth=0.9, zorder=1)
    qk = dict(fontsize=11, fontweight="bold", alpha=0.85, zorder=1)
    ax.text(1.5, y_hi - 1.2, "Small, keeps accuracy", ha="left", va="top", color="#2e7d32", **qk)
    ax.text(103.5, y_hi - 1.2, "Big, keeps accuracy", ha="right", va="top", color="#666666", **qk)
    ax.text(1.5, y_lo + 1.2, "Small, loses accuracy", ha="left", va="bottom", color="#666666", **qk)
    ax.text(103.5, y_lo + 1.2, "Big, loses accuracy", ha="right", va="bottom", color="#b03a2e", **qk)
    for r in data:
        xs = [g / r["gb"][0] * 100 for g in r["gb"]]
        ys = [a / r["acc"][0] * 100 for a in r["acc"]]
        ax.annotate("", xy=(xs[2], ys[2]), xytext=(xs[1], ys[1]),
                    arrowprops=dict(arrowstyle="-|>", color="#999999", lw=1.2, shrinkA=6, shrinkB=6), zorder=2)
        r["xy"] = (xs, ys)
    ax.scatter([100], [100], s=170, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4, label=MAIN_SERIES[0][0])
    ax.scatter([r["xy"][0][1] for r in data], [r["xy"][1][1] for r in data], s=90, color=ORANGE,
               edgecolor="white", linewidth=1.2, zorder=4, label=MAIN_SERIES[1][0])
    done = [r for r in data if not r["partial"]]
    part = [r for r in data if r["partial"]]
    ax.scatter([r["xy"][0][2] for r in done], [r["xy"][1][2] for r in done], s=90, color=GREEN,
               edgecolor="white", linewidth=1.2, zorder=4, label=MAIN_SERIES[2][0])
    if part:
        ax.scatter([r["xy"][0][2] for r in part], [r["xy"][1][2] for r in part], s=80, facecolor="white",
                   edgecolor=GREEN, linewidth=2.0, zorder=4, label="Router fix only (3-bit step still running)")
    # label placement per model: (dx, dy) in points, ha, va
    place = {"Qwen3-30B": (0, -9, "center", "top"), "Moonlight-16B": (-5, 7, "right", "bottom"),
             "OLMoE-1B-7B": (-5, -7, "right", "top"), "Mixtral-8x7B": (0, -9, "center", "top"),
             "DeepSeek-V2-Lite": (0, -9, "center", "top"), "Qwen3-235B": (8, 5, "left", "bottom")}
    for r in data:
        xs, ys = r["xy"]
        dx, dy, ha, va = place.get(r["name"], (0, -9, "center", "top"))
        gb = r["gb"][2]
        txt = f"{r['name']}: {gb:.0f} GB" if gb >= 100 else f"{r['name']}: {gb:.1f} GB"
        ax.annotate(txt, xy=(xs[2], ys[2]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=8.6, color=DARK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.text(100, 98.6, "full models", ha="center", va="top", fontsize=8.5, color=DARK)
    ax.set_xlim(0, 105)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Model size (% of full model)   \u2190 smaller")
    ax.set_ylabel("Blended accuracy (% of full model)")
    ax.set_title("Our method puts every model we tested in the small, accurate corner", pad=40)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.8, frameon=False)
    fig.text(0.5, -0.01, BLEND_NOTE + "\n" + Q235_NOTE + "\nQuadrant lines sit at the middle of each axis.", ha="center", va="top", fontsize=7.2, color=GRAY)
    fig.tight_layout()
    _save(fig, out, "main_tradeoff")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval30", default="runs/eval")
    ap.add_argument("--eval235", default="runs/q235/eval")
    ap.add_argument("--eval-olmoe", default="runs/olmoe/eval")
    ap.add_argument("--eval-moonlight", default="runs/moonlight/eval")
    ap.add_argument("--eval-dsv2lite", default="runs/dsv2lite/eval")
    ap.add_argument("--eval-mixtral", default="runs/mixtral/eval")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    roots = {
        "q30b": Path(args.eval30),
        "q235b": Path(args.eval235),
        "olmoe": Path(args.eval_olmoe),
        "moonlight": Path(args.eval_moonlight),
        "dsv2lite": Path(args.eval_dsv2lite),
        "mixtral": Path(args.eval_mixtral),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plot_olmoe_2d(roots["olmoe"], out)
    plot_scaling_and_law(roots, out)
    plot_frontier_6models(roots, out)
    plot_scale_qat_breakthrough(roots, out)
    plot_ood_coding_cliff(roots, out)
    plot_router_arch_ab(roots, out)
    plot_small_models_summary(roots, out)
    plot_main_comparison(roots, out)
    plot_main_tradeoff(roots, out)


if __name__ == "__main__":
    main()
