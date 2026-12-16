
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

path = Path("runs/ood_coding_analysis")
df = pd.read_csv(path / "coding_failure_analysis.csv")

labels = {
    "Full Qwen3-30B": "Full",
    "Math-pruned (64 experts)": "Math-pruned",
    "Math-pruned + GPTQ + router healing": "Math-specialized",
    "Code-pruned + GPTQ + router healing": "Code-specialized"
}

df["model_short"] = df["model"].map(labels)

metrics = [
    ("accuracy_pct", "Coding accuracy (Pass@1 %)", "accuracy"),
    ("truncated_pct", "Truncated outputs (%)", "truncation"),
    ("mean_output_tokens", "Mean generated tokens", "output_length")
]

for metric, ylabel, filename in metrics:
    pivot = df.pivot(
        index="model_short",
        columns="benchmark",
        values=metric
    ).reindex([
        "Full",
        "Math-pruned",
        "Math-specialized",
        "Code-specialized"
    ])

    ax = pivot.plot(kind="bar", figsize=(9, 4.5))
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.set_title(ylabel + " by compression strategy")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Benchmark")

    plt.tight_layout()
    plt.savefig(path / f"{filename}.png", dpi=200)
    plt.show()
