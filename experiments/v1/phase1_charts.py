"""Plot only balanced, five-seed comparisons."""
from pathlib import Path

import pandas as pd


def plot(base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    data = pd.read_csv(base/"comparison.csv").query("seeds == 5")
    if data.empty:
        return
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), layout="constrained")
    fig.suptitle("OP3   /   Phase 1     •     Five-seed averages", fontsize=17)
    for lam, group in data.groupby("gae"):
        val = group[group.split == "validation"].set_index("steps")
        train = group[group.split == "train"].set_index("steps")
        line, = axes[0].plot(val.index, val["mean"], "o-", label=f"λ {lam:.2f}")
        axes[1].plot(val.index, train["mean"]-val["mean"], "o-", color=line.get_color())
    last = data.query("split == 'validation'").groupby("steps").filter(lambda x: len(x)==5)
    if len(last):
        last = last[last.steps == last.steps.max()]
        axes[2].errorbar(last.gae, last["mean"], yerr=last.seed_sd, fmt="o", capsize=6)
        axes[2].set_xticks(last.gae)
        axes[2].set_title(f"Validation P&L by λ at {last.steps.max():,} steps (±1 seed SD)")
    else:
        axes[2].set_title("Waiting for all five settings at a common checkpoint")
    axes[0].legend(ncol=5)
    axes[0].set_title("Validation P&L")
    axes[1].set_title("Generalization gap (training sample minus validation)")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x/1000:,.1f}k"))
    for ax in axes[:2]:
        ax.set_xlabel("Training steps")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:,.0f}k"))
    fig.savefig(base/"curves.tmp.png", dpi=125)
    plt.close(fig)
    (base/"curves.tmp.png").replace(base/"curves.png")


if __name__ == "__main__":
    plot(Path(__file__).resolve().parents[2]/"models/phase_1")
