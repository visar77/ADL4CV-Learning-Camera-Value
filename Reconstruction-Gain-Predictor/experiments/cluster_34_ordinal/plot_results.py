"""Plot the matched holdouts, training sizes, and fixed-size subset diagnostics."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize import read_csv


HERE = Path(__file__).resolve().parent
TARGETS = {"regression": ("dB regression", "#526477"), "ordinal_5": ("5-tier ordinal", "#ba5b39"),
           "ordinal_10": ("10-tier ordinal", "#237c78")}
SPLITS = {"views": "Candidate views", "contexts": "Whole contexts", "all_objects": "Whole objects",
          "historical_nine": "Original nine first"}


def save(fig, output, stem):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=170)
    plt.close(fig)


def plot_learning(rows, output):
    by_target = {(r["protocol"], r["size"], r["method"]): r for r in rows if r["model"] == "lvsm_pose"}
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 7.6), layout="constrained")
    for row, (protocol, sizes, x, labels, title) in zip(axs, (
        ("all_objects", ("4", "9", "14", "full"), (4, 9, 14, 20.5), ("4", "9", "14", "20–21"),
         "All objects rotated through test"),
        ("historical_nine", ("9", "14", "full"), (9, 14, 24), ("9", "14", "24"),
         "Training starts from the original nine"),
    )):
        for ax, measure, ylabel in zip(row, ("mae_db", "regret_db"), ("Gain MAE (dB) ↓", "Selection regret (dB) ↓")):
            for method, (label, color) in TARGETS.items():
                vals = [float(by_target[protocol, size, method][measure]) for size in sizes]
                ax.plot(x, vals, marker="o", color=color, label=label)
            ax.set(title=title, xlabel="Training objects", ylabel=ylabel, xticks=x, xticklabels=labels)
            ax.grid(alpha=.22)
    fig.suptitle("Learning curves for the matched LVSM + pose head")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0, .058, 1, .93))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    save(fig, output, "learning_curves")


def plot_transfer(rows, output):
    scopes = ("views", "contexts", "all_objects")
    data = {(r["protocol"], r["method"]): r for r in rows
            if r["size"] == "full" and r["model"] == "lvsm_validation_selected"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (measure, ylabel) in zip(axes, (
        ("mae_db", "Gain MAE (dB) ↓"), ("spearman", "Within-context Spearman ρ ↑"),
        ("regret_reduction_over_random", "Reduction in regret vs random ↑"),
    )):
        x = np.arange(3)
        for i, (method, (label, color)) in enumerate(TARGETS.items()):
            values = [float(data[protocol, method][measure]) for protocol in scopes]
            ax.bar(x + (i - 1) * .24, values, label=label, color=color, width=.22)
        split_labels = [SPLITS[p].replace(" ", "\n", 1) for p in scopes]
        ax.set(xticks=x, xticklabels=split_labels, ylabel=ylabel)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        if measure == "regret_reduction_over_random":
            from matplotlib.ticker import PercentFormatter
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Held-out performance of validation-selected LVSM heads")
    fig.get_layout_engine().set(rect=(0, .089, 1, .90))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    save(fig, output, "held_out_comparisons")


def plot_subsets(rows, output):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], int(row["fold"])].append(row)
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True, layout="constrained")
    methods = ("ordinal_5", "ordinal_10")
    for method, ax in zip(methods, axs):
        label, color = TARGETS[method]
        for fold in range(5):
            group = groups[method, fold]
            positions = fold + np.linspace(-.12, .12, len(group))
            regret = [float(r["regret_db"]) for r in group]
            picked = int(np.argmin([float(r["validation_loss"]) for r in group]))
            ax.scatter(positions, regret, color=color, alpha=.72, s=31)
            ax.scatter(positions[picked], regret[picked], color="#182f4a", marker="D",
                       label="Lowest validation loss" if fold == 0 else None)
        ax.set(title=label, xlabel="Fixed test fold", xticks=np.arange(5))
        ax.legend(frameon=False)
        ax.grid(alpha=.22)
    axs[0].set_ylabel("Test selection regret (dB)")
    fig.suptitle("Eight nine-object training subsets per fixed test fold · LVSM + pose")
    save(fig, output, "same_size_subsets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    rows = read_csv(args.results / "comparison.csv")
    plot_learning(rows, args.results)
    plot_transfer(rows, args.results)
    plot_subsets(read_csv(args.results / "same_size_subsets.csv"), args.results)


if __name__ == "__main__":
    main()
