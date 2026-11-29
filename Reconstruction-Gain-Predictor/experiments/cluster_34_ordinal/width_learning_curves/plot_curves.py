"""Plot within-context rank correlation and class accuracy by training size."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(results):
    with (results / "learning_curves.csv").open(newline="") as stream:
        rows = {(r["loss"], int(r["width"]), r["size"]): r for r in csv.DictReader(stream)}
    sizes = ("4", "9", "14", "full")
    xs = [4, 9, 14, 20.5]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
    for ax, metric, label in zip(axes, ("accuracy", "spearman"),
                                 ("Exact class accuracy", "Within-context Spearman ρ"), strict=True):
        for loss, name, color in (("softmax_ce", "Softmax CE", "#146480"),
                                  ("categorical_ordinal_bce", "Ordinal BCE", "#b54e2c")):
            for width, style, marker in ((32, "-", "o"), (128, "--", "s")):
                values = [float(rows[loss, width, size][metric]) for size in sizes]
                ax.plot(xs, values, style, marker=marker, color=color, label=f"{name}, {width} units")
        ax.set_xticks(xs, ["4", "9", "14", "20–21"])
        ax.set_xlabel("Training objects")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(results / "learning_curves.pdf", bbox_inches="tight")
    fig.savefig(results / "learning_curves.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    plot(parser.parse_args().results)
