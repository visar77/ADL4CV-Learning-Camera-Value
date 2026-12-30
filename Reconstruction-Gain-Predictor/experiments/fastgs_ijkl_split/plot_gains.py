"""PSNR-gain distributions of all sweeps: mean over all 14 test views vs the 8 corner views.

Figures (output/):
  gain_histogram_14view_vs_corner8   overlaid 100-bin histograms with fixed and train-fitted
                                     (dynamic) six-class cutoffs
  gain_boxplot_by_experiment         both labels per base-view experiment
  gain_14view_vs_corner8_scatter     per-action agreement of the two labels
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREDICTOR = HERE.parents[1]
sys.path[:0] = [str(PREDICTOR), str(PREDICTOR.parent)]

from ObjaverseRenderer.experiments.gain_metrics.plot_gains import STYLE, figure, plt, save
from src.data.records import signed_gains
from src.data.splits import load_actions
from src.models.classifier import GainTiers

DATA = Path(os.environ.get("FASTGS_IJKL_DATA", PREDICTOR / "data/fastgs-ijkl"))
FIXED = (0, .5, 1, 1.5, 2)
COLORS = {"view14": "#276678", "corner8": "#D97706"}
NAMES = {"view14": "Mean of all 14 test views", "corner8": "8 corner test views"}
XLIM = (-1, 6)


def load():
    split = json.loads((DATA / "split.json").read_text())
    gains, samples = {}, None
    for label in COLORS:
        samples = load_actions(DATA / f"{label}.jsonl")
        gains[label] = signed_gains(samples)
    sweep = split["sweep_by_object"]
    train = np.array([sweep[s.scene_id] not in split["validation_sweeps"] + split["test_sweeps"] for s in samples])
    return samples, gains, train


def histogram(samples, gains, train):
    objects = len({s.scene_id for s in samples})
    fig, ax = figure("PSNR gain · 14 views vs 8 corners",
                     f"All 14 sweeps  ·  {len(samples):,} candidate views  ·  {objects:,} objects",
                     f"Solid lines: six-class cutoffs fitted on the train sweeps  ·  dashed grey: fixed cutoffs "
                     f"{', '.join(f'{c:g}' for c in FIXED)} dB  ·  display capped at {XLIM[1]:g} dB", width=16)
    bins = np.linspace(*XLIM, 141)
    peak, lines = 0, []
    for label, color in COLORS.items():
        values = gains[label].numpy()
        counts, _, _ = ax.hist(np.clip(values, *XLIM), bins=bins, color=color, alpha=.45, edgecolor="none",
                               label=f"{NAMES[label]}  ·  median {np.median(values):+.3f} dB  ·  "
                                     f"{np.mean(values > 0):.1%} improve")
        ax.hist(np.clip(values, *XLIM), bins=bins, histtype="step", color=color, linewidth=1.2)
        peak = max(peak, counts.max())
        cutoffs = GainTiers.fit(gains[label][train]).cutoffs[1:].tolist()
        lines.append((label, cutoffs))
        for c in cutoffs:
            ax.axvline(c, color=color, linewidth=1.6, zorder=3)
    for c in FIXED:
        ax.axvline(c, color="#8A949C", linewidth=1.2, linestyle=(0, (5, 3)), zorder=2)
    ax.set(xlim=XLIM, ylim=(0, peak * 1.12), xlabel="PSNR gain (dB), candidate − base", ylabel="Candidate views")
    ax.xaxis.set_major_locator(plt.MultipleLocator(.5))
    ax.grid(axis="y", color="#E9EDF0", linewidth=.8)
    ax.legend(loc="upper right", frameon=False, labelcolor="#40505D")
    save(fig, HERE / "output", "gain_histogram_14view_vs_corner8")
    return lines


def boxplot(samples, gains):
    by = defaultdict(list)
    for i, s in enumerate(samples):
        by[re.sub(r"_seed_\d+$", "", s.experiment_id)].append(i)
    order = sorted(by, key=lambda e: (e.split("_")[0], int(e.split("_")[1])))
    fig, ax = figure("PSNR gain by base-view experiment", "Boxes: 14-view mean (blue) and 8 corners (orange); "
                     "whiskers 5th–95th percentile, no outliers shown", width=16)
    for k, (label, color) in enumerate(COLORS.items()):
        values = [gains[label].numpy()[by[e]] for e in order]
        ax.boxplot(values, positions=np.arange(len(order)) + (k - .5) * .36, widths=.32, whis=(5, 95),
                   showfliers=False, patch_artist=True, medianprops=dict(color="white", linewidth=1.5),
                   boxprops=dict(facecolor=color, edgecolor=color), whiskerprops=dict(color=color),
                   capprops=dict(color=color))
    ax.axhline(0, color="#8A949C", linewidth=1, linestyle="--")
    ax.set_xticks(range(len(order)), [e.replace("_", " ") for e in order])
    ax.set_ylabel("PSNR gain (dB)")
    ax.grid(axis="y", color="#E9EDF0", linewidth=.8)
    save(fig, HERE / "output", "gain_boxplot_by_experiment")


def scatter(gains):
    a, b = gains["corner8"].numpy(), gains["view14"].numpy()
    r = np.corrcoef(a, b)[0, 1]
    fig, ax = figure("Per-action agreement of the two labels",
                     f"{len(a):,} candidate views  ·  Pearson r = {r:.3f}  ·  "
                     f"same fixed six-class tier: {np.mean(np.digitize(a, FIXED, right=True) == np.digitize(b, FIXED, right=True)):.1%}",
                     "Diagonal = identical gain", width=9)
    ax.hexbin(a, b, gridsize=120, extent=(*XLIM, *XLIM), bins="log", cmap="Blues", mincnt=1)
    ax.plot(XLIM, XLIM, color="#C76F62", linewidth=1)
    ax.set(xlim=XLIM, ylim=XLIM, xlabel="8 corner views (dB)", ylabel="Mean of 14 views (dB)")
    save(fig, HERE / "output", "gain_14view_vs_corner8_scatter")
    return r


def main():
    (HERE / "output").mkdir(exist_ok=True)
    samples, gains, train = load()
    with plt.rc_context(STYLE):
        lines = histogram(samples, gains, train)
        boxplot(samples, gains)
        r = scatter(gains)
    summary = {label: {"actions": len(g), "median_db": float(g.median()), "mean_db": float(g.mean()),
                       "improve_fraction": float((g > 0).float().mean()),
                       "train_actions": int(train.sum()), "dynamic_six_class_cutoffs_db": [0.0] + cut,
                       "fixed_six_class_counts": np.bincount(np.digitize(g.numpy(), FIXED, right=True), minlength=6).tolist()}
               for (label, g), (_, cut) in zip(gains.items(), lines)}
    summary["pearson_r"] = float(r)
    (HERE / "output/gain_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
