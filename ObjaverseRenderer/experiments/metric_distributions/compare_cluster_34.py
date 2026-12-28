"""Report the 34 complete cluster objects against the archived nine-object cohort."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_metric_distributions import (FIELDS, LABELS, METRICS, correlation, load_data,
                                       ranks, report, summary, write_csv)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = ROOT / "Reconstruction-Gain-Predictor/data/cluster_34/complete-34-psnr.jsonl"
ARCHIVE = HERE / "output/actions.csv"
COHORT_LABELS = {
    "archive_9": "Original nine",
    "cluster_same_9": "Same nine, cluster run",
    "cluster_added_25": "Additional 25, cluster run",
    "cluster_all_34": "All 34, cluster run",
}
COLORS = ("#993F59", "#C48731", "#33917E", "#245683")


def action_key(row):
    return row["object"], row["experiment"], int(row["candidate_index"])


def archive_rows():
    with ARCHIVE.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["object"] != "Dinavac DV-19"]
    return [
        {**row, **{key: float(row[key]) for key in (*FIELDS, "base_PSNR")},
         "train_indices": json.loads(row["train_indices"]),
         "provenance": json.loads(row["provenance"])}
        for row in rows
    ]


def cohort_statistics(rows):
    gains = FIELDS[3:]
    matrix = np.array([[row[f] for f in gains] for row in rows])
    by_context = defaultdict(list)
    for index, row in enumerate(rows):
        by_context[row["object"], row["experiment"]].append(index)
    context_ranks = np.full_like(matrix, np.nan)
    for idx in by_context.values():
        for column, x in enumerate(matrix[idx].T):
            if np.ptp(x) > 0:
                context_ranks[idx, column] = (ranks(x) - .5) / len(x) - .5
    within = np.eye(len(gains))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        mask = np.isfinite(context_ranks[:, [i, j]]).all(1)
        within[i, j] = within[j, i] = np.corrcoef(context_ranks[mask][:, [i, j]].T)[0, 1]
    stats = summary(rows)
    relative = np.array([r["gain_PSNR"] / r["base_PSNR"] for r in rows])
    stats["relative_PSNR"] = {
        **dict(zip(("min", "q05", "q25", "median", "q75", "q95", "max"),
                   np.quantile(relative, [0, .05, .25, .5, .75, .95, 1]).tolist())),
        "n": len(relative), "mean": float(relative.mean()), "std_population": float(relative.std()),
        "improved": int((relative > 0).sum()), "unchanged": int((relative == 0).sum()),
        "worsened": int((relative < 0).sum()),
    }
    return {
        "objects": len({r["object"] for r in rows}), "contexts": len(by_context),
        "actions": len(rows), "statistics": stats,
        "pooled_gain_spearman": correlation(matrix).tolist(),
        "within_context_gain_rank_correlation": within.tolist(),
        "gain_correlation_order": list(METRICS),
    }


def comparison_plot(cohorts, output, gains):
    fields = ("gain_PSNR", "relative_PSNR", "gain_SSIM", "gain_LPIPS") if gains else METRICS
    labels = ("PSNR gain (dB)", "Relative PSNR gain (%)", "SSIM gain", "LPIPS gain") if gains else LABELS[:3]
    fig, axes = plt.subplots(2 if gains else 1, 2 if gains else 3,
                             figsize=(11.2, 7.4) if gains else (13, 4.6), layout="constrained")
    for ax, field, label in zip(axes.flat, fields, labels):
        for color, (key, rows), style in zip(COLORS, cohorts.items(), ("-", "--", "-.", "-"), strict=True):
            x = np.sort([100 * r["gain_PSNR"] / r["base_PSNR"] if field == "relative_PSNR" else r[field]
                         for r in rows])
            ax.step(np.r_[x[0], x], np.arange(len(x) + 1) / len(x), where="post",
                    color=color, linestyle=style, linewidth=2.2 if key == "cluster_all_34" else 1.6,
                    label=f"{COHORT_LABELS[key]} ({len(x):,})")
        if gains:
            ax.axvline(0, color="#777777", lw=.8, alpha=.65)
        ax.set(xlabel=label, ylabel="Fraction at or below value", ylim=(-.02, 1.02))
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    # A figure-level title and a dedicated legend row keep the plot data unobscured.
    fig.suptitle("Signed gains across cohorts" if gains else "Candidate reconstruction scores across cohorts")
    fig.get_layout_engine().set(rect=(0, .085, 1, .902))
    fig.legend(handles, labels, loc="lower center", ncol=2 if gains else 4, frameon=False)
    name = "compare_signed_gains" if gains else "compare_candidate_scores"
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--results", type=Path, default=ROOT / "cluster_34/results")
    parser.add_argument("--output", type=Path, default=HERE / "output_cluster_34")
    args = parser.parse_args()
    contexts = {(row["scene_id"], row["experiment_id"])
                for line in args.manifest.read_text().splitlines() if line.strip()
                for row in (json.loads(line),)}
    actions, observations, bases, coverage, sources, excluded = load_data(
        [args.results / scene / exp / "results.json" for scene, exp in sorted(contexts)]
    )
    scene_counts = Counter(scene for scene, _ in contexts)
    observed_counts = Counter((r["object"], r["experiment"]) for r in observations)
    if (len(scene_counts) != 34 or set(scene_counts.values()) != {10}
            or set(observed_counts) != contexts or set(observed_counts.values()) != {10}
            or {(r["base_iterations"], r["candidate_iterations"]) for r in actions} != {(30000, 3000)}
            or len(bases) != len(contexts)):
        raise ValueError("Expected 34 complete 30k/3k objects with 10 contexts and 10 scored candidates per context.")

    archive = archive_rows()
    old = {r["object"] for r in archive}
    if len(old) != 9 or not old <= scene_counts.keys():
        raise ValueError("The original nine must all occur in the cluster results.")
    cohorts = {
        "archive_9": archive,
        "cluster_same_9": [r for r in actions if r["object"] in old],
        "cluster_added_25": [r for r in actions if r["object"] not in old],
        "cluster_all_34": actions,
    }
    before = {action_key(r): r for r in archive}
    after = {action_key(r): r for r in cohorts["cluster_same_9"]}
    matching = [(before[k], after[k]) for k in sorted(before.keys() & after.keys())
                if before[k]["train_indices"] == after[k]["train_indices"]]
    matched_contexts = {(a["object"], a["experiment"]): (a, b) for a, b in matching}
    overlap = {
        "matched_physical_actions": len(matching),
        "matched_contexts": len(matched_contexts),
        "matching_test_data_fingerprints": sum(
            a["provenance"].get("test_data_sha256") == b["provenance"].get("test_data_sha256")
            for a, b in matched_contexts.values()
        ),
        "matching_evaluator_fingerprints": sum(
            a["provenance"].get("evaluator_sha256") == b["provenance"].get("evaluator_sha256")
            for a, b in matching
        ),
        "identical_base_psnr_contexts": sum(a["base_PSNR"] == b["base_PSNR"]
                                            for a, b in matched_contexts.values()),
        "median_absolute_psnr_gain_difference_db": float(np.median(
            [abs(a["gain_PSNR"] - b["gain_PSNR"]) for a, b in matching])),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report(args.output, actions, observations, bases, coverage, sources, excluded, ["png", "pdf"])
    statistics = {name: cohort_statistics(rows) for name, rows in cohorts.items()}
    (args.output / "comparison.json").write_text(json.dumps(
        {"cohorts": statistics, "archive_cluster_overlap": overlap}, indent=2, allow_nan=False) + "\n")
    write_csv(args.output / "comparison.csv", [
        {"cohort": key, "metric": metric, "improved": None, "unchanged": None, "worsened": None, **values}
        for key, info in statistics.items() for metric, values in info["statistics"].items()
    ])
    for is_gain in (True, False):
        comparison_plot(cohorts, args.output, is_gain)
    index = args.output / "index.html"
    contents = index.read_text()
    index.write_text(contents.replace("<h1>Reconstruction metrics and candidate gains</h1>",
        '<h1>Reconstruction metrics and candidate gains</h1>'
        '<p>Compare the 34-object run with the archived nine in the '
        '<a href="compare_signed_gains.png">signed gain plots</a> and '
        '<a href="compare_candidate_scores.png">candidate score plots</a>. '
        '<a href="comparison.csv">Cohort statistics</a> · <a href="comparison.json">Overlap audit</a></p>'))
    print(f"Saved {len(actions)} actions, {len(bases)} contexts and four cohort comparisons to {args.output}")


if __name__ == "__main__":
    main()
