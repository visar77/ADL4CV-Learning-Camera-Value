"""Tune easy-tier penalties and focal gamma on validation objects only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from experiments.fastgs_eleven_class_errors.run import prepare_study, render, replay_split, score_test
from experiments.fastgs_fixed_gain_tiers.run import CUTOFFS

ROOT = Path(__file__).resolve().parent / "results"
TIER_LABELS = ("≤0", "(0, 0.5]", "(0.5, 1]", "(1, 1.5]", "(1.5, 2]", ">2")
TARGET_TIERS = (4, 5)


def fixed_cutoffs(training_gains, _source_cutoffs):
    return training_gains.new_tensor(CUTOFFS[6])


def validation_summary(directory, protocol, levels, family):
    _, errors = replay_split(directory, protocol, "validation")
    accuracy = 100 * (1 - errors.mean(0))
    by_tier = np.stack([100 * (1 - errors[levels == tier].mean(0)) for tier in range(6)])
    row = {"trial": directory.name, "family": family,
           "easy_tier_multiplier": protocol.get("easy_tier_multiplier"),
           "focal_gamma": protocol.get("focal_gamma"), "label_smoothing": protocol["label_smoothing"],
           "selection_score": np.concatenate((accuracy, by_tier[list(TARGET_TIERS)].ravel())).mean()}
    for i, metric in enumerate(("top1", "top2")):
        row[f"overall_{metric}_pct"] = accuracy[i]
        row[f"macro_{metric}_pct"] = by_tier[:, i].mean()
        row.update({f"tier{tier}_{metric}_pct": by_tier[tier, i] for tier in range(6)})
    return row


def tune(output, workers):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    common = prepare_study(fixed_cutoffs, upper_inclusive=True)
    levels = baseline.DATA["levels"][baseline.DATA["indices"]["validation"]].numpy()

    references = (ROOT / "6-classes", ROOT / "6-classes-weighted", ROOT / "6-classes-focal")
    rows = []
    for directory in references:
        prior = json.loads((directory / "protocol.json").read_text())
        keys = ("feature_identity", "split_objects", "db_cutoffs", "seeds", "upper_inclusive")
        if any(prior[key] != common[key] for key in keys):
            raise ValueError(f"Reference {directory.name} does not match the fixed-tier protocol.")
        rows.append(validation_summary(directory, prior, levels, "reference"))
    easy_tiers = sorted(sorted(range(1, 6), key=lambda tier: rows[0][f"tier{tier}_top1_pct"], reverse=True)[:2])
    print(f"Two highest validation top-1 tiers: {easy_tiers}", flush=True)

    counts = np.asarray(common["train_class_counts"], dtype=np.float64)
    trials = []
    for multiplier in (2, 4, 8):
        raw_weights = 1 / counts
        raw_weights[easy_tiers] *= multiplier
        normalized = raw_weights / raw_weights.sum()
        weights = (normalized * counts.sum() / (normalized @ counts)).astype(np.float32).tolist()
        loss_config = {"class_weighting": "easy_tier_boost", "easy_tiers": easy_tiers,
                       "easy_tier_multiplier": multiplier, "normalized_class_weights": normalized.tolist(),
                       "training_loss_weights": weights, "loss_label": f"{multiplier}× penalty on easier tiers"}
        trials.append((f"easy-tiers-x{multiplier}", "weighted", {**common, **loss_config}))
    for gamma, smoothing in ((2, .10), (3, .10), (5, .10), (3, .05)):
        name = f"focal-gamma{gamma}" + ("-smoothing05" if smoothing == .05 else "")
        loss_config = {"loss": "multiclass-focal", "focal_gamma": gamma, "label_smoothing": smoothing}
        trials.append((name, "focal", {**common, **loss_config}))

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = {}
        for name, family, protocol in trials:
            directory = output / name
            (directory / "logs").mkdir(parents=True)
            (directory / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
            pending[name] = [pool.submit(baseline.fit, baseline.BASELINE, seed, directory,
                                         training_loss_weights=protocol.get("training_loss_weights"),
                                         focal_gamma=protocol.get("focal_gamma", 0),
                                         label_smoothing=protocol["label_smoothing"])
                             for seed in protocol["seeds"]]
        for name, family, protocol in trials:
            directory = output / name
            baseline.write_csv(directory / "validation_by_seed.csv", [fit.result() for fit in pending[name]])
            row = validation_summary(directory, protocol, levels, family)
            rows.append(row)
            print(f"{name}: validation selection score {row['selection_score']:.2f}", flush=True)

    baseline.write_csv(output / "validation_comparison.csv", rows)
    selected = {family: max((row for row in rows if row["family"] == family),
                            key=lambda row: (row["selection_score"], row["overall_top2_pct"]))["trial"]
                for family in ("weighted", "focal")}
    selection = {"easy_tiers": easy_tiers, "target_tiers": list(TARGET_TIERS),
                 "criterion": "Mean of validation overall, tier 4 and tier 5 top-1 and top-2 accuracies",
                 "selected": selected}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    for name in selected.values():
        print(f"Scoring selected {name} on test", flush=True)
        directory = output / name
        score_test(directory, json.loads((directory / "protocol.json").read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "6-classes-loss-tuning")
    parser.add_argument("--workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true", help="Render the two selected held-out reports.")
    mode.add_argument("--fit-only", action="store_true", help="Fit and score without rendering.")
    args = parser.parse_args()
    if not args.plot_only:
        tune(args.output, args.workers)
    if not args.fit_only:
        selection = json.loads((args.output / "selection.json").read_text())
        for name in selection["selected"].values():
            render(args.output / name, TIER_LABELS)


if __name__ == "__main__":
    main()
