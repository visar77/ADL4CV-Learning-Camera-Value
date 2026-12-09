"""Compare two strengths of class weighting with fixed focal gamma 5."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from experiments.fastgs_eleven_class_errors.run import prepare_study, render, replay_split, score_test
from experiments.fastgs_fixed_gain_tiers.balance_tier_errors import describe, queue_trial, selection_key
from experiments.fastgs_fixed_gain_tiers.balance_tier_errors_cv import FOLDS, fit_fold, make_folds
from experiments.fastgs_fixed_gain_tiers.tune_losses import ROOT, TIER_LABELS, fixed_cutoffs

GAMMA = 5.0
POWERS = (.25, .5)
WEIGHT_REFERENCE = ROOT / "6-classes-balanced-errors-top1"


def mean_one(weights, counts):
    return weights * (counts.sum() / (weights @ counts))


def train(output):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline
    from lvsm_features import FeatureStore

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    common = prepare_study(fixed_cutoffs, upper_inclusive=True)
    data = dict(baseline.DATA)
    parent = json.loads((WEIGHT_REFERENCE / "selected/protocol.json").read_text())
    for key in ("db_cutoffs", "split_objects", "feature_identity", "seeds"):
        if parent[key] != common[key]:
            raise ValueError(f"Reference weights differ in {key}.")
    parent_weights = np.asarray(parent["training_loss_weights"])
    features = FeatureStore(common["features"]).matrix(data["samples"])
    folds = make_folds(data, features, common["class_count"])
    expected_folds = json.loads((WEIGHT_REFERENCE / "folds.json").read_text())
    if folds != expected_folds["validation_objects"]:
        raise ValueError("Development object folds differ from the weight reference.")
    if set(common["split_objects"]["test"]).intersection(name for fold in folds for name in fold):
        raise ValueError("A test object appears in a development fold.")
    levels = np.concatenate([data["levels"][fold["indices"]["validation"]].numpy() for fold in FOLDS])
    assert np.bincount(levels).tolist() == expected_folds["class_counts"]
    (output / "folds.json").write_text(json.dumps(expected_folds, indent=2) + "\n")
    counts = np.asarray(common["train_class_counts"])
    candidates = []
    rows = []
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork")) as pool:
        for power in POWERS:
            trial = output / f"alpha-power-{power:g}"
            raw = parent_weights ** power
            weights = mean_one(raw, counts).astype(np.float32).tolist()
            jobs = []
            for index, (seed, fold) in enumerate(zip(common["seeds"], FOLDS, strict=True)):
                fold_dir = trial / f"fold-{index}"
                (fold_dir / "logs").mkdir(parents=True)
                fold_counts = np.bincount(data["levels"][fold["indices"]["train"]].numpy(), minlength=len(counts))
                fold_weights = mean_one(raw, fold_counts).astype(np.float32).tolist()
                jobs.append(pool.submit(fit_fold, index, seed, fold_dir, fold_weights, focal_gamma=GAMMA))
            candidates.append((trial, power, weights, jobs))
        for trial, power, weights, jobs in candidates:
            baseline.write_csv(trial / "validation_by_fold.csv", [job.result() for job in jobs])
            errors = []
            for index, (seed, fold) in enumerate(zip(common["seeds"], FOLDS, strict=True)):
                baseline.DATA.update(fold)
                _, fold_errors = replay_split(trial / f"fold-{index}", {"seeds": [seed]}, "validation")
                errors.append(fold_errors)
            pooled = np.concatenate(errors)
            rates = 1 - np.stack([pooled[levels == tier].mean(0) for tier in range(len(counts))])
            row = describe(trial, rates, weights, 0)
            row["weight_power"] = power
            rows.append(row)
            print(f"Weight power {power:g}: validation gaps {row['top1_gap_pp']:.2f} / "
                  f"{row['top2_gap_pp']:.2f} pp", flush=True)

    baseline.DATA.update(data)
    baseline.write_csv(output / "validation_search.csv", rows)
    selected = min(rows, key=selection_key)
    (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    protocol = {**common, "loss": "multiclass-focal", "focal_gamma": GAMMA,
                "class_weighting": "tempered_validation_weights", "weight_power": selected["weight_power"],
                "weight_source": str(WEIGHT_REFERENCE.relative_to(ROOT) / "selected/protocol.json"),
                "training_loss_weights": [selected[f"tier{tier}_weight"] for tier in range(len(counts))]}
    final = output / "selected"
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = queue_trial(pool, final, protocol)
        baseline.write_csv(final / "validation_by_seed.csv", [job.result() for job in jobs])
    score_test(final, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "6-classes-alpha-focal")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true", help="Train and score without rendering.")
    mode.add_argument("--plot-only", action="store_true", help="Render the selected configuration.")
    args = parser.parse_args()
    if not args.plot_only:
        train(args.output)
    if not args.fit_only:
        render(args.output / "selected", TIER_LABELS)


if __name__ == "__main__":
    main()
