"""Tune tier loss weights across three development-only object folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random

import numpy as np

from experiments.fastgs_eleven_class_errors.run import prepare_study, render, replay_split, score_test
from experiments.fastgs_fixed_gain_tiers.balance_tier_errors import describe, queue_trial, selection_key
from experiments.fastgs_fixed_gain_tiers.tune_losses import ROOT, TIER_LABELS, fixed_cutoffs

FOLDS = []


def fit_fold(index, seed, directory, weights, *, focal_gamma=0.0):
    from experiments.fastgs_six_class_head_capacity import run as baseline

    baseline.DATA.update(FOLDS[index])
    return baseline.fit(baseline.BASELINE, seed, directory, training_loss_weights=weights, focal_gamma=focal_gamma)


def make_folds(data, features, class_count):
    import torch

    development = data["indices"]["train"] + data["indices"]["validation"]
    names = {i: data["samples"][i].scene_id for i in development}
    objects = sorted(set(names.values()))
    random.Random(77).shuffle(objects)
    assignments = [objects[i::3] for i in range(3)]
    for members in assignments:
        member_set = set(members)
        validation = [i for i in development if names[i] in member_set]
        training = [i for i in development if names[i] not in member_set]
        center = features[training].mean(0)
        scale = features[training].std(0, unbiased=False).clamp_min(1e-5)
        counts = torch.bincount(data["levels"][training], minlength=class_count).double()
        prior = counts + .5
        FOLDS.append({"indices": {"train": training, "validation": validation}, "center": center, "std": scale,
                      "log_prior": (prior / prior.sum()).log().float(), "features": (features - center) / scale})
    return assignments


def run(output, start, rounds, step, top1_emphasis):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline
    from lvsm_features import FeatureStore

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    common = prepare_study(fixed_cutoffs, upper_inclusive=True)
    original_data = dict(baseline.DATA)
    old_selection = json.loads((start / "selection.json").read_text())
    initial = ROOT / old_selection["selected"] if "selected" in old_selection else start / "selected"
    initial_protocol = json.loads((initial / "protocol.json").read_text())
    for key in ("db_cutoffs", "split_objects", "feature_identity", "seeds"):
        if initial_protocol[key] != common[key]:
            raise ValueError(f"Initial configuration differs in {key}.")
    features = FeatureStore(common["features"]).matrix(original_data["samples"])
    folds = make_folds(original_data, features, common["class_count"])
    held_out = set(common["split_objects"]["test"])
    assert not held_out.intersection(name for fold in folds for name in fold)
    levels = np.concatenate([original_data["levels"][fold["indices"]["validation"]].numpy() for fold in FOLDS])
    (output / "folds.json").write_text(json.dumps({"validation_objects": folds,
                                                  "class_counts": np.bincount(levels).tolist()}, indent=2) + "\n")
    frequencies = np.asarray(common["train_class_counts"], dtype=np.float64)
    frequencies /= frequencies.sum()
    best = None
    weights = np.asarray(initial_protocol["training_loss_weights"])
    rows = []
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork")) as pool:
        for round_number in range(rounds + 1):
            trials = []
            for trial_index, rate in enumerate((step, 2 * step) if round_number else (0,), start=1):
                raw = weights * np.exp(rate * deficits) if round_number else weights
                normalized = (raw / (frequencies @ raw)).astype(np.float32)
                name = f"cv-{round_number:02d}-{trial_index}"
                directory = output / name
                jobs = []
                for index, (seed, fold) in enumerate(zip(common["seeds"], FOLDS, strict=True)):
                    fold_dir = directory / f"fold-{index}"
                    (fold_dir / "logs").mkdir(parents=True)
                    labels = original_data["levels"][fold["indices"]["train"]].numpy()
                    fold_counts = np.bincount(labels, minlength=common["class_count"])
                    fold_weights = (normalized * fold_counts.sum() / (normalized @ fold_counts)).tolist()
                    jobs.append(pool.submit(fit_fold, index, seed, fold_dir, fold_weights))
                trials.append((directory, normalized, jobs, rate))
            previous = best
            for directory, normalized, jobs, rate in trials:
                errors = []
                baseline.write_csv(directory / "validation_by_fold.csv", [job.result() for job in jobs])
                for index, (seed, fold) in enumerate(zip(common["seeds"], FOLDS, strict=True)):
                    baseline.DATA.update(fold)
                    _, fold_errors = replay_split(directory / f"fold-{index}", {"seeds": [seed]}, "validation")
                    errors.append(fold_errors)
                pooled_errors = np.concatenate(errors)
                by_tier = 1 - np.stack([pooled_errors[levels == tier].mean(0) for tier in range(6)])
                row = describe(directory, by_tier, normalized, rate)
                rows.append(row)
                print(f"{directory.name}: pooled validation gaps {row['top1_gap_pp']:.1f} / "
                      f"{row['top2_gap_pp']:.1f} pp", flush=True)
                if best is None or selection_key(row) < selection_key(best):
                    best, rates, weights = row, by_tier, normalized
            if best is previous:
                step *= .5
            gaps = np.ptp(rates, axis=0)
            rank_mix = gaps / gaps.sum() if top1_emphasis is None else np.array([top1_emphasis, 1 - top1_emphasis])
            deficits = (rates.mean(0) - rates) @ rank_mix
            baseline.write_csv(output / "validation_search.csv", rows)

    baseline.DATA.update(original_data)
    final = output / "selected"
    loss_label = "cross-validated weights" if top1_emphasis is None else "top-1 emphasis"
    protocol = {**common, "class_weighting": "cross_validated_tier_balance",
                "training_loss_weights": weights.tolist(), "loss_label": loss_label}
    (output / "selection.json").write_text(json.dumps({**best, "top1_feedback_fraction": top1_emphasis}, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("fork")) as pool:
        fits = queue_trial(pool, final, protocol)
        baseline.write_csv(final / "validation_by_seed.csv", [fit.result() for fit in fits])
    score_test(final, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "6-classes-balanced-errors-cv")
    parser.add_argument("--start", type=Path, default=ROOT / "6-classes-balanced-errors-refined")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--step", type=float, default=2.0)
    parser.add_argument("--top1-emphasis", type=float, help="Fraction of each weight update based on top-1.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true", help="Train and score without rendering.")
    mode.add_argument("--plot-only", action="store_true", help="Render the final configuration.")
    args = parser.parse_args()
    if not args.plot_only:
        run(args.output, args.start, args.rounds, args.step, args.top1_emphasis)
    if not args.fit_only:
        render(args.output / "selected", TIER_LABELS)


if __name__ == "__main__":
    main()
