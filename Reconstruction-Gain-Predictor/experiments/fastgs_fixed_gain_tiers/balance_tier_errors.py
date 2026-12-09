"""Increase the loss weights for tiers with lower validation accuracy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from experiments.fastgs_eleven_class_errors.run import prepare_study, render, replay_split, score_test
from experiments.fastgs_fixed_gain_tiers.tune_losses import ROOT, TIER_LABELS, fixed_cutoffs


def validation_rates(directory, protocol, levels):
    _, errors = replay_split(directory, protocol, "validation")
    return 1 - np.stack([errors[levels == tier].mean(0) for tier in range(protocol["class_count"])])


def describe(directory, rates, weights, step):
    gaps = np.ptp(rates, axis=0)
    row = {"trial": directory.name, "update_step": step, "max_gap_pp": 100 * gaps.max()}
    for i, metric in enumerate(("top1", "top2")):
        row[f"{metric}_gap_pp"] = 100 * gaps[i]
        row[f"{metric}_macro_pct"] = 100 * rates[:, i].mean()
        row[f"{metric}_worst_pct"] = 100 * rates[:, i].min()
        row.update({f"tier{tier}_{metric}_pct": 100 * accuracy[i] for tier, accuracy in enumerate(rates)})
    row.update({f"tier{tier}_weight": float(weight) for tier, weight in enumerate(weights)})
    return row


def queue_trial(pool, directory, protocol):
    from experiments.fastgs_six_class_head_capacity import run as baseline

    (directory / "logs").mkdir(parents=True)
    (directory / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return [pool.submit(baseline.fit, baseline.BASELINE, seed, directory,
                        training_loss_weights=protocol["training_loss_weights"],
                        focal_gamma=protocol.get("focal_gamma", 0.0)) for seed in protocol["seeds"]]


def selection_key(row):
    return row["max_gap_pp"], -row["top1_worst_pct"] - row["top2_worst_pct"]


def search(output, rounds, gap_target):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    common = prepare_study(fixed_cutoffs, upper_inclusive=True)
    data = baseline.DATA
    levels = data["levels"][data["indices"]["validation"]].numpy()
    counts = np.asarray(common["train_class_counts"], dtype=np.float64)
    frequencies = counts / counts.sum()
    start = ROOT / "6-classes-weighted"
    original = json.loads((start / "protocol.json").read_text())
    for key in ("feature_identity", "split_objects", "db_cutoffs", "seeds", "upper_inclusive"):
        if original[key] != common[key]:
            raise ValueError(f"Initial inverse-frequency run differs in {key}.")
    best_directory = start
    best_rates = validation_rates(start, original, levels)
    best_weights = np.asarray(original["training_loss_weights"], dtype=np.float64)
    rows = [describe(start, best_rates, best_weights, 0)]
    best = rows[0]
    step = 2.0
    print(f"Starting validation gaps: {best['top1_gap_pp']:.1f} pp top-1, "
          f"{best['top2_gap_pp']:.1f} pp top-2", flush=True)

    with ProcessPoolExecutor(max_workers=2 * len(common["seeds"]),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        for round_number in range(1, rounds + 1):
            if best["max_gap_pp"] <= gap_target:
                break
            rank_gaps = np.ptp(best_rates, axis=0)
            # The larger gap contributes more to the update. A below-average
            # tier gets a larger relative loss weight on the next round.
            deficits = (best_rates.mean(0) - best_rates) @ (rank_gaps / rank_gaps.sum())
            trials = []
            for trial_index, update_step in enumerate((step, 2 * step), start=1):
                raw_weights = best_weights * np.exp(update_step * deficits)
                weights = (raw_weights / (frequencies @ raw_weights)).astype(np.float32)
                directory = output / f"round-{round_number:02d}-{trial_index}"
                protocol = {**common, "class_weighting": "validation_tier_balance",
                            "training_loss_weights": weights.tolist(), "update_step": update_step,
                            "parent": best_directory.name, "loss_label": "tier-balanced weights"}
                pending = queue_trial(pool, directory, protocol)
                trials.append((directory, protocol, weights, pending))

            previous = best_directory
            for directory, protocol, weights, pending in trials:
                baseline.write_csv(directory / "validation_by_seed.csv", [fit.result() for fit in pending])
                rates = validation_rates(directory, protocol, levels)
                row = describe(directory, rates, weights, protocol["update_step"])
                rows.append(row)
                print(f"{directory.name}: validation gaps {row['top1_gap_pp']:.1f} / "
                      f"{row['top2_gap_pp']:.1f} pp", flush=True)
                if selection_key(row) < selection_key(best):
                    best_directory, best_rates, best_weights, best = directory, rates, weights, row
            if best_directory == previous:
                step *= .5
            baseline.write_csv(output / "validation_search.csv", rows)

    finalize(output, best_directory, best, gap_target, levels, already_scored=(best_directory == start))


def finalize(output, directory, best, gap_target, levels, *, already_scored):
    selection = {"selected": os.path.relpath(directory, ROOT), "target_gap_pp": gap_target,
                 "criterion": "Minimize the larger of the validation top-1 and top-2 tier gaps",
                 "validation_class_counts": np.bincount(levels).tolist(), "validation_result": best}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    if not already_scored:
        score_test(directory, json.loads((directory / "protocol.json").read_text()))


def refine(output, source, gap_target):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    common = prepare_study(fixed_cutoffs, upper_inclusive=True)
    data = baseline.DATA
    levels = data["levels"][data["indices"]["validation"]].numpy()
    frequencies = np.asarray(common["train_class_counts"], dtype=np.float64)
    frequencies /= frequencies.sum()
    with (source / "validation_search.csv").open(newline="") as stream:
        rows = [{key: value if key == "trial" else float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    parents = sorted((row for row in rows if row["trial"].startswith("round-")), key=selection_key)[:2]
    best_directory = source / parents[0]["trial"]
    best = parents[0]
    candidates = []
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork")) as pool:
        for parent in parents:
            previous = json.loads((source / parent["trial"] / "protocol.json").read_text())
            for key in ("feature_identity", "split_objects", "db_cutoffs", "seeds", "upper_inclusive"):
                if previous[key] != common[key]:
                    raise ValueError(f"Refinement parent differs in {key}.")
            directions = np.zeros((2, common["class_count"]))
            for i, metric in enumerate(("top1", "top2")):
                rates = [parent[f"tier{tier}_{metric}_pct"] for tier in range(common["class_count"])]
                directions[i, np.argmin(rates)] = 1
                directions[i, np.argmax(rates)] = -1
            for i, steps in enumerate(((.15, 0), (.30, 0), (.30, .12)), start=1):
                raw_weights = np.asarray(previous["training_loss_weights"]) * np.exp(np.asarray(steps) @ directions)
                weights = (raw_weights / (frequencies @ raw_weights)).astype(np.float32)
                directory = output / f"{parent['trial']}-target-{i}"
                protocol = {**common, "class_weighting": "validation_tier_balance",
                            "training_loss_weights": weights.tolist(), "targeted_log_steps": steps,
                            "parent": parent["trial"], "loss_label": "tier-balanced weights"}
                candidates.append((directory, protocol, weights, queue_trial(pool, directory, protocol)))
        for directory, protocol, weights, pending in candidates:
            baseline.write_csv(directory / "validation_by_seed.csv", [fit.result() for fit in pending])
            rates = validation_rates(directory, protocol, levels)
            row = describe(directory, rates, weights, protocol["targeted_log_steps"][0])
            rows.append(row)
            print(f"{directory.name}: validation gaps {row['top1_gap_pp']:.1f} / "
                  f"{row['top2_gap_pp']:.1f} pp", flush=True)
            if selection_key(row) < selection_key(best):
                best_directory, best = directory, row
    baseline.write_csv(output / "validation_search.csv", rows)
    finalize(output, best_directory, best, gap_target, levels, already_scored=(best_directory.parent == source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "6-classes-balanced-errors")
    parser.add_argument("--refine-from", type=Path, help="Refine the two best validation settings from a prior search.")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--gap-target", type=float, default=10.0, help="Validation tier gap target in points.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true", help="Train and score without rendering.")
    mode.add_argument("--plot-only", action="store_true", help="Render the selected configuration.")
    args = parser.parse_args()
    if not args.plot_only and args.refine_from:
        refine(args.output, args.refine_from, args.gap_target)
    elif not args.plot_only:
        search(args.output, args.rounds, args.gap_target)
    if not args.fit_only:
        selected = json.loads((args.output / "selection.json").read_text())["selected"]
        render(ROOT / selected, TIER_LABELS)


if __name__ == "__main__":
    main()
