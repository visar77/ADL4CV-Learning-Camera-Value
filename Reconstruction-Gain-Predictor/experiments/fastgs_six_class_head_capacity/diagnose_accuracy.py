"""Audit class errors and train/test accuracy using the saved head checkpoints."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from run import BASELINE, DATA, SEEDS, STAGES, build_head, name, prepare


def accuracy(probabilities, levels):
    ranked = (-probabilities).argsort(axis=2, kind="stable")
    top1 = ranked[:, :, 0] == levels
    top2 = (ranked[:, :, :2] == levels[None, :, None]).any(axis=2)
    return {"top1": float(top1.mean()), "top2": float(top2.mean())}


def grouped_accuracy(probabilities, levels, groups):
    return [{"group": label, "actions": len(indices),
             **accuracy(probabilities[:, indices], levels[indices])}
            for label, indices in groups.items() if len(indices)]


@torch.no_grad()
def replay(output, protocol):
    result = {}
    checkpoint_dir = output / "checkpoints"
    for stage in STAGES:
        for widths in stage:
            head = name(widths)
            model = build_head(DATA["features"].shape[1], widths).eval()
            parts = defaultdict(list)
            for seed in SEEDS:
                checkpoint = torch.load(checkpoint_dir / f"{head}-seed{seed}.pt", weights_only=True)
                model.load_state_dict(checkpoint["model"])
                for partition in protocol["samples"]:
                    indices = DATA["indices"][partition]
                    parts[partition].append(model(DATA["features"][indices]).softmax(1).numpy())
            result[head] = {partition: np.stack(runs) for partition, runs in parts.items()}
    return result


def error_report(data):
    indices = DATA["indices"]["test"]
    levels = DATA["levels"][indices].numpy()
    gains = DATA["gains"][indices].numpy()
    samples = [DATA["samples"][i] for i in indices]
    cutoffs = DATA["calibration"].cutoffs.numpy()
    baseline = data[name(BASELINE)]["test"]
    predictions = baseline.argmax(axis=2)
    distance = np.abs(predictions - levels)
    ensemble = baseline.mean(axis=0, keepdims=True)
    confusion = sum(np.bincount(6 * levels + pred, minlength=36).reshape(6, 6)
                    for pred in predictions)

    boundaries = np.abs(gains[:, None] - cutoffs).min(axis=1)
    margin_groups = {"at most 0.05 dB": np.flatnonzero(boundaries <= .05),
                     "0.05 to 0.15 dB": np.flatnonzero((boundaries > .05) & (boundaries <= .15)),
                     "over 0.15 dB": np.flatnonzero(boundaries > .15)}
    view_groups = defaultdict(list)
    object_groups = defaultdict(list)
    repeats = Counter()
    crossed = 0
    for i, sample in enumerate(samples):
        view_groups[len(sample.context_poses)].append(i)
        object_groups[sample.scene_id].append(i)
        measured = sample.observed_gains
        repeats[len(measured)] += 1
        if len(measured) > 1:
            tiers = DATA["calibration"].levels(torch.tensor(measured))
            crossed += int(tiers.min() != tiers.max())

    object_rows = grouped_accuracy(baseline, levels, object_groups)
    baseline_metrics = accuracy(baseline, levels)
    priors = defaultdict(lambda: np.zeros(6, dtype=int))
    for i in DATA["indices"]["train"]:
        priors[len(DATA["samples"][i].context_poses)][int(DATA["levels"][i])] += 1
    fallback = sum(priors.values())
    view_prior = np.stack([priors.get(len(sample.context_poses), fallback) for sample in samples])
    tier_groups = {i: np.flatnonzero(levels == i) for i in range(6)}
    test = len(indices)
    return {
        "test_actions": test, "seed_count": len(SEEDS), "db_cutoffs": cutoffs.tolist(),
        "baseline_test": baseline_metrics,
        "baseline_test_mean_correct_actions": {metric: value * test for metric, value in baseline_metrics.items()},
        "additional_correct_actions_to_target": {"top1_at_70_percent": int(np.ceil(.7 * test - baseline_metrics["top1"] * test)),
                                                "top2_at_90_percent": int(np.ceil(.9 * test - baseline_metrics["top2"] * test))},
        "baseline_ensemble_test": accuracy(ensemble, levels),
        "training_base_view_count_prior_test": accuracy(view_prior[None, :, :], levels),
        "top1_mistakes_one_tier_away_fraction": float((distance == 1).sum() / (distance != 0).sum()),
        "within_one_tier_accuracy": float((distance <= 1).mean()),
        "test_confusion_sum_over_seeds": confusion.tolist(),
        "by_true_tier": grouped_accuracy(baseline, levels, tier_groups),
        "middle_tiers": accuracy(baseline[:, (levels >= 2) & (levels <= 4)], levels[(levels >= 2) & (levels <= 4)]),
        "cutoff_distance_within_tier": {
            tier: grouped_accuracy(baseline, levels, {"at most 0.05 dB": indices[boundaries[indices] <= .05],
                                                       "over 0.05 dB": indices[boundaries[indices] > .05]})
            for tier, indices in tier_groups.items()
        },
        "by_distance_to_cutoff": grouped_accuracy(baseline, levels, margin_groups),
        "by_base_view_count": grouped_accuracy(baseline, levels, dict(sorted(view_groups.items()))),
        "test_object_top1_percentiles": np.quantile([row["top1"] for row in object_rows], [.25, .5, .75]).tolist(),
        "labeled_observations_per_action": dict(repeats),
        "repeated_labels_that_cross_a_tier": crossed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.results / "protocol.json").read_text())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory() as temp:
        prepare(args.results / "protocol.json", Path(temp))
    data = replay(args.results, protocol)

    rows = []
    for head, splits in data.items():
        for partition, probabilities in splits.items():
            levels = DATA["levels"][DATA["indices"][partition]].numpy()
            rows.append({"head": head, "partition": partition, "actions": len(levels),
                         **accuracy(probabilities, levels)})
    with (args.results / "test.csv").open(newline="") as stream:
        saved = {row["head"]: row for row in csv.DictReader(stream)}
    for row in rows:
        if row["partition"] == "test":
            original = saved[row["head"]]
            assert np.isclose(row["top1"], float(original["accuracy"]), rtol=0, atol=1e-7)
            assert np.isclose(row["top2"], float(original["top2_accuracy"]), rtol=0, atol=1e-7)

    report = {"fit_and_generalization": rows, **error_report(data)}
    target = args.results / "accuracy_diagnostics.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified the saved test scores and wrote {target}.")


if __name__ == "__main__":
    main()
