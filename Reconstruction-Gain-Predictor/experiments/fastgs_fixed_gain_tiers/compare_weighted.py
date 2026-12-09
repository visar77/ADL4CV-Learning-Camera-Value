"""Replay the fixed six-tier heads and compare a loss variant to ordinary CE."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from lvsm_features import FeatureStore
from src.data.records import signed_gains
from src.data.splits import load_actions, object_splits
from src.models.heads import FeatureGainHead


@torch.inference_mode()
def replay(directory, protocol, features, levels):
    model = FeatureGainHead(features.shape[1], hidden_dim=32, output_dim=protocol["class_count"]).eval()
    predictions = []
    with (directory / "test_by_seed.csv").open(newline="") as stream:
        published = {int(row["seed"]): row for row in csv.DictReader(stream)}
    for seed in protocol["seeds"]:
        checkpoint = torch.load(directory / "checkpoints" / f"mlp-32-seed{seed}.pt", weights_only=True)
        assert checkpoint["upper_inclusive"] and checkpoint["db_cutoffs"].tolist() == protocol["db_cutoffs"]
        if "training_loss_weights" in protocol:
            np.testing.assert_array_equal(checkpoint["training_loss_weights"].numpy(), protocol["training_loss_weights"])
        assert checkpoint.get("focal_gamma", 0.0) == protocol.get("focal_gamma", 0.0)
        if "training_loss_weights" not in protocol:
            assert checkpoint.get("training_loss_weights") is None
        model.load_state_dict(checkpoint["model"])
        logits = model((features - checkpoint["input_mean"]) / checkpoint["input_std"])
        ranks = np.argsort(-logits.numpy(), axis=1, kind="stable")[:, :2]
        hits = ranks == levels[:, None]
        expected = [float(published[seed][metric]) for metric in ("accuracy", "top2_accuracy")]
        np.testing.assert_allclose([hits[:, 0].mean(), hits.any(1).mean()], expected, rtol=0, atol=1e-7)
        predictions.append(ranks)
    ranks = np.stack(predictions)
    matches = ranks == levels[None, :, None]
    return ranks[:, :, 0], np.stack((matches[:, :, 0], matches.any(2)), axis=-1).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variant_option = parser.add_mutually_exclusive_group()
    variant_option.add_argument("--variant", choices=("weighted", "sqrt-weighted", "focal"), default="weighted")
    variant_option.add_argument("--candidate", type=Path, help="Compare a saved fixed-tier run directly.")
    parser.add_argument("--reference", type=Path, help="Reference run, defaulting to ordinary six-tier CE.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "results"
    reference = args.reference or root / "6-classes"
    variant = args.candidate or root / f"6-classes-{args.variant}"
    label = "candidate" if args.candidate else args.variant.replace("-", "_")
    reference_label = "reference" if args.reference else "unweighted"
    protocols = [json.loads((directory / "protocol.json").read_text()) for directory in (reference, variant)]
    first, second = protocols
    keys = ("dataset", "views_root", "feature_identity", "split_objects", "db_cutoffs", "seeds",
            "epochs", "batch_size", "dropout", "learning_rate", "weight_decay", "scheduler",
            "checkpoint_metric")
    assert all(first[key] == second[key] for key in keys)
    if not args.candidate:
        assert first["label_smoothing"] == second["label_smoothing"]
    samples = load_actions(Path(first["dataset"]), Path(first["views_root"]))
    groups, assignments = object_splits(samples, first["split_seed"])
    assert assignments == first["split_objects"]
    levels = np.searchsorted(first["db_cutoffs"], signed_gains(samples).numpy(), side="left")
    counts = np.bincount(levels[groups["train"]], minlength=first["class_count"])
    np.testing.assert_array_equal(counts, second["train_class_counts"])
    if not args.candidate:
        if args.variant == "focal":
            assert second["focal_gamma"] == 1 and "normalized_class_weights" not in second
        else:
            power = .5 if args.variant == "sqrt-weighted" else 1.0
            assert second.get("inverse_frequency_power", 1.0) == power
            inverse = counts.astype(float) ** -power
            weights = inverse / inverse.sum()
            np.testing.assert_allclose(weights, second["normalized_class_weights"], rtol=1e-12)
            np.testing.assert_allclose(second["training_loss_weights"], weights * counts.sum() / (weights @ counts), rtol=1e-7)

    test = groups["test"]
    levels = levels[test]
    store = FeatureStore(first["features"])
    assert store.identity == first["feature_identity"]
    features = store.matrix([samples[i] for i in test])
    preds_a, hit_a = replay(reference, first, features, levels)
    preds_b, hit_b = replay(variant, second, features, levels)
    objects, scene_index = np.unique([samples[i].scene_id for i in test], return_inverse=True)
    draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
    rows = []
    for tier in ("overall", *range(first["class_count"])):
        selected = np.ones(len(test), dtype=bool) if tier == "overall" else levels == tier
        object_counts = np.bincount(scene_index[selected], minlength=len(objects))
        sampled_counts = object_counts[draws].sum(1)
        valid = sampled_counts > 0
        delta = 100 * (hit_b[selected] - hit_a[selected])
        row = {"tier": tier, "test_actions": int(selected.sum()),
               f"{reference_label}_top1_prediction_pct": None if tier == "overall" else 100 * (preds_a == tier).mean(),
               f"{label}_top1_prediction_pct": None if tier == "overall" else 100 * (preds_b == tier).mean()}
        for i, metric in enumerate(("top1", "top2")):
            sums = np.bincount(scene_index[selected], weights=delta[:, i], minlength=len(objects))
            low, high = np.quantile(sums[draws[valid]].sum(1) / sampled_counts[valid], [.025, .975])
            row.update({f"{reference_label}_{metric}_accuracy_pct": 100 * hit_a[selected, i].mean(),
                        f"{label}_{metric}_accuracy_pct": 100 * hit_b[selected, i].mean(),
                        f"{metric}_delta_pp": delta[:, i].mean(),
                        f"{metric}_delta_95_low_pp": low, f"{metric}_delta_95_high_pp": high})
        rows.append(row)
    with (variant / f"{label}_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Replayed all six fixed-tier checkpoints and wrote the paired comparison.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
