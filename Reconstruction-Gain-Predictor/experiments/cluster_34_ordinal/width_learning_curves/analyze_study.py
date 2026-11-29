"""Audit held-out predictions and calculate learning curves and paired changes."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from analyze_ordinal import calibration_for_fold, score_slate
from summarize import write_csv


HERE = Path(__file__).resolve().parent
METRICS = ("accuracy", "within_one", "spearman", "regret_db")
SIZES = ("4", "9", "14", "full")
WIDTHS = (32, 128)
LOSSES = ("softmax_ce", "categorical_ordinal_bce")


def score_group(data, ids, slates, truth, gains):
    if [int(row["action"]) for row in data] != ids:
        raise ValueError("Saved action order differs from the test split.")
    probabilities = np.array([[float(row[f"p{k}"]) for k in range(11)] for row in data])
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(1), 1, atol=1e-6)):
        raise ValueError("Invalid class probabilities.")
    expected_tier = probabilities @ np.arange(11)
    errors = np.abs(probabilities.argmax(1) - truth[ids])
    scenes = defaultdict(list)
    for (scene, _), positions in slates.items():
        ix = np.asarray(positions)
        stats = score_slate(gains[ids][ix], expected_tier[ix], None, {}, {}, None).report()
        scenes[scene].append([np.mean(errors[ix] == 0), np.mean(errors[ix] <= 1),
                              stats["spearman"], stats["regret_db"]])
    for scene, values in scenes.items():
        if len(values) != 10 or not np.isfinite(np.array(values, dtype=float)).all():
            raise ValueError(f"Expected ten contexts with defined metrics for {scene}.")
    return {scene: np.mean(values, axis=0) for scene, values in scenes.items()}


def aggregate(output, ordinal):
    rows = json.loads((ordinal / "action_index.json").read_text())
    gains = np.array([row["gain_db"] for row in rows])
    groups = defaultdict(list)
    splits = json.loads((output / "splits.json").read_text())
    prior = json.loads((ordinal / "splits.json").read_text())
    source_tests = set()
    observations = fits = 0
    for stem, specs in splits.items():
        variants = {(s["size"], s["repeat"]): s for s in specs}
        archived = [s for s in prior[stem] if s["size"] in SIZES and s["repeat"] < 3]
        if specs != archived:
            raise ValueError(f"Changed object splits for {stem}.")
        calibration = ordinal / "folds" / stem / "calibration.json"
        _, levels, _ = calibration_for_fold(calibration, variants, gains)
        ids = variants["full", 0]["test"]
        if source_tests.intersection(ids):
            raise ValueError("An action appears in multiple held-out folds.")
        source_tests.update(ids)
        slates = defaultdict(list)
        for position, action in enumerate(ids):
            slates[rows[action]["scene"], rows[action]["experiment"]].append(position)
        folder = output / "folds" / stem
        predictions = defaultdict(list)
        with gzip.open(folder / "predictions.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                predictions[row["size"], int(row["repeat"]), int(row["width"]), row["loss"]].append(row)
        expected = {(size, repeat, width, loss) for size, repeat in variants
                    for width in WIDTHS for loss in LOSSES}
        if predictions.keys() != expected:
            raise ValueError(f"Incomplete prediction matrix in {stem}.")
        for (size, repeat, width, loss), data in predictions.items():
            observations += len(data)
            fits += 1
            for scene, metrics in score_group(data, ids, slates, levels[10], gains).items():
                groups[size, width, loss, scene].append(metrics)
    receipt = json.loads((output / "completion.json").read_text())
    if source_tests != set(range(len(rows))) or fits != receipt["model_fits"]:
        raise ValueError("Prediction coverage differs from the completed fits.")
    per_object = defaultdict(dict)
    object_rows = []
    for (size, width, loss, scene), values in sorted(groups.items()):
        if len(values) != (1 if size == "full" else 3):
            raise ValueError(f"Missing draw for {size}, {width}, {loss}, {scene}.")
        average = np.mean(values, axis=0)
        per_object[size, width, loss][scene] = average
        object_rows.append({"size": size, "width": width, "loss": loss, "object": scene,
                            "draws": len(values), **dict(zip(METRICS, average, strict=True))})
    all_scenes = sorted({row["scene"] for row in rows})
    if any(sorted(values) != all_scenes for values in per_object.values()):
        raise ValueError("Learning curve cells must evaluate the same objects.")
    arrays = {key: np.array([values[scene] for scene in all_scenes]) for key, values in per_object.items()}
    boot = np.random.default_rng(77).integers(len(all_scenes), size=(10000, len(all_scenes)))
    summary, paired = [], []
    for (size, width, loss), values in sorted(arrays.items()):
        summary.append({"size": size, "width": width, "loss": loss, "objects": len(all_scenes),
                        "test_actions_per_draw": len(rows), **dict(zip(METRICS, values.mean(0), strict=True))})

    def add_change(kind, size_before, size_after, width_before, width_after, loss_before, loss_after):
        before = arrays[size_before, width_before, loss_before]
        after = arrays[size_after, width_after, loss_after]
        delta = after - before
        low, high = np.quantile(delta[boot].mean(1), [.025, .975], axis=0)
        for metric, mean, p025, p975 in zip(METRICS, delta.mean(0), low, high, strict=True):
            paired.append({"comparison": kind, "size_before": size_before, "size_after": size_after,
                           "width_before": width_before, "width_after": width_after, "loss_before": loss_before,
                           "loss_after": loss_after, "metric": metric, "delta": mean, "p025": p025, "p975": p975})

    for width in WIDTHS:
        for loss in LOSSES:
            for i, before in enumerate(SIZES):
                for after in SIZES[i + 1:]:
                    add_change("training_size", before, after, width, width, loss, loss)
    for size in SIZES:
        for loss in LOSSES:
            add_change("head_width", size, size, *WIDTHS, loss, loss)
        for width in WIDTHS:
            add_change("training_loss", size, size, width, width, LOSSES[1], LOSSES[0])
    write_csv(output / "learning_curves.csv", summary)
    write_csv(output / "per_object.csv", object_rows)
    write_csv(output / "paired_changes.csv", paired)
    audit = {"model_fits_checked": fits, "held_out_predictions_checked": observations,
             "unique_test_actions": len(source_tests), "objects": len(all_scenes),
             "training_only_calibrations_checked": len(splits)}
    (output / "analysis_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--ordinal-results", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    aggregate(args.results, args.ordinal_results)
