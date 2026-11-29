"""Score matched held-out predictions and paired differences across loss functions."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from analyze_ordinal import Stats, calibration_for_fold, score_slate
from summarize import read_csv, write_csv


HERE = Path(__file__).resolve().parent
METHODS = ("ordinal_bce", "ordered_ce", "softmax_ce")
METRICS = ("mae_db", "regret_db", "spearman", "median_accuracy", "mode_accuracy", "tier_mae",
           "ranked_probability_score", "nll")


def metrics(stats, scale):
    row = stats.report()
    totals = stats.totals
    row.update(
        median_accuracy=row.pop(f"accuracy_{scale}"),
        tier_mae=row.pop(f"tier_mae_{scale}"),
        macro_recall=row.pop(f"macro_recall_{scale}"),
        zero_support=row.pop(f"zero_support_{scale}"),
        zero_predicted=row.pop(f"zero_predicted_{scale}"),
        zero_recall=row.pop(f"zero_recall_{scale}"),
        nll=totals["nll"] / totals["n"],
        mode_accuracy=totals["mode_correct"] / totals["n"],
        expected_db_rank_regret=totals["expected_db_regret"] / totals["slates"] if totals["slates"] else None,
    )
    return row


def group_stats(records, heldout, scale, levels, reps, gains, slates):
    ids = [int(r["action"]) for r in records]
    if ids != heldout:
        raise ValueError("Predictions do not match the held-out actions and ordering.")
    p = np.array([[float(r[f"p{i}"]) for i in range(scale + 1)] for r in records])
    tier_score = np.array([float(r["expected_tier"]) for r in records])
    gain_score = np.array([float(r["expected_gain_db"]) for r in records])
    median = np.array([int(r["median"]) for r in records])
    mode = p.argmax(1)
    actual = gains[ids]
    true_class = levels[ids]
    cdf = p.cumsum(axis=1)[:, :-1]
    measured_cdf = true_class[:, None] <= np.arange(scale)
    rps = ((cdf - measured_cdf) ** 2).mean(1)
    nll = -np.log(p[np.arange(len(ids)), true_class].clip(1e-12))
    if not (np.isfinite(p).all() and np.allclose(p.sum(1), 1., atol=1e-6)
            and (p >= 0).all() and np.allclose(p @ np.arange(scale + 1), tier_score, atol=2e-6)
            and np.allclose(p @ reps, gain_score, atol=2e-6)
            and np.array_equal((cdf <= .5).sum(1), median)):
        raise ValueError("Probabilities and decoded outputs are inconsistent.")
    scenes = defaultdict(Stats)
    for (scene, _), positions in slates.items():
        ix = np.array(positions)
        stats = score_slate(actual[ix], tier_score[ix], gain_score[ix], {scale: true_class[ix]},
                            {scale: median[ix]}, rps[ix])
        stats.totals.update(nll=float(nll[ix].sum()), mode_correct=int((mode[ix] == true_class[ix]).sum()))
        if len(ix) >= 2:
            winner = gain_score[ix] == max(gain_score[ix])
            stats.totals["expected_db_regret"] += float(max(actual[ix]) - actual[ix][winner].mean())
        scenes[scene].add(stats)
    return scenes


def paired(per_scene):
    comparison = (("ordinal_bce", "ordered_ce"), ("ordinal_bce", "softmax_ce"), ("ordered_ce", "softmax_ce"))
    random = np.random.default_rng(77)
    output = []
    for (protocol, scale, head), sources in sorted(per_scene.items()):
        for before, after in comparison:
            a, b = sources[before], sources[after]
            if a.keys() != b.keys():
                raise ValueError("Paired scores must have the same test objects.")
            for key in METRICS:
                values = np.array([b[scene][key] - a[scene][key] for scene in sorted(a)
                                   if a[scene][key] is not None and b[scene][key] is not None])
                low, high = np.quantile(random.choice(values, size=(10000, len(values))).mean(1), [.025, .975])
                output.append({"protocol": protocol, "scale": scale, "head": head, "metric": key,
                               "before": before, "after": after, "objects": len(values),
                               "delta": float(values.mean()), "p025": low, "p975": high})
    return output


def aggregate(output, ordinal_path):
    rows = json.loads((ordinal_path / "action_index.json").read_text())
    gains = np.array([r["gain_db"] for r in rows])
    splits = json.loads((output / "splits.json").read_text())
    prior_splits = json.loads((ordinal_path / "splits.json").read_text())
    receipt = json.loads((output / "completion.json").read_text())
    all_fits, fold_results, evaluated, selections = [], [], defaultdict(Stats), []
    observations = 0
    for stem, spec in splits.items():
        protocol, fold = stem.rsplit("_", 1)
        if spec != next(s for s in prior_splits[stem] if s["size"] == "full"):
            raise ValueError(f"Saved split changed for {stem}.")
        path = output / "folds" / stem
        source = ordinal_path / "folds" / stem / "calibration.json"
        calibration = json.loads(source.read_text())
        _, levels, _ = calibration_for_fold(source, {("full", 0): spec}, gains)
        specs = {(r["method"], int(r["scale"]), r["head"]): r for r in read_csv(path / "fits.csv")}
        all_fits.extend({"protocol": protocol, "fold": fold, **r} for r in specs.values())
        heldout = spec["test"]
        slates = defaultdict(list)
        for index, action in enumerate(heldout):
            a = rows[action]
            slates[a["scene"], a["experiment"]].append(index)
        best = {}
        for (method, scale, head), details in sorted(specs.items(), key=lambda item: float(item[1]["validation_rps"])):
            if head.startswith("lvsm"):
                best.setdefault((method, scale), head)
        selections.extend({"protocol": protocol, "fold": fold, "method": m, "scale": k, "head": head}
                          for (m, k), head in best.items())
        groups = defaultdict(list)
        with gzip.open(path / "predictions.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                groups[(row["method"], int(row["scale"]), row["head"])].append(row)
        if specs.keys() != groups.keys() or len(groups) != 24:
            raise ValueError(f"Incomplete fold predictions for {stem}.")
        for (method, scale, head), predicted in groups.items():
            class_means = np.array(calibration["scales"][str(scale)]["db_representatives"])
            by_scene = group_stats(predicted, heldout, scale, levels[scale], class_means, gains, slates)
            observations += len(predicted)
            fold_stats = Stats()
            for scene, result in by_scene.items():
                fold_stats.add(result)
                evaluated[protocol, scale, head, method, scene].add(result)
                if best[method, scale] == head:
                    evaluated[protocol, scale, "validation_selected", method, scene].add(result)
            fold_results.append({"protocol": protocol, "fold": fold, **specs[method, scale, head],
                                 **metrics(fold_stats, scale)})
    if receipt["model_fits"] != len(all_fits):
        raise ValueError("Fit inventory does not match the run receipt.")
    per_scene, overall, confusion = defaultdict(lambda: defaultdict(dict)), defaultdict(Stats), []
    object_rows = []
    for (protocol, scale, head, method, scene), stats in evaluated.items():
        values = metrics(stats, scale)
        per_scene[protocol, scale, head][method][scene] = values
        overall[protocol, scale, head, method].add(stats)
        object_rows.append({"protocol": protocol, "scale": scale, "head": head,
                            "method": method, "object": scene, **values})
    summary = []
    for (protocol, scale, head, method), stats in sorted(overall.items()):
        group = per_scene[protocol, scale, head][method]
        if len(group) != 34 or stats.totals["n"] != 3400:
            raise ValueError(f"Out-of-fold action coverage changed for {protocol}, {scale}, {head}, {method}.")
        row = metrics(stats, scale)
        rho = [r["spearman"] for r in group.values() if r["spearman"] is not None]
        row["spearman"] = float(np.mean(rho)) if rho else None
        identity = {"protocol": protocol, "scale": scale, "head": head, "method": method}
        summary.append({**identity, **row})
        confusion.extend({**identity, "measured_tier": a, "median_tier": b, "actions": n}
                         for (a, b), n in np.ndenumerate(stats.confusion[scale]))
    for filename, records in (
        ("comparison.csv", summary), ("paired_comparisons.csv", paired(per_scene)), ("per_object.csv", object_rows),
        ("fold_metrics.csv", fold_results), ("selected_heads.csv", selections), ("confusion.csv", confusion),
    ):
        write_csv(output / filename, records)
    audit = {"held_out_predictions_checked": observations, "validation_selected_folds": len(selections),
             "paired_method_rows": len(summary), "training_only_calibrations_checked": len(splits) * 2}
    (output / "analysis_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--ordinal-results", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    aggregate(args.results, args.ordinal_results)
