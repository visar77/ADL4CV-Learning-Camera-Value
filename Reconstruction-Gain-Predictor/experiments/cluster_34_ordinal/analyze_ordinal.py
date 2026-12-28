"""Audit saved split membership and summarize paired ordinal/regression outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path

import numpy as np

from prediction_metrics import pearson, rank
from summarize import read_csv, write_csv


HERE = Path(__file__).resolve().parent
SCALES = (5, 10)
PROTOCOLS = ("views", "contexts", "all_objects", "historical_nine")
PARTITIONS = ("train", "validation", "test")
DB_FIELDS = ("mae_db", "regret_db", "spearman", "high_mae_db")
REG_LVSM = {"lvsm_ridge", "lvsm_mlp", "lvsm_pose", "lvsm_context_residual", "lvsm_context_additive"}


@dataclass
class Stats:
    totals: Counter = field(default_factory=Counter)
    confusion: dict = field(default_factory=lambda: {s: np.zeros((s + 1, s + 1), dtype=np.int64) for s in SCALES})

    def add(self, other):
        # Counter.update preserves negative sums, such as signed prediction bias.
        self.totals.update(other.totals)
        for scale in SCALES:
            self.confusion[scale] += other.confusion[scale]

    def report(self):
        c = self.totals

        def ratio(a, b):
            return float(c[a] / c[b]) if c[b] else None

        result = {
            "actions": c["n"], "scored_slates": c["slates"], "spearman_defined_slates": c["defined"],
            "mae_db": ratio("abs", "db"), "rmse_db": ratio("sq", "db"),
            "bias_db": ratio("err", "db"), "context_mean_mae_db": ratio("context_abs", "db_slates"),
            "centered_mae_db": ratio("within_abs", "db_slates"),
            "high_actions": c["high"], "high_mae_db": ratio("high_abs", "high"),
            "high_bias_db": ratio("high_err", "high"),
            "small_actions": c["small"], "small_mae_db": ratio("small_abs", "small"),
            "small_bias_db": ratio("small_err", "small"),
            "spearman": ratio("rho", "defined"), "regret_db": ratio("regret", "slates"),
            "random_regret_db": ratio("random", "slates"), "oracle_gain_db": ratio("oracle", "slates"),
            "selected_gain_db": ratio("selected", "slates"), "top_choice_accuracy": ratio("top", "slates"),
            "ranked_probability_score": ratio("rps", "prob"),
        }
        if result["rmse_db"] is not None:
            result["rmse_db"] **= .5
        if result["random_regret_db"]:
            result["regret_reduction_over_random"] = 1 - result["regret_db"] / result["random_regret_db"]
        for scale, matrix in self.confusion.items():
            supports = matrix.sum(1)
            n = int(supports.sum())
            if not n:
                continue
            correct = matrix.diagonal()
            selected = supports > 0
            absolute = np.abs(np.arange(scale + 1)[:, None] - np.arange(scale + 1))
            result.update({
                f"accuracy_{scale}": float(correct.sum() / n),
                f"macro_recall_{scale}": float((correct[selected] / supports[selected]).mean()),
                f"tier_mae_{scale}": float((matrix * absolute).sum() / n),
                f"tier_mae_normalized_{scale}": float((matrix * absolute).sum() / (n * scale)),
                f"zero_support_{scale}": int(supports[0]),
                f"zero_predicted_{scale}": int(matrix[:, 0].sum()),
                f"zero_recall_{scale}": float(correct[0] / supports[0]) if supports[0] else None,
            })
        return result


def score_slate(gain, score, predicted, true_levels, pred_levels, rps):
    result = Stats()
    c = result.totals
    c["n"] = len(gain)
    if predicted is not None:
        error = predicted - gain
        high, small = gain > 3, (gain > 0) & (gain <= 1)
        c.update(db=len(gain), abs=float(np.abs(error).sum()), sq=float(error @ error), err=float(error.sum()),
                 high=int(high.sum()), high_abs=float(np.abs(error[high]).sum()), high_err=float(error[high].sum()),
                 small=int(small.sum()), small_abs=float(np.abs(error[small]).sum()),
                 small_err=float(error[small].sum()), db_slates=1,
                 context_abs=float(abs(error.mean())), within_abs=float(np.abs(error - error.mean()).mean()))
    if len(gain) >= 2:
        best = score == score.max()
        oracle = float(gain.max())
        selected_gain = float(gain[best].mean())
        c.update(slates=1, regret=oracle - selected_gain, oracle=oracle, selected=selected_gain,
                 random=oracle - float(gain.mean()), top=float(np.mean(gain[best] == oracle)))
        rho = pearson(rank(gain), rank(score))
        if rho is not None:
            c.update(rho=rho, defined=1)
    for scale, predicted_level in pred_levels.items():
        np.add.at(result.confusion[scale], (true_levels[scale], predicted_level), 1)
    if rps is not None:
        c.update(rps=float(rps.sum()), prob=len(gain))
    return result


def calibration_for_fold(path, variants, gains):
    data = json.loads(path.read_text())
    full = next(trial for trial in variants.values() if trial["size"] == "full")
    if data["training_indices"] != full["train"]:
        raise ValueError(f"Calibration used an unexpected partition in {path}.")
    train = set(full["train"])
    if train & (set(full["validation"]) | set(full["test"])):
        raise ValueError(f"Calibration labels overlap the holdout in {path}.")
    positive = np.sort(gains[full["train"]][gains[full["train"]] > 0].astype(np.float32))
    indices = np.rint(np.linspace(0, 1, 11)[1:-1] * len(positive)).astype(int)
    deciles = positive[indices]
    boundaries, labels, audit_rows = {}, {}, []
    for scale in SCALES:
        raw = data["scales"][str(scale)]
        cutoffs = np.array(raw["db_cutoffs"], dtype=np.float32)
        expected = deciles if scale == 10 else deciles[1::2]
        if cutoffs[0] != 0 or not np.array_equal(cutoffs[1:], expected):
            raise ValueError(f"Saved class cutoffs do not match training-only quantiles in {path}.")
        levels = assign_tiers(gains.astype(np.float32), cutoffs)
        boundaries[scale], labels[scale] = cutoffs, levels
        representatives = np.array(raw["db_representatives"])
        for tier, target in enumerate(representatives):
            chosen = gains[full["train"]][levels[full["train"]] == tier]
            expected_target = float(chosen.mean()) if len(chosen) else 0.
            if abs(expected_target - target) > 1e-6:
                raise ValueError(f"Gain representatives do not match training labels in {path}.")
            support = {name: int(np.count_nonzero(levels[full[name]] == tier)) for name in PARTITIONS}
            if any(count != raw["full_partition_support"][name][tier] for name, count in support.items()):
                raise ValueError(f"Saved support was inconsistent in {path}.")
            audit_rows.append({"scale": scale, "tier": tier,
                               "lower_cutoff_db": float(cutoffs[tier - 1]) if tier else None,
                               "upper_cutoff_db": float(cutoffs[tier]) if tier < scale else None,
                               "representative_db": target, **support})
    return boundaries, labels, audit_rows


def assign_tiers(values, cutoffs):
    return np.where(values <= 0, 0, np.searchsorted(cutoffs, values, side="right"))


def choices(fits):
    winners = {}
    for row in sorted((r for r in fits if r["validation_loss"] and r["model"] in REG_LVSM),
                      key=lambda r: (float(r["validation_loss"]), r["model"])):
        key = row["size"], int(row["repeat"]), row["method"]
        winners.setdefault(key, row["model"])
    return winners


def predict_groups(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.pop("size"), int(row.pop("repeat")), row.pop("method"), row.pop("model")
            groups[key].append(row)
    return groups


def scope_slate_stats(test_rows, action_indices, gain, boundaries, levels, slate_indices, full, novel):
    score = np.array([float(row["score"]) for row in test_rows])
    predicted = (np.array([float(row["gain_db"]) for row in test_rows])
                 if test_rows[0]["gain_db"] else None)
    rps = np.array([float(row["rps"]) for row in test_rows]) if test_rows[0]["rps"] else None
    pred_levels = {s: np.array([int(row[f"pred_{s}"]) for row in test_rows])
                   for s in SCALES if test_rows[0][f"pred_{s}"]}
    if rps is None and predicted is not None:
        for s, predicted_level in pred_levels.items():
            if not np.array_equal(predicted_level, assign_tiers(predicted.astype(np.float32), boundaries[s])):
                raise ValueError("Binned regression predictions do not match the saved calibration.")
    if rps is not None and (not np.isfinite(rps).all() or (rps < 0).any() or (rps > 1 + 1e-6).any()):
        raise ValueError("Ranked probability scores must be finite and in [0, 1].")
    if not np.isfinite(score).all() or (predicted is not None and not np.isfinite(predicted).all()):
        raise ValueError("Nonfinite held-out scores.")
    if any((v < 0).any() or (v > s).any() for s, v in pred_levels.items()):
        raise ValueError("A predicted tier is outside its calibrated scale.")
    actual = gain[action_indices]
    truth = {scale: values[action_indices] for scale, values in levels.items()}
    scenes, stage, unseen = defaultdict(Stats), defaultdict(Stats), Stats()

    def measure(ix):
        return score_slate(actual[ix], score[ix], predicted[ix] if predicted is not None else None,
                           {s: truth[s][ix] for s in SCALES}, {s: pred[ix] for s, pred in pred_levels.items()},
                           rps[ix] if rps is not None else None)

    for scene, view_count, indices in slate_indices:
        stats = measure(indices)
        scenes[scene].add(stats)
        if full:
            band = "2–5" if view_count <= 5 else "6–9" if view_count <= 9 else "10–15"
            stage[band].add(stats)
        if novel is not None:
            unseen_indices = indices[novel[indices]]
            if len(unseen_indices):
                unseen.add(measure(unseen_indices))
    return scenes, stage, unseen


def aggregate(output):
    rows = json.loads((output / "action_index.json").read_text())
    splits = json.loads((output / "splits.json").read_text())
    completion = json.loads((output / "completion.json").read_text())
    gains = np.array([row["gain_db"] for row in rows])
    fold_rows, support, cutoffs, all_fits, oracle_tier_rows = [], [], [], [], []
    pooled = defaultdict(Stats)
    pooled_stages = defaultdict(Stats)
    pooled_novel = defaultdict(Stats)
    subset_folds = []
    checked = 0
    for name, settings in splits.items():
        protocol, fold = name.rsplit("_", 1)
        variants = {(item["size"], item["repeat"]): item for item in settings}
        folder = output / "folds" / name
        reference, val, test = (set(settings[-1][part]) for part in PARTITIONS)
        if reference & val or reference & test or val & test:
            raise ValueError(f"Mixed training, validation or test rows in {name}.")
        support.extend(read_csv(folder / "label_support.csv"))
        fits = read_csv(folder / "fits.csv")
        registration = {(f["size"], int(f["repeat"]), f["method"], f["model"]): f for f in fits}
        all_fits.extend(fits)
        winners = choices(fits)
        boundaries, levels, calibration = calibration_for_fold(folder / "calibration.json", variants, gains)
        cutoffs.extend({"protocol": protocol, "fold": fold, **row} for row in calibration)
        slate_index = defaultdict(list)
        ids = settings[-1]["test"]
        for i, idx in enumerate(ids):
            row = rows[idx]
            slate_index[row["scene"], row["experiment"], row["base_views"]].append(i)
        slates = [(scene, views, np.array(indices)) for (scene, _, views), indices in slate_index.items()]
        known_rgb = {(rows[idx]["scene"], cam) for idx in reference | val
                     for cam in rows[idx]["train_indices"] if cam != rows[idx]["candidate_index"]}
        novel = np.array([(rows[idx]["scene"], rows[idx]["candidate_index"]) not in known_rgb for idx in ids]
                         ) if protocol == "views" else None
        for scale, values in levels.items():
            targets = values[ids]
            for scene, _, local in slates:
                if len(local) < 2:
                    continue
                slate_targets = targets[local]
                top = slate_targets == slate_targets.max()
                slate_gain = gains[np.asarray(ids)[local]]
                oracle_tier_rows.append({
                    "protocol": protocol, "fold": fold, "scale": scale, "scene": scene,
                    "actions": len(local), "unique_tiers": len(set(slate_targets)),
                    "top_tier_ties": int(top.sum()),
                    "tier_only_oracle_regret_db": float(slate_gain.max() - slate_gain[top].mean()),
                })
        predictions = predict_groups(folder / "predictions.csv.gz")
        if predictions.keys() != registration.keys():
            raise ValueError(f"Saved predictions and fit inventory disagree for {name}.")
        for key, predicted in predictions.items():
            size, repeat, method, model = key
            setting = variants[size, repeat]
            indices = [int(r["action"]) for r in predicted]
            if indices != ids or indices != setting["test"] or set(setting["train"]) & (val | test):
                raise ValueError(f"Prediction membership or leakage error for {name}, {key}.")
            checked += len(indices)
            scenes, stages, unseen = scope_slate_stats(predicted, indices, gains, boundaries, levels,
                                                      slates, size == "full", novel)
            fold_stats = Stats()
            for stats in scenes.values():
                fold_stats.add(stats)
            identity = {"protocol": protocol, "fold": fold, "size": size, "repeat": repeat,
                        "method": method, "model": model}
            fold_rows.append({**identity, "validation_loss": registration[key]["validation_loss"],
                              **fold_stats.report()})
            if size == "9" and protocol == "all_objects" and model == "lvsm_pose":
                train_gain = np.array(gains[setting["train"]])
                test_gain = gains[setting["test"]]
                grid = np.linspace(0, 1, 401)
                subset_folds.append({**identity, "validation_loss": registration[key]["validation_loss"],
                                     "training_objects": " | ".join(sorted({rows[i]["scene"] for i in setting["train"]})),
                                     "train_gain_q95": float(np.quantile(train_gain, .95)),
                                     "test_gain_q95": float(np.quantile(test_gain, .95)),
                                     "train_share_above_3_db": float((train_gain > 3).mean()),
                                     "test_share_above_3_db": float((test_gain > 3).mean()),
                                     "gain_wasserstein_db": float(np.abs(np.quantile(train_gain, grid)
                                                                          - np.quantile(test_gain, grid)).mean()),
                                     **fold_stats.report()})
            if repeat >= 3:
                continue
            aliases = [model]
            if winners.get((size, repeat, method)) == model:
                aliases.append("lvsm_validation_selected")
            for alias in aliases:
                for scene, stats in scenes.items():
                    pooled[protocol, size, method, alias, scene].add(stats)
                for stage, stats in stages.items():
                    pooled_stages[protocol, size, method, alias, stage].add(stats)
                if size == "full" and novel is not None:
                    pooled_novel[method, alias].add(unseen)

    write_csv(output / "fold_metrics.csv", fold_rows)
    write_csv(output / "fit_inventory.csv", all_fits)
    write_csv(output / "label_support.csv", support)
    write_csv(output / "calibration_audit.csv", cutoffs)
    write_csv(output / "same_size_subsets.csv", subset_folds)
    write_csv(output / "tier_resolution.csv", oracle_tier_rows)
    per_object, ordered, confusion = aggregate_scenes(pooled)
    write_csv(output / "per_object.csv", per_object)
    write_csv(output / "comparison.csv", ordered)
    write_csv(output / "confusion_matrices.csv", confusion)
    write_csv(output / "by_base_view_count.csv", [
        {"protocol": p, "size": z, "method": t, "model": m, "base_views": b, **s.report()}
        for (p, z, t, m, b), s in pooled_stages.items()
    ])
    write_csv(output / "view_split_unseen_query_rgb.csv", [
        {"method": t, "model": m, **s.report()} for (t, m), s in pooled_novel.items()
    ])
    write_csv(output / "paired_comparisons.csv", paired_rows(per_object))
    oldest = HERE.parent / "cached_gain_generalization/results"
    historical_rows(output, oldest)
    receipt = {"held_out_predictions_checked": checked, "model_evaluations": len(all_fits),
               "ordinal_fits": sum(row["method"].startswith("ordinal") for row in all_fits),
               "training_subsets": completion["completed_training_subsets"],
               "calibrations_checked": len(splits) * len(SCALES)}
    (output / "analysis_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return ordered


def aggregate_scenes(pooled):
    per_scene, order, confusion = [], [], []
    by_method = defaultdict(list)
    for (protocol, size, method, model, scene), values in sorted(pooled.items()):
        key = protocol, size, method, model
        result = values.report()
        by_method[key].append((values, result))
        per_scene.append({"protocol": protocol, "size": size, "method": method, "model": model,
                          "scene": scene, **result})
    for (protocol, size, method, model), items in sorted(by_method.items()):
        identity = {"protocol": protocol, "size": size, "method": method, "model": model}
        summary = Stats()
        for stats, _ in items:
            summary.add(stats)
        metrics = summary.report()
        correlations = [r["spearman"] for _, r in items if r["spearman"] is not None]
        # Correlation weights objects equally, consistent with the archived studies.
        metrics["spearman"] = float(np.mean(correlations)) if correlations else None
        order.append({**identity, "test_objects": len(items), **metrics})
        if size == "full":
            confusion.extend({**identity, "scale": scale, "class": a, "predicted_class": b,
                              "actions": int(count)}
                             for scale, matrix in summary.confusion.items() if matrix.sum()
                             for (a, b), count in np.ndenumerate(matrix))
    return per_scene, order, confusion


def paired_rows(per_object):
    by_target = defaultdict(dict)
    for row in per_object:
        by_target[row["protocol"], row["size"], row["method"], row["model"]][row["scene"]] = row
    rng = np.random.default_rng(521)
    output = []
    for akey, first in sorted(by_target.items()):
        protocol, size, method, model = akey
        comparisons = []
        if size == "full":
            if method == "regression":
                comparisons.extend((protocol, size, target, model) for target in ("ordinal_5", "ordinal_10"))
            if method == "ordinal_5":
                comparisons.append((protocol, size, "ordinal_10", model))
        if size == "9":
            comparisons.append((protocol, "full", method, model))
        for bkey in comparisons:
            if bkey not in by_target:
                continue
            second = by_target[bkey]
            if first.keys() != second.keys():
                raise ValueError("Paired comparisons need the same held-out objects.")
            for metric in (*DB_FIELDS, "accuracy_5", "accuracy_10"):
                differences = np.array([second[scene][metric] - first[scene][metric] for scene in sorted(first)
                                        if first[scene].get(metric) is not None and
                                        second[scene].get(metric) is not None])
                if not len(differences):
                    continue
                samples = rng.choice(differences, (10000, len(differences))).mean(1)
                lo, hi = np.quantile(samples, [.025, .975])
                output.append({"protocol": protocol, "model": model, "from_size": size, "to_size": bkey[1],
                               "from_method": method, "to_method": bkey[2], "metric": metric,
                               "paired_objects": len(differences), "change": float(differences.mean()),
                               "object_bootstrap_p025": lo, "object_bootstrap_p975": hi})
    return output


def historical_rows(output, old_results):
    original = read_csv(old_results / "summary.csv")
    diagnostics = read_csv(old_results / "prediction_diagnostics/regression_summary.csv")
    lookup = {(row["protocol"], row["model"]): row for row in diagnostics
              if row["scope"] == "all_cached" and row["split"] == "test"}
    old = []
    for row in original:
        if row["scope"] == "all_cached" and row["model"] in ("lvsm_pose", "lvsm_mlp", "lvsm_ridge",
                                                             "tuned_lvsm", "tuned_geometry", "pose_only", "novelty"):
            source = lookup.get((row["protocol"], row["model"]), {})
            old.append({"protocol": row["protocol"], "model": row["model"], "test_actions": row["actions"],
                        "mae_db": row["mae_db"], "spearman": source.get("within_spearman"),
                        "regret_db": row["regret_db"]})
    if not old:
        raise ValueError("The saved nine-object comparison is missing.")
    write_csv(output / "historical_nine_archive.csv", old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    standard = aggregate(args.results)
    print(f"Saved {len(standard)} pooled model and training-size comparisons", flush=True)


if __name__ == "__main__":
    main()
