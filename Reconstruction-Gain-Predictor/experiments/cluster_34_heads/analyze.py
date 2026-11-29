"""Aggregate held-out scores, estimate paired changes, and compare training subsets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prediction_metrics import pearson, rank
from summarize import read_csv as read_rows, write_csv


HERE = Path(__file__).resolve().parent
MODELS = {
    "mean": "Train mean", "geometry_ridge": "Geometry ridge", "geometry_pose": "Pose only",
    "lvsm_ridge": "LVSM ridge", "lvsm_mlp": "LVSM MLP", "lvsm_pose": "LVSM + pose",
    "lvsm_context_residual": "LVSM context + residual", "validation_selected": "Validation-selected head",
}
COLORS = {
    "mean": "#93999b", "geometry_ridge": "#68869b", "geometry_pose": "#273d50",
    "lvsm_ridge": "#306f9b", "lvsm_mlp": "#8c548e", "lvsm_pose": "#b75530",
    "lvsm_context_residual": "#228674", "validation_selected": "#713835",
}
SIZES = {"all_objects": ("4", "9", "14", "full"), "historical_nine": ("9", "14", "full")}


def trial_key(row):
    return row["protocol"], int(row["fold"]), row["size"], int(row["repeat"])


def mean(values):
    array = np.asarray([float(x) for x in values if x is not None and x != ""])
    return float(array.mean()) if len(array) else None


def summarize_scene(predictions, contexts):
    gain = np.array([float(row["gain_db"]) for row in predictions])
    residual = np.array([float(row["predicted_gain_db"]) for row in predictions]) - gain
    high = gain > 3
    return {
        "actions": len(gain), "mae_db": float(np.abs(residual).mean()),
        "mse_db2": float(np.square(residual).mean()), "bias_db": float(residual.mean()),
        "context_mean_mae_db": mean(abs(float(r["predicted_mean_db"]) - float(r["measured_mean_db"]))
                                   for r in contexts),
        "centered_mae_db": mean(r["within_centered_mae_db"] for r in contexts),
        "spearman": mean(r["spearman"] for r in contexts),
        "defined_slates": sum(bool(r["spearman"]) for r in contexts),
        "regret_db": mean(r["regret_db"] for r in contexts),
        "high_actions": int(high.sum()), "high_mae_db": mean(np.abs(residual[high])),
    }


def collect(output, folds, splits):
    chosen = {}
    for row in sorted(folds, key=lambda row: (float(row["validation_mse_db2"]), row["model"])):
        chosen.setdefault(trial_key(row), row["model"])
    metrics_lookup = {(trial_key(r), r["model"]): r for r in folds}
    records = defaultdict(dict)
    nine_bias = {}
    for protocol in SIZES:
        for fold in range(5):
            folder = output / "folds" / f"{protocol}_{fold}"
            predictions, contexts = defaultdict(list), defaultdict(list)
            for row in read_rows(folder / "predictions.csv.gz"):
                key = (row["size"], int(row["repeat"]), row["model"], row["scene"])
                predictions[key].append(row)
            for row in read_rows(folder / "context_metrics.csv.gz"):
                key = (row["size"], int(row["repeat"]), row["model"], row["scene"])
                contexts[key].append(row)
            checks = defaultdict(list)
            for (size, repeat, model, scene), rows in predictions.items():
                key = protocol, fold, size, repeat
                if (scene not in splits[key]["test"] or len(rows) != 100
                        or len({r["action"] for r in rows}) != 100
                        or len(contexts[size, repeat, model, scene]) != 10):
                    raise ValueError(f"Unexpected holdout coverage for {key}, {model}, {scene}.")
                values = summarize_scene(rows, contexts[size, repeat, model, scene])
                checks[key, model].append(values["mae_db"])
                if protocol == "all_objects" and size == "9":
                    gain = np.array([float(r["gain_db"]) for r in rows])
                    error = np.array([float(r["predicted_gain_db"]) for r in rows]) - gain
                    totals = nine_bias.setdefault((key, model), np.zeros((2, 2)))
                    for i, mask in enumerate(((gain >= 0) & (gain <= 1), gain > 3)):
                        totals[i] += [error[mask].sum(), mask.sum()]
                # Only the first three nested replicates enter the main curve.
                if protocol == "all_objects" and repeat >= 3:
                    continue
                index = (protocol, size, scene)
                records[index].setdefault(model, []).append(values)
                if model == chosen[key]:
                    records[index].setdefault("validation_selected", []).append(values)
            for (key, model), errors in checks.items():
                expected = float(metrics_lookup[key, model]["mae_db"])
                if len(errors) != len(splits[key]["test"]) or abs(mean(errors) - expected) > 1e-6:
                    raise ValueError(f"Saved predictions disagree with the fold MAE: {key}, {model}.")
    per_scene = []
    for (protocol, size, scene), model_records in sorted(records.items()):
        for model, rows in model_records.items():
            expected = 3 if protocol == "all_objects" and size != "full" else 1
            if len(rows) != expected:
                raise ValueError(f"Missing repeat predictions: {protocol}, {size}, {scene}, {model}.")
            per_scene.append({"protocol": protocol, "size": size, "scene": scene, "model": model,
                              "replicates": len(rows),
                              **{k: mean([r[k] for r in rows]) for k in rows[0]}})
    return per_scene, nine_bias


def learning_curves(per_scene, splits):
    curves, paired = [], []
    rng = np.random.default_rng(512)
    groups = defaultdict(dict)
    for row in per_scene:
        groups[row["protocol"], row["model"], row["size"]][row["scene"]] = row
    for protocol, sizes in SIZES.items():
        for model in MODELS:
            for size in sizes:
                rows = groups[protocol, model, size]
                if len(rows) != (34 if protocol == "all_objects" else 25):
                    raise ValueError(f"Incomplete out-of-fold prediction coverage: {protocol}, {model}, {size}.")
                ntrain = [len(record["train"]) for (p, _, s, r), record in splits.items()
                          if p == protocol and s == size and r < 3]
                n_high = sum(row["high_actions"] for row in rows.values())
                result = {
                    "protocol": protocol, "model": model, "size": size,
                    "train_objects_min": min(ntrain), "train_objects_max": max(ntrain),
                    "test_objects": len(rows), "test_actions": int(sum(r["actions"] for r in rows.values())),
                    "high_actions": int(n_high),
                    "high_mae_db": sum(r["high_actions"] * (r["high_mae_db"] or 0)
                                       for r in rows.values()) / n_high if n_high else None,
                    "rmse_db": mean(r["mse_db2"] for r in rows.values()) ** .5,
                    "defined_slates": mean(r["defined_slates"] / 10 for r in rows.values()),
                }
                for metric in ("mae_db", "bias_db", "centered_mae_db", "context_mean_mae_db", "spearman", "regret_db"):
                    result[metric] = mean(r[metric] for r in rows.values())
                curves.append(result)
            comparisons = [*zip(sizes[:-1], sizes[1:]), ("9", "full")]
            for low, high in comparisons:
                a, b = groups[protocol, model, low], groups[protocol, model, high]
                for measure in ("mae_db", "spearman", "regret_db", "centered_mae_db"):
                    delta = np.array([b[obj][measure] - a[obj][measure] for obj in sorted(a)
                                      if a[obj][measure] is not None and b[obj][measure] is not None])
                    if len(delta):
                        draws = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
                        average, (q025, q975) = float(delta.mean()), np.quantile(draws, [.025, .975])
                    else:
                        average, q025, q975 = None, None, None
                    paired.append({"protocol": protocol, "model": model, "from": low, "to": high,
                                   "metric": measure, "objects": len(delta), "delta": average,
                                   "object_bootstrap_p025": q025, "object_bootstrap_p975": q975})
    return curves, paired


def diagnostic(output, folds, splits, distributions, actions, nine_bias):
    quantiles = np.linspace(0, 1, 401)
    by_scene = defaultdict(list)
    for row in actions:
        by_scene[row["object"]].append((float(row["gain_PSNR"]), float(row["base_PSNR"])))
    for trial, setting in splits.items():
        if set(setting["train"]) & (set(setting["validation"]) | set(setting["test"])):
            raise ValueError(f"Train/test or train/validation overlap for {trial}.")
        if set(setting["validation"]) & set(setting["test"]):
            raise ValueError(f"Test/validation overlap for {trial}.")
    profiles = {(trial_key(row), row["partition"]): row for row in distributions}
    rows = []
    for row in folds:
        key = trial_key(row)
        if key[0] != "all_objects" or key[2] != "9":
            continue
        train, test = (profiles[key, part] for part in ("train", "test"))
        arrays = [np.array([entry for scene in splits[key][part] for entry in by_scene[scene]])
                  for part in ("train", "test")]
        distance = np.abs(np.quantile(arrays[0], quantiles, axis=0)
                          - np.quantile(arrays[1], quantiles, axis=0)).mean(axis=0)
        low, high = nine_bias[key, row["model"]]
        rows.append({
            **{k: row[k] for k in ("model", "fold", "repeat", "mae_db", "validation_mae_db",
                                  "regret_db", "within_spearman", "context_mean_mae_db",
                                  "within_centered_mae_db", "high_mae_db", "medium_mae_db", "low_mae_db")},
            "train_scenes": " | ".join(splits[key]["train"]),
            "test_scenes": " | ".join(splits[key]["test"]),
            "train_mean_db": train["mean_db"], "test_mean_db": test["mean_db"],
            "train_p95_db": train["q95_db"], "test_p95_db": test["q95_db"],
            "train_negative_rate": train["negative"], "test_negative_rate": test["negative"],
            "train_over_3_db": train["over_3_db"], "test_over_3_db": test["over_3_db"],
            "train_within_context_sd_db": train["within_context_sd_db"],
            "test_within_context_sd_db": test["within_context_sd_db"],
            "train_context_mean_sd_db": train["context_mean_sd_db"],
            "test_context_mean_sd_db": test["context_mean_sd_db"],
            "gain_wasserstein_db": float(distance[0]), "base_psnr_wasserstein_db": float(distance[1]),
            "over_3_db_abs_gap": abs(float(train["over_3_db"]) - float(test["over_3_db"])),
            "within_context_sd_abs_gap": abs(float(train["within_context_sd_db"]) - float(test["within_context_sd_db"])),
            "low_gain_bias_db": float(low[0] / low[1]) if low[1] else None,
            "high_gain_bias_db": float(high[0] / high[1]) if high[1] else None,
        })
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["fold"]].append(row)
    associations, selection = [], []
    for model in MODELS:
        if model == "validation_selected":
            continue
        for fold in range(5):
            group = groups[model, str(fold)]
            if len(group) != 8:
                raise ValueError("Expected eight equal-size training subsets per test fold.")
            best, worst = min(group, key=lambda r: float(r["mae_db"])), max(group, key=lambda r: float(r["mae_db"]))
            picked = min(group, key=lambda r: float(r["validation_mae_db"]))
            selection.extend({**r, "selection": name} for name, r in
                             (("test_best", best), ("test_worst", worst), ("validation_best", picked)))
        for field in ("train_over_3_db", "over_3_db_abs_gap", "gain_wasserstein_db",
                      "base_psnr_wasserstein_db", "train_within_context_sd_db",
                      "within_context_sd_abs_gap", "validation_mae_db"):
            predictors, scores, indiv = [], [], []
            for fold in range(5):
                group = groups[model, str(fold)]
                x = rank(np.array([float(r[field]) for r in group]))
                y = rank(np.array([float(r["mae_db"]) for r in group]))
                predictors.extend(x - x.mean())
                scores.extend(y - y.mean())
                indiv.append(pearson(x, y))
            associations.append({"model": model, "variable": field, "pooled_within_fold_rank_correlation":
                                 pearson(np.array(predictors), np.array(scores)),
                                 **{f"fold_{i}_rho": value for i, value in enumerate(indiv)}})
    write_csv(output / "nine_object_subsets.csv", rows)
    write_csv(output / "subset_extremes.csv", selection)
    write_csv(output / "subset_associations.csv", associations)
    return selection, groups, by_scene


def save(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=170)
    plt.close(fig)


def plot_learning(curves, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for row, (protocol, title) in zip(axes, (
        ("all_objects", "all 34 test objects"),
        ("historical_nine", "25 new test objects"),
    )):
        for ax, metric, ylabel in zip(row, ("mae_db", "spearman"),
                                     ("Gain MAE (dB) ↓", "Within-context Spearman ρ ↑")):
            for model, label in MODELS.items():
                if model == "validation_selected":
                    continue
                results = [r for r in curves if r["protocol"] == protocol and r["model"] == model]
                x = [(r["train_objects_min"] + r["train_objects_max"]) / 2 for r in results]
                ax.plot(x, [r[metric] if r[metric] is not None else np.nan for r in results],
                        marker="o", ms=4, label=label, color=COLORS[model],
                        linewidth=2 if model.startswith("lvsm") else 1.1)
            prefix = "Gain error" if metric == "mae_db" else "View ranking"
            ax.set(xticks=x, xticklabels=[f"{p:.0f}" if p.is_integer() else "20–21" for p in x],
                   xlabel="Training objects", ylabel=ylabel, title=f"{prefix} · {title}")
            ax.grid(alpha=.2)
    fig.suptitle("Held-out performance as training data increases")
    fig.get_layout_engine().set(rect=(0, .07, 1, .92))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    save(fig, output, "learning_curves")


def plot_subsets(selection, groups, by_scene, output):
    model = "lvsm_pose"
    best = [r for r in selection if r["model"] == model and r["selection"] == "test_best"]
    worst = [r for r in selection if r["model"] == model and r["selection"] == "test_worst"]
    picked = [r for r in selection if r["model"] == model and r["selection"] == "validation_best"]
    a, b = max(zip(best, worst), key=lambda pair: float(pair[1]["mae_db"]) - float(pair[0]["mae_db"]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for fold in range(5):
        rows = groups[model, str(fold)]
        dots = np.linspace(-.08, .08, len(rows))
        left.scatter(fold + dots, [float(r["mae_db"]) for r in rows], color="#547698", alpha=.75)
    left.scatter(range(5), [float(r["mae_db"]) for r in picked], label="Lowest validation MAE",
                 color="#c68532", marker="D", zorder=4)
    left.set(xlabel="Fixed test fold", ylabel="Test gain MAE (dB)", xticks=range(5),
             title="Eight training subsets per fold (nine objects each)")
    left.legend(frameon=False)
    for key, label, color in ((a["train_scenes"], "Lowest test MAE training set", "#245683"),
                              (b["train_scenes"], "Highest test MAE training set", "#993f59"),
                              (a["test_scenes"], "Fixed test set", "#686868")):
        gains = np.sort([g for scene in key.split(" | ") for g, _ in by_scene[scene]])
        right.step(np.r_[gains[0], gains], np.arange(len(gains) + 1) / len(gains),
                   where="post", label=label, color=color)
    right.set(xlabel="Measured signed gain (dB)", ylabel="Fraction at or below value",
              title=f"Gain distributions for fold {a['fold']} (largest MAE spread)")
    right.legend(frameon=False, loc="lower right", fontsize=8.5)
    for ax in (left, right):
        ax.grid(alpha=.2)
    fig.suptitle("Effect of training composition for LVSM + pose")
    save(fig, output, "training_subset_diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    output = args.results
    folds = read_rows(output / "fold_metrics.csv")
    splits = {trial_key(row): row for row in json.loads((output / "splits.json").read_text())}
    per_scene, nine_bias = collect(output, folds, splits)
    curves, paired = learning_curves(per_scene, splits)
    write_csv(output / "per_object.csv", per_scene)
    write_csv(output / "learning_curves.csv", curves)
    write_csv(output / "paired_size_changes.csv", paired)
    audit = json.loads((output / "data_audit.json").read_text())
    actions = read_rows(output / audit["input_paths"]["actions"])
    selection, groups, by_scene = diagnostic(output, folds, splits, read_rows(output / "split_distributions.csv"),
                                            actions, nine_bias)
    plot_learning(curves, output)
    plot_subsets(selection, groups, by_scene, output)


if __name__ == "__main__":
    main()
