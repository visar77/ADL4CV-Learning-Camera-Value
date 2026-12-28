"""Regression and within-context association for held-out candidate scores."""
from collections import defaultdict

import numpy as np


def rank(values):
    order = np.argsort(values, kind="stable")
    _, start, counts = np.unique(values[order], return_index=True, return_counts=True)
    ranks = np.empty(len(values))
    ranks[order] = np.repeat(start + (counts - 1) / 2, counts)
    return ranks


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm > 0:
        return float(np.clip(a @ b / norm, -1, 1))
    return None


def context_metrics(y, predicted):
    centered = (predicted - predicted.mean()) - (y - y.mean())
    result = {"candidates": len(y), "measured_mean_db": float(y.mean()),
              "predicted_mean_db": float(predicted.mean()),
              "within_centered_mae_db": float(np.abs(centered).mean())}
    if len(y) < 2:
        return result
    i, j = np.tril_indices(len(y), -1)
    observed = np.sign(y[i] - y[j])
    estimated = np.sign(predicted[i] - predicted[j])
    denominator = np.sqrt(np.count_nonzero(observed) * np.count_nonzero(estimated))
    result.update(
        spearman=pearson(rank(y), rank(predicted)),
        kendall_tau_b=float((observed @ estimated) / denominator) if denominator > 0 else None,
        constant_prediction=bool(np.all(predicted == predicted[0])),
    )
    return result


def summarize_predictions(chunks):
    # Compute each correlation within a single model, fold and context.
    y = np.concatenate([truth for truth, _, _ in chunks])
    prediction = np.concatenate([score for _, score, _ in chunks])
    error = prediction - y
    absolute = np.abs(error)
    contexts = []
    for truth, score, context_keys in chunks:
        groups = defaultdict(list)
        for i, key in enumerate(context_keys):
            groups[key].append(i)
        contexts.extend({"scene": scene, "experiment": experiment, **context_metrics(truth[ids], score[ids])}
                        for (scene, experiment), ids in groups.items())

    def macro(key):
        by_scene = defaultdict(list)
        for row in contexts:
            if row.get(key) is not None:
                by_scene[row["scene"]].append(row[key])
        return float(np.mean([np.mean(v) for v in by_scene.values()])) if by_scene else None

    eligible = [row for row in contexts if row["candidates"] >= 2]
    result = {
        "actions": len(y),
        "mae_db": float(absolute.mean()),
        "rmse_db": float(np.sqrt(np.mean(error**2))),
        "bias_db": float(error.mean()),
        "p90_absolute_error_db": float(np.quantile(absolute, .9)),
        "within_0_10_db": float(np.mean(absolute <= .10)),
        "within_0_25_db": float(np.mean(absolute <= .25)),
        "within_0_50_db": float(np.mean(absolute <= .50)),
        "pooled_pearson": pearson(y, prediction),
        "context_mean_mae_db": float(np.mean([abs(row["predicted_mean_db"] - row["measured_mean_db"])
                                             for row in contexts])),
        "within_centered_mae_db": macro("within_centered_mae_db"),
        "within_spearman": macro("spearman"),
        "within_kendall_tau_b": macro("kendall_tau_b"),
        "ranking_slates": len(eligible),
        "spearman_defined_slates": sum(row.get("spearman") is not None for row in eligible),
        "constant_prediction_slates": sum(row.get("constant_prediction", False) for row in eligible),
    }
    return result, contexts
