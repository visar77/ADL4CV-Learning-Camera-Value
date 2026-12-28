"""Audit signed gain predictions and compare learned alternatives on the saved folds."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import argparse
import gzip
import json
import time

import numpy as np
import torch

from src.utils.file_io import image_hashes
from src.utils.manifest import load_manifest
from src.data.records import context_key, sample_key
from experiments.regressor.scoring import target_values
from lvsm_features import FeatureStore, feature_identity
from experiments.regressor.models import create_model
from experiments.regressor.scoring import normalize_matrix

from fit import fit_ridge
from prepare import FEATURES, write_json
from prediction_metrics import summarize_predictions
from prediction_models import fit_kernel
from run import HERE, make_matrices, write_csv
from summarize import grouped, read_csv


SPLITS = ("train", "validation", "test")
KERNELS = {
    "geometry_rbf": (("geometry_ridge",), "rbf"),
    "lvsm_geometry_ridge": (("geometry_ridge", "lvsm_ridge"), "linear"),
    "lvsm_geometry_rbf": (("geometry_ridge", "lvsm_ridge"), "rbf"),
}


def replay(weights, model, tag, matrices, y, groups, task_ids):
    scope, protocol, fold = tag
    train, validation, test = groups
    flat_ids = torch.cat(groups)
    if model == "mean":
        return y[train].mean().repeat(len(flat_ids))
    if model == "context_mean":
        means = {int(i): y[train][task_ids[train] == i].mean() for i in task_ids[train].unique()}
        return torch.stack([means.get(int(i), y[train].mean()) for i in task_ids[flat_ids]])
    if model in {"view_count", "geometry_ridge", "lvsm_ridge"}:
        return fit_ridge(matrices[model], y, train, validation, flat_ids).prediction
    ckpt = torch.load(weights / scope / protocol / f"{fold}_{model}.pt",
                      map_location="cpu", weights_only=True)
    network = create_model(ckpt).eval()
    network.load_state_dict(ckpt["model"])
    with torch.no_grad():
        return network(normalize_matrix(matrices[model][flat_ids], ckpt)).flatten() * ckpt["target_std"] + ckpt["target_mean"]


def training_report(results, output, settings):
    tuning_path = results / "tuning.jsonl.gz"
    with gzip.open(tuning_path, "rt") as stream:
        tuning = [json.loads(line) for line in stream]
    rows = []
    for row in tuning:
        for trial in row["trials"]:
            history = trial.get("history")
            if not history:
                continue
            epochs = len(history)
            best = trial["best_epoch"]
            assert all(np.isfinite(e["train_objective"]) and np.isfinite(e["validation_objective"])
                       for e in history)
            patience_reached = epochs - best >= settings["early_stopping_patience"]
            end_reason = ("patience_at_cap" if epochs == settings["max_epochs"] else "patience") if patience_reached else "epoch_cap"
            rows.append({
                **{key: row[key] for key in ("scope", "protocol", "fold", "model")},
                **{k: trial[k] for k in ("width", "lr", "dropout", "weight_decay", "seconds")},
                "chosen": all(trial[k] == row["selected"][k]
                              for k in ("width", "lr", "dropout", "weight_decay")),
                "best_epoch": best,
                "last_epoch": epochs,
                "stop": end_reason,
                "validation_rmse_at_best_db": trial["validation_mse"] ** .5,
                "validation_normalized_mse_first": history[0]["validation_normalized_mse"],
                "validation_normalized_mse_best_checkpoint": history[best - 1]["validation_normalized_mse"],
                "validation_normalized_mse_last": history[-1]["validation_normalized_mse"],
                "train_objective_first": history[0]["train_objective"],
                "train_objective_best_checkpoint_epoch": history[best - 1]["train_objective"],
                "train_objective_last": history[-1]["train_objective"],
                "learning_rate_drops": sum(following["lr"] < previous["lr"]
                                           for previous, following in zip(history, history[1:])),
            })
    write_csv(output / "training_trials.csv", rows)
    chosen = [r for r in rows if r["chosen"]]
    overview = []
    for (scope, protocol, model), trials in grouped(chosen, "scope", "protocol", "model").items():
        overview.append({
            "scope": scope, "protocol": protocol, "model": model, "folds": len(trials),
            "median_best_epoch": median(t["best_epoch"] for t in trials),
            "median_last_epoch": median(t["last_epoch"] for t in trials),
            "best_epochs": ",".join(str(t["best_epoch"]) for t in trials),
            "last_epochs": ",".join(str(t["last_epoch"]) for t in trials),
            "stop_counts": dict(Counter(t["stop"] for t in trials)),
            "first_epoch_best": sum(t["best_epoch"] == 1 for t in trials),
            "median_lr_drops": median(t["learning_rate_drops"] for t in trials),
        })
    write_csv(output / "training_overview.csv", overview)
    return {
        "finite_neural_trials": len(rows),
        "stop_counts_all": dict(Counter(r["stop"] for r in rows)),
        "selected_neural_runs": len(chosen),
        "stop_counts_selected": dict(Counter(r["stop"] for r in chosen)),
        "selected_first_epoch_best": sum(r["best_epoch"] == 1 for r in chosen),
        "selected_median_best_epoch": median(r["best_epoch"] for r in chosen),
        "selected_median_last_epoch": median(r["last_epoch"] for r in chosen),
    }


def write_examples(rows, output):
    columns = ("mean", "view_count", "geometry_ridge", "pose_only", "lvsm_ridge", "lvsm_mlp",
               "lvsm_coverage", "lvsm_pose", "lvsm_geometry_ridge", "lvsm_geometry_rbf")
    groups = grouped(rows, "scope", "protocol", "scene", "experiment", "action")
    wide = []
    for key, items in groups.items():
        first = items[0]
        if first["protocol"] != "experiments" or first["scope"] not in {"crate", "all_cached"}:
            continue
        values = {row["model"]: row["predicted_db"] for row in items}
        wide.append({"scope": key[0], "scene": key[2], "experiment": key[3], "candidate": key[4],
                     "camera": first["camera"], "fold": first["fold"], "actual_db": first["actual_db"],
                     **{name: values[name] for name in columns}})
    crate = sorted((r for r in wide if r["scope"] == "crate" and r["experiment"] == "random_5_seed_77"),
                   key=lambda r: r["camera"])
    pooled = sorted((r for r in wide if r["scope"] == "all_cached" and r["scene"] != "Crate"),
                    key=lambda r: (r["actual_db"], r["scene"], r["experiment"], r["candidate"]))
    cross_context = [pooled[round(q * (len(pooled) - 1))] for q in (.01, .20, .40, .60, .80, .99)]
    write_csv(output / "example_predictions.csv", crate + cross_context)


def run(results):
    started = time.perf_counter()
    torch.set_num_threads(1)
    output = results / "prediction_diagnostics"
    output.mkdir(exist_ok=True)
    settings = json.loads((results / "settings.json").read_text())
    plans = json.loads((results / "splits.json").read_text())
    samples = load_manifest(results / "actions.jsonl")
    sample_idx = {sample_key(sample): idx for idx, sample in enumerate(samples)}
    hashes = image_hashes(samples)
    store = FeatureStore(FEATURES)
    cache = store.bundle["features"]
    keys = [feature_identity(sample, hashes) for sample in samples]
    embeddings = {i: cache[key].float() for i, key in enumerate(keys) if key in cache}
    matrices, _ = make_matrices(samples, embeddings)
    y = target_values(samples, "delta-db").flatten()
    tasks = [context_key(s) for s in samples]
    task_index = {key: i for i, key in enumerate(sorted(set(tasks)))}
    task_ids = torch.tensor([task_index[key] for key in tasks])
    scenes = [(s.scene_id, s.experiment_id) for s in samples]

    source = [r for r in read_csv(results / "predictions.csv.gz") if r["model"] != "novelty"]
    reference = grouped(source, "scope", "protocol", "fold", "model")
    action_camera = {(r["scene"], r["experiment"], r["action"]): int(r["candidate_index"]) for r in source}
    families = json.loads((results / "validation.json").read_text())["family_selection_by_fold"]
    families = {(r["scope"], r["protocol"], r["fold"], r["model"]): r["family"] for r in families}
    fold_rows, test_rows, context_rows, kernel_trials = [], [], [], []
    pooled = defaultdict(list)
    replayed = 0
    maximum_difference = 0.
    for scope, protocols in plans.items():
        for protocol, folds in protocols.items():
            for fold, plan in enumerate(folds):
                tag = (scope, protocol, fold)
                groups = tuple(torch.tensor([sample_idx[key] for key in plan["sample_ids"][split]])
                               for split in SPLITS)
                train, validation, test = groups
                sizes = list(map(len, groups))
                models = {}
                for (name,), rows in grouped((r for r in source if r["scope"] == scope
                                               and r["protocol"] == protocol and r["fold"] == str(fold)),
                                              "model").items():
                    prediction = replay(results / "weights", name, tag, matrices, y, groups, task_ids)
                    expected = {row["scene"] + "\x1f" + row["experiment"] + "\x1f" + row["action"]: float(row["score"])
                                for row in rows}
                    test_expected = torch.tensor([expected[sample_key(samples[i])] for i in test])
                    torch.testing.assert_close(prediction[-sizes[-1]:], test_expected, atol=1e-6, rtol=1e-6)
                    maximum_difference = max(maximum_difference, float((prediction[-sizes[-1]:] - test_expected).abs().max()))
                    replayed += sizes[-1]
                    models[name] = prediction
                    family = families.get((*tag, name))
                    if family:
                        models[family] = prediction
                for name, (blocks, mode) in KERNELS.items():
                    if scope == "all_scored" and len(blocks) > 1:
                        continue
                    prediction, tuning = fit_kernel([matrices[key] for key in blocks], y, train, validation, mode)
                    models[name] = prediction[torch.cat(groups)]
                    kernel_trials.append({"scope": scope, "protocol": protocol, "fold": fold, "model": name, **tuning})

                for model, prediction in models.items():
                    for split, indices, scores in zip(SPLITS, groups, prediction.split(sizes), strict=True):
                        pred = scores.double().numpy()
                        actual = y[indices].double().numpy()
                        contexts = [scenes[i] for i in indices.tolist()]
                        chunk = (actual, pred, contexts)
                        key = {"scope": scope, "protocol": protocol, "model": model, "split": split}
                        metrics, slates = summarize_predictions([chunk])
                        pooled[scope, protocol, model, split].append(chunk)
                        fold_rows.append({**key, "fold": fold, **metrics})
                        if split == "test":
                            context_rows.extend({**key, "fold": fold, **row} for row in slates)
                            for i, measured, predicted in zip(indices.tolist(), actual, pred, strict=True):
                                s = samples[i]
                                test_rows.append({**key, "fold": fold, "scene": s.scene_id,
                                                  "experiment": s.experiment_id, "action": s.candidate_id,
                                                  "camera": action_camera[s.scene_id, s.experiment_id, s.candidate_id],
                                                  "actual_db": measured, "predicted_db": predicted})
            print(f"{scope:12s} {protocol:12s} replayed and compared", flush=True)

    overview = []
    for (scope, protocol, model, split), chunks in pooled.items():
        metrics, _ = summarize_predictions(chunks)
        overview.append({"scope": scope, "protocol": protocol, "model": model, "split": split,
                         "folds": len(chunks), **metrics})
    write_csv(output / "regression_summary.csv", overview)
    write_csv(output / "fold_regression.csv", fold_rows)
    write_csv(output / "test_context_correlations.csv.gz", context_rows)
    write_csv(output / "test_predictions_db.csv.gz", test_rows)
    write_examples(test_rows, output)
    with gzip.open(output / "kernel_tuning.jsonl.gz", "wt") as stream:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in kernel_trials)
    training = training_report(results, output, settings)
    assert replayed == len(source)
    write_json(output / "audit.json", {
        "replayed_original_predictions": replayed, "maximum_replay_difference_db": maximum_difference,
        "original_model_fold_pairs": len(reference), "experimental_kernel_fold_fits": len(kernel_trials),
        "training": training, "diagnostics_seconds": time.perf_counter() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    run(parser.parse_args().results.resolve())
