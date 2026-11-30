"""Measure signed reconstruction-gain generalization with cached LVSM on CPU."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import json
import platform
import time

import numpy as np
import torch

from src.utils.file_io import atomic_save, relative_path
from src.data.batches import collate_cameras
from src.data.records import context_key, sample_key
from experiments.regressor.scoring import target_values
from src.utils.geometry import geometry_features
from experiments.regressor.scoring import selection_metrics
from experiments.regressor.models import feature_head_inputs

from fit import Fit, MAX_EPOCHS, NEURAL_GRID, PATIENCE, RIDGE_GRID, fit_head, fit_ridge
from prepare import FEATURES, SMALL, prepare, write_json
from splits import make_folds, view_folds


HERE = Path(__file__).resolve().parent
SEED = 77


def write_csv(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def make_matrices(samples, embeddings):
    batch = collate_cameras(samples)
    poses, candidate, mask = (batch[key] for key in ("context_poses", "candidate_pose", "mask"))
    geometry = geometry_features(poses, candidate, mask)
    width = next(iter(embeddings.values())).numel()
    vectors = torch.zeros(len(samples), width)
    for index, vector in embeddings.items():
        vectors[index] = vector
    head_inputs = lambda head, vectors: feature_head_inputs(head, vectors, poses, candidate, mask)
    return {
        "view_count": geometry[:, :1],
        "geometry_ridge": geometry,
        "geometry_mlp": geometry,
        "novelty": geometry[:, 1],
        "pose_only": head_inputs("pose", vectors[:, :0]),
        "lvsm_ridge": vectors,
        "lvsm_mlp": vectors,
        "lvsm_coverage": head_inputs("coverage", vectors),
        "lvsm_pose": head_inputs("pose", vectors),
        "lvsm_coverage_rank": head_inputs("coverage", vectors),
    }, width


def label_stats(y, task_ids):
    groups = [y[task_ids == i] for i in task_ids.unique()]
    within = float(sum((v - v.mean()).square().sum() for v in groups))
    total = float((y - y.mean()).square().sum())
    return {
        "actions": len(y), "contexts": len(groups), "mean_gain_db": float(y.mean()),
        "std_gain_db": float(y.std(unbiased=False)), "within_context_sd_db": (within / len(y))**.5,
        "fraction_variance_between_contexts": 1 - within / total,
        "negative_actions": int((y < 0).sum()),
        "gain_quantiles_db": dict(zip(("p0", "p10", "p50", "p90", "p100"),
                                      map(float, torch.quantile(y, torch.tensor([0., .1, .5, .9, 1.]))))),
    }


def fits(y, groups, task_ids, matrices, width, protocol, use_lvsm, seed):
    train, validation, test = groups
    mean = y[train].mean()
    fixed = [("mean", mean.repeat(len(test)), mean.repeat(len(validation))),
             ("novelty", matrices["novelty"][test], None)]
    if protocol == "views":
        means = {int(i): y[train][task_ids[train] == i].mean() for i in task_ids[train].unique()}
        repeat_mean = lambda idx: torch.stack([means.get(int(i), mean) for i in task_ids[idx]])
        fixed.append(("context_mean", repeat_mean(test), repeat_mean(validation)))
    for name, prediction, val in fixed:
        mse = None if val is None else float((val - y[validation]).square().mean())
        yield name, Fit(prediction, mse, {}, [])

    for name in ("view_count", "geometry_ridge", "lvsm_ridge"):
        if use_lvsm or name != "lvsm_ridge":
            yield name, fit_ridge(matrices[name], y, train, validation, test)
    head_configs = {
        "geometry_mlp": ("mlp", matrices["geometry_mlp"].shape[1], False),
        "pose_only": ("pose", 0, False),
        "lvsm_mlp": ("mlp", width, False),
        "lvsm_coverage": ("coverage", width, False),
        "lvsm_pose": ("pose", width, False),
        "lvsm_coverage_rank": ("coverage", width, True),
    }
    for name, (head, width, rank) in head_configs.items():
        if use_lvsm or not name.startswith("lvsm_"):
            yield name, fit_head(head, width, matrices[name], y, groups, task_ids, seed, rank)


def report_fold(test_samples, prediction, model):
    metrics = selection_metrics(test_samples, prediction)
    contexts = metrics.pop("per_context")
    metrics.pop("per_scene")
    ranking = metrics.pop("ranking")
    flat = {
        "actions": metrics["samples"], "ranking_contexts": metrics["ranking_contexts"],
        "mae_db": None if model == "novelty" else metrics["mae"],
        "rmse_db": None if model == "novelty" else metrics["rmse"],
        "pairwise_accuracy": ranking["pairwise_accuracy"],
        "regret_db": ranking["regret"], "selected_gain_db": ranking["selected_gain"],
        "oracle_gain_db": ranking["oracle_gain"], "random_gain_db": ranking["random_gain"],
    }
    exp = {context_key(s): s.experiment_id for s in test_samples}
    for context in contexts:
        context["experiment"] = exp[context["context"]]
    return flat, contexts


def run(output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    clock = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    samples, cameras, embeddings = prepare(output)
    matrices, width = make_matrices(samples, embeddings)
    y = target_values(samples, "delta-db").flatten()
    task_names = sorted({context_key(sample) for sample in samples})
    task_index = {name: index for index, name in enumerate(task_names)}
    task_ids = torch.tensor([task_index[context_key(s)] for s in samples])
    view_assignment = view_folds(samples, cameras)
    scopes = {
        "crate": [i for i in embeddings if samples[i].scene_id == "Crate"],
        "four_cached": [i for i in embeddings if samples[i].scene_id in SMALL],
        "all_cached": list(embeddings),
        "all_scored": list(range(len(samples))),
    }
    settings = {
        "seed": SEED, "device": "cpu", "cpu_threads": torch.get_num_threads(),
        "python": platform.python_version(), "numpy": np.__version__,
        "ridge_grid": RIDGE_GRID, "neural_grid": NEURAL_GRID, "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE, "neural_batch": "full training fold",
        "cache_path": relative_path(FEATURES, output), "view_fold_assignment": view_assignment,
        "scopes": {name: sorted({samples[i].scene_id for i in ids}) for name, ids in scopes.items()},
        "label_stats": {name: label_stats(y[ids], task_ids[ids]) for name, ids in scopes.items()},
    }
    write_json(output / "settings.json", settings)
    splits = {}
    fold_results, context_results, predictions = [], [], []
    with gzip.open(output / "tuning.jsonl.gz", "wt") as log:
        for scope, indices in scopes.items():
            protocols = (("views", "experiments") if scope == "crate"
                         else ("views", "contexts", "experiments", "scenes"))
            for protocol in protocols:
                use_lvsm = scope != "all_scored"
                splits.setdefault(scope, {})[protocol] = []
                seen = []
                for fold, groups, audit in make_folds(samples, cameras, indices, protocol, view_assignment):
                    tag = {"scope": scope, "protocol": protocol, "fold": fold}
                    splits[scope][protocol].append(audit)
                    test_ids = groups[2].tolist()
                    seen.extend(test_ids)
                    test_samples = [samples[i] for i in test_ids]
                    start = time.perf_counter()
                    for name, result in fits(y, groups, task_ids, matrices, width, protocol, use_lvsm, SEED + fold):
                        ids = {**tag, "model": name}
                        flat, contexts = report_fold(test_samples, result.prediction, name)
                        fold_results.append({**ids, **flat, "validation_mse": result.validation,
                                             **{f"selected_{k}": v for k, v in result.chosen.items()}})
                        context_results.extend({**ids, **context} for context in contexts)
                        for i, score in zip(test_ids, result.prediction.tolist()):
                            s = samples[i]
                            key = sample_key(s)
                            predictions.append({
                                **ids, "scene": s.scene_id, "experiment": s.experiment_id,
                                "action": s.candidate_id, "candidate_index": cameras[key][1],
                                "actual_db": float(y[i]), "score": score,
                            })
                        log.write(json.dumps({**ids, "selected": result.chosen, "trials": result.trials},
                                             allow_nan=False) + "\n")
                        if result.checkpoint:
                            checkpoint = output / "weights" / scope / protocol / f"{fold}_{name}.pt"
                            atomic_save({**result.checkpoint, "trial": result.chosen, "split": audit["sample_ids"],
                                         "inputs": name}, checkpoint)
                    print(f"{scope:12s} {protocol:12s} fold {fold}: {audit['actions']} "
                          f"({time.perf_counter() - start:.1f}s)", flush=True)
                assert sorted(seen) == sorted(indices), (scope, protocol)
    write_json(output / "splits.json", splits)
    write_csv(output / "fold_metrics.csv", fold_results)
    write_csv(output / "context_metrics.csv.gz", context_results)
    write_csv(output / "predictions.csv.gz", predictions)
    write_json(output / "completion.json", {
        "wall_seconds": time.perf_counter() - clock, "folds": sum(len(x) for s in splits.values() for x in s.values()),
        "fold_model_results": len(fold_results), "context_model_results": len(context_results),
        "test_predictions": len(predictions),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    run(parser.parse_args().output.resolve())
