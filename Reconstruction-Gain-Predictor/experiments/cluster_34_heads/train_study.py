"""Train signed-gain heads on fixed object holdouts and nested training subsets."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from itertools import chain
import json
import multiprocessing
import os
from pathlib import Path
from random import Random
import time

import numpy as np
import torch

from gain_predictor.artifacts import atomic_save
from fit import Fit, MAX_EPOCHS, NEURAL_GRID, PATIENCE, RIDGE_GRID, fit_head
from prediction_metrics import summarize_predictions
from prepare import write_json
from run import write_csv
from inputs import HERE, prepare
from models import fit_linear, fit_residual


SEED = 77
CURVE_REPEATS = 3
NINE_REPEATS = 8
MODEL_ORDER = ("mean", "geometry_ridge", "geometry_pose", "lvsm_ridge", "lvsm_mlp",
               "lvsm_pose", "lvsm_context_residual")


def shuffled_groups(scenes, seed):
    order = sorted(scenes)
    Random(seed).shuffle(order)
    return [sorted(order[i::5]) for i in range(5)]


def designs(all_scenes, historical):
    original = set(historical)
    for protocol, held_out_candidates in (
        ("all_objects", all_scenes), ("historical_nine", set(all_scenes) - original),
    ):
        buckets = shuffled_groups(held_out_candidates, SEED)
        for fold, test in enumerate(buckets):
            val = buckets[(fold + 1) % len(buckets)]
            pool = set(all_scenes) - set(test) - set(val)
            trials = []
            if protocol == "all_objects":
                for repeat in range(NINE_REPEATS):
                    order = sorted(pool)
                    Random(SEED + 1009 * fold + 113 * repeat).shuffle(order)
                    sizes = (4, 9, 14) if repeat < CURVE_REPEATS else (9,)
                    for size in sizes:
                        trials.append((str(size), repeat, sorted(order[:size])))
            else:
                order = sorted(pool - original)
                Random(SEED + 1009 * fold).shuffle(order)
                trials.extend((("9", 0, sorted(original)), ("14", 0, sorted(original | set(order[:5])))))
            trials.append(("full", 0, sorted(pool)))
            for size, repeat, train in trials:
                if set(train) & (set(val) | set(test)) or set(val) & set(test):
                    raise ValueError("Object holdout leakage.")
                yield {"protocol": protocol, "fold": fold, "size": size, "repeat": repeat,
                       "train": train, "validation": val, "test": test}


def profile(y, indices, rows, context_names, geometry):
    g = y[indices].numpy().astype(float)
    groups = defaultdict(list)
    for i, gain in zip(indices.tolist(), g, strict=True):
        groups[context_names[i]].append(gain)
    quantiles = np.quantile(g, [.05, .25, .50, .75, .95])
    return {
        "actions": len(g), "contexts": len(groups), "mean_db": float(g.mean()),
        "std_db": float(g.std()), "q05_db": float(quantiles[0]), "q25_db": float(quantiles[1]),
        "median_db": float(quantiles[2]), "q75_db": float(quantiles[3]), "q95_db": float(quantiles[4]),
        "negative": float(np.mean(g < 0)), "over_1_db": float(np.mean(g > 1)),
        "over_3_db": float(np.mean(g > 3)),
        "context_mean_sd_db": float(np.std([np.mean(x) for x in groups.values()])),
        "within_context_sd_db": float(np.sqrt(np.mean([np.var(x) for x in groups.values()]))),
        "mean_base_psnr_db": float(np.mean([rows[i]["base_psnr"] for i in indices.tolist()])),
        "mean_min_angle_over_pi": float(geometry[indices, 4].mean()),
    }


def score_partition(y, prediction, context_names):
    metrics, contexts = summarize_predictions([(y, prediction, context_names)])
    groups = defaultdict(list)
    for i, key in enumerate(context_names):
        groups[key].append(i)
    regrets = {}
    for key, indices in groups.items():
        observed, scores = y[indices], prediction[indices]
        # Average over maximizers to model uniform tie breaking.
        regrets[key] = float(observed.max() - observed[scores == scores.max()].mean())
    metrics["regret_db"] = float(np.mean(list(regrets.values())))
    for row in contexts:
        row["regret_db"] = regrets[row["scene"], row["experiment"]]
    return metrics, contexts


def train_models(matrices, y, residual, task_ids, width, split, seed):
    train, val, test = split
    evaluation = torch.cat(split)
    mean = y[train].mean()
    yield "mean", Fit(mean.repeat(len(evaluation)), None, {}, [], {"offset": mean})
    yield "geometry_ridge", fit_linear(matrices["geometry_ridge"], y, train, val, evaluation)
    yield "geometry_pose", fit_head("pose", 0, matrices["pose_only"], y,
                                    (train, val, evaluation), task_ids, seed)
    yield "lvsm_ridge", fit_linear(matrices["lvsm_ridge"], y, train, val, evaluation)
    for name, head in (("lvsm_mlp", "mlp"), ("lvsm_pose", "pose")):
        yield name, fit_head(head, width, matrices[name], y, (train, val, evaluation), task_ids, seed)
    yield "lvsm_context_residual", fit_residual(residual, y, train, val, evaluation, task_ids)


def initialize_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_fold(inputs_path, output, designs_for_fold):
    rows, matrices, residual, y, width, _ = torch.load(inputs_path, weights_only=True)
    names = [(row["scene"], row["experiment"]) for row in rows]
    name_to_id = {name: i for i, name in enumerate(sorted(set(names)))}
    task_ids = torch.tensor([name_to_id[name] for name in names])
    y_array = y.numpy().astype(float)
    protocol, fold = (designs_for_fold[0][key] for key in ("protocol", "fold"))
    stem = f"{protocol}_{fold}"
    folder = output / "folds" / stem
    folder.mkdir(parents=True, exist_ok=True)
    result_rows, distribution_rows, scope_rows = [], [], []
    with (gzip.open(folder / "predictions.csv.gz", "wt", newline="") as predictions_stream,
          gzip.open(folder / "tuning.jsonl.gz", "wt") as tuning_stream):
        writer = csv.DictWriter(predictions_stream, fieldnames=[
            "size", "repeat", "model", "action", "scene", "experiment", "candidate",
            "candidate_index", "base_views", "gain_db", "predicted_gain_db",
        ])
        writer.writeheader()
        for setting in designs_for_fold:
            start = time.perf_counter()
            identity = {key: setting[key] for key in ("protocol", "fold", "size", "repeat")}
            split = tuple(torch.tensor([i for i, row in enumerate(rows) if row["scene"] in setting[partition]])
                          for partition in ("train", "validation", "test"))
            train, val, test = split
            for partition, indices in zip(("train", "validation", "test"), split, strict=True):
                distribution_rows.append({**identity, "partition": partition, "objects": len(setting[partition]),
                    **profile(y, indices, rows, names, matrices["geometry_ridge"])})
            train_count, val_count = len(train), len(val)
            held_out_names = [names[i] for i in test.tolist()]
            results = []
            for model, fit in train_models(matrices, y, residual, task_ids, width, split, SEED + fold):
                values = fit.prediction.detach().numpy().astype(float)
                if not np.isfinite(values).all() or len(values) != sum(map(len, split)):
                    raise ValueError(f"Invalid predictions for {identity}, {model}.")
                train_values, val_values, predicted = np.split(values, [train_count, train_count + val_count])
                metrics, contexts = score_partition(y_array[test.numpy()], predicted, held_out_names)
                test_gain = y_array[test.numpy()]
                errors = np.abs(predicted - test_gain)
                result = {
                    **identity, "model": model, "train_objects": len(setting["train"]),
                    "train_actions": train_count, "validation_objects": len(setting["validation"]),
                    "test_objects": len(setting["test"]),
                    "train_mae_db": float(np.mean(np.abs(train_values - y_array[train.numpy()]))),
                    "validation_mae_db": float(np.mean(np.abs(val_values - y_array[val.numpy()]))),
                    "validation_mse_db2": float(np.mean((val_values - y_array[val.numpy()])**2)),
                    **metrics,
                }
                for key, mask in (("negative", test_gain < 0), ("low", (test_gain >= 0) & (test_gain <= 1)),
                                  ("medium", (test_gain > 1) & (test_gain <= 3)), ("high", test_gain > 3)):
                    result[f"{key}_actions"] = int(mask.sum())
                    result[f"{key}_mae_db"] = float(errors[mask].mean()) if mask.any() else None
                results.append(result)
                scope_rows.extend({**identity, "model": model, **context} for context in contexts)
                writer.writerows(
                    {"size": setting["size"], "repeat": setting["repeat"], "model": model, "action": i,
                     **{key: rows[i][key] for key in ("scene", "experiment", "candidate",
                                                      "candidate_index", "base_views", "gain_db")},
                     "predicted_gain_db": float(value)}
                    for i, value in zip(test.tolist(), predicted, strict=True)
                )
                tuning_stream.write(json.dumps({**identity, "model": model, "chosen": fit.chosen,
                                                "trials": fit.trials}, allow_nan=False) + "\n")
                if setting["size"] == "full":
                    atomic_save({"head": model, "target": "delta-db", "chosen": fit.chosen,
                                 "splits": setting, "validation_mse_db2": result["validation_mse_db2"],
                                 "state": fit.checkpoint}, folder / f"{model}.pt")
            result_rows.extend(results)
            print(f"{stem} size={setting['size']} repeat={setting['repeat']} "
                  f"trained {len(results)} heads in {time.perf_counter() - start:.1f}s", flush=True)
    write_csv(folder / "metrics.csv", result_rows)
    write_csv(folder / "context_metrics.csv.gz", scope_rows)
    write_csv(folder / "distributions.csv", distribution_rows)
    return result_rows, distribution_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--verified-inputs", type=Path,
                        help="Optional local .pt intermediates created by inputs.py")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse completed folds from the same study")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    torch.set_num_threads(1)
    path = args.verified_inputs or args.output / ".verified_inputs.pt"
    if args.verified_inputs:
        audit = json.loads(path.with_name("data_audit.json").read_text())
        audit["input_paths"] = {
            name: os.path.relpath(path.parent / reference, args.output)
            for name, reference in audit["input_paths"].items()
        }
        write_json(args.output / "data_audit.json", audit)
        data = torch.load(path, weights_only=True)
    else:
        data = prepare(args.output)
        atomic_save(data, path)
    rows, _, _, y, _, historical = data
    if not torch.allclose(y.double(), torch.tensor([row["gain_db"] for row in rows], dtype=torch.float64)):
        raise ValueError("Model labels differ from the plotted signed gains.")
    groups = defaultdict(list)
    for design in designs({row["scene"] for row in rows}, historical):
        groups[design["protocol"], design["fold"]].append(design)
    specifications = list(chain.from_iterable(groups.values()))
    settings = {
        "seed": SEED, "nested_repeats": CURVE_REPEATS, "nine_object_repeats": NINE_REPEATS,
        "model_order": MODEL_ORDER, "ridge_grid": RIDGE_GRID, "neural_grid": NEURAL_GRID,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "validation_selection": "MSE in dB squared",
        "workers": args.workers, "torch": str(torch.__version__), "numpy": np.__version__,
    }
    if args.resume:
        old_settings = json.loads((args.output / "settings.json").read_text())
        old_settings["workers"] = args.workers
        if (json.loads((args.output / "splits.json").read_text()) != specifications
                or old_settings != json.loads(json.dumps(settings))):
            raise ValueError("Resume requires identical folds and training settings.")
    write_json(args.output / "splits.json", specifications)
    write_json(args.output / "settings.json", settings)
    result_slots = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize_worker) as pool:
        for key, subset in groups.items():
            folder = args.output / "folds" / f"{key[0]}_{key[1]}"
            if args.resume and (folder / "distributions.csv").exists():
                with (folder / "metrics.csv").open() as metrics, (folder / "distributions.csv").open() as distributions:
                    result_slots[key] = list(csv.DictReader(metrics)), list(csv.DictReader(distributions))
                print(f"Reusing completed fold {key[0]}_{key[1]}", flush=True)
            else:
                result_slots[key] = pool.submit(run_fold, path, args.output, subset)
        results = [value if isinstance(value, tuple) else value.result() for value in result_slots.values()]
    metrics = list(chain.from_iterable(result[0] for result in results))
    write_csv(args.output / "fold_metrics.csv", metrics)
    write_csv(args.output / "split_distributions.csv", list(chain.from_iterable(result[1] for result in results)))
    write_json(args.output / "completion.json", {"elapsed_seconds": time.perf_counter() - start,
        "folds": len(groups), "train_subsets": sum(map(len, groups.values())),
        "model_fits": len(metrics), "test_predictions": sum(int(row["actions"]) for row in metrics)})
    if not args.verified_inputs:
        path.unlink()
    print(f"Saved {len(metrics)} fitted model evaluations to {args.output}", flush=True)


if __name__ == "__main__":
    main()
