"""Train and save the matched 34-object ordinal and regression comparisons."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from gain_predictor.artifacts import atomic_save, file_sha256
from fit import MAX_EPOCHS, NEURAL_GRID, PATIENCE
from inputs import HERE as REGRESSION, prepare
from models import fit_linear
from ordinal_models import HEADS, SCALES, calibrate, feature_matrix, fit_head_ordinal, targets
from prepare import write_json
from run import write_csv
from study_splits import PARTITIONS, build_splits
from summarize import read_csv
from train_study import MODEL_ORDER, SEED, initialize_worker, train_models


HERE = Path(__file__).resolve().parent
PREDICTION_COLUMNS = ("size", "repeat", "method", "model", "action", "score", "gain_db", "pred_5",
                      "pred_10", "probability_no_gain", "rps")


def load_prior(protocol, fold):
    folder = REGRESSION / "results/folds" / f"{protocol}_{fold}"
    predictions = defaultdict(list)
    for row in read_csv(folder / "predictions.csv.gz"):
        predictions[row["size"], int(row["repeat"]), row["model"]].append(
            (int(row["action"]), float(row["predicted_gain_db"]))
        )
    validation = {(row["size"], int(row["repeat"]), row["model"]): float(row["validation_mse_db2"])
                  for row in read_csv(folder / "metrics.csv")}
    return predictions, validation


def regression_rows(protocol, setting, split, y, matrices, residual, width, task_ids, seed, prior):
    train, val, test = split
    if prior is None:
        for name, fit in train_models(matrices, y, residual, task_ids, width, split, seed):
            pred_val, pred_test = fit.prediction[len(train):].split((len(val), len(test)))
            yield name, float((y[val] - pred_val).square().mean()), pred_test, "matched_refit"
    else:
        predictions, validation = prior
        for name in MODEL_ORDER:
            key = setting["size"], setting["repeat"], name
            ids, values = zip(*predictions[key], strict=True)
            if list(ids) != setting["test"]:
                raise ValueError(f"Prior regression differs in test membership or ordering: {protocol}, {key}.")
            yield name, validation[key], torch.tensor(values), "saved_34_regression"
    x = feature_matrix("lvsm_context_additive", matrices, residual)
    fit = fit_linear(x, y, train, val, torch.cat((val, test)))
    yield "lvsm_context_additive", fit.validation, fit.prediction[-len(test):], "matched_refit"
    if protocol == "views":
        context_means = {int(i): y[train][task_ids[train] == i].mean() for i in task_ids[train].unique()}
        mean = y[train].mean()
        prediction = lambda ids: torch.stack([context_means.get(int(i), mean) for i in task_ids[ids]])
        yield "train_context_mean", float((y[val] - prediction(val)).square().mean()), prediction(test), "matched_refit"


def run_fold(path, output, key, settings):
    protocol, fold = key
    folder = output / "folds" / f"{protocol}_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    rows, matrices, residual, y, width, _ = torch.load(path, weights_only=True)
    names = [(row["scene"], row["experiment"]) for row in rows]
    context_map = {name: i for i, name in enumerate(sorted(set(names)))}
    task_ids = torch.tensor([context_map[name] for name in names])
    reference = next(setting for setting in settings if setting["size"] == "full")
    ref_train = torch.tensor(reference["train"])
    calibrations = {scale: calibrate(y[ref_train], scale) for scale in SCALES}
    labels = {scale: calibration.levels(y) for scale, calibration in calibrations.items()}
    coarse = torch.where(labels[10] > 0, (labels[10] + 1) // 2, labels[10])
    if not torch.equal(labels[5], coarse):
        raise ValueError("Quintiles must be nested within the deciles.")
    prior = load_prior(protocol, fold) if protocol in ("all_objects", "historical_nine") else None
    fold_calibrations = {
        str(scale): {
            "db_cutoffs": calibration.cutoffs.tolist(), "db_representatives": calibration.representatives.tolist(),
            "full_partition_support": {
                name: torch.bincount(labels[scale][reference[name]], minlength=scale + 1).tolist()
                for name in PARTITIONS
            },
        }
        for scale, calibration in calibrations.items()
    }
    write_json(folder / "calibration.json", {"training_indices": reference["train"], "scales": fold_calibrations})
    fits, profiles = [], []
    ordinal_inputs = {head: feature_matrix(head, matrices, residual) for head in HEADS}
    with (gzip.open(folder / "predictions.csv.gz", "wt", newline="") as stream,
          gzip.open(folder / "tuning.jsonl.gz", "wt") as tuning):
        writer = csv.DictWriter(stream, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        for setting in settings:
            clock = time.perf_counter()
            identity = {k: setting[k] for k in ("size", "repeat")}
            split = tuple(torch.tensor(setting[name]) for name in PARTITIONS)
            train, val, test = split
            eval_fit = {
                **identity, "protocol": protocol, "fold": fold,
                "train_objects": len({rows[i]["scene"] for i in setting["train"]}), "train_actions": len(train),
                "validation_actions": len(val), "test_actions": len(test),
            }
            for name, indices in zip(PARTITIONS, split, strict=True):
                gains = y[indices]
                profiles.append({
                    **eval_fit, "partition": name, "gain_mean_db": float(gains.mean()),
                    "gain_p95_db": float(torch.quantile(gains, .95)),
                    "share_over_3_db": float((gains > 3).float().mean()),
                    "tier_0": int((gains <= 0).sum()),
                    "support_5": torch.bincount(labels[5][indices], minlength=6).tolist(),
                    "support_10": torch.bincount(labels[10][indices], minlength=11).tolist(),
                })

            def save_prediction(method, model, **values):
                if any(len(column) != len(test) or not torch.isfinite(column).all() for column in values.values()):
                    raise ValueError(f"Nonfinite or missing predictions for {protocol}, {fold}, {method}, {model}.")
                rows_out = zip(setting["test"], *[column.tolist() for column in values.values()], strict=True)
                writer.writerows({**identity, "method": method, "model": model, "action": row[0],
                                  **dict(zip(values, row[1:], strict=True))}
                                 for row in rows_out)

            for name, validation_mse, prediction, provenance in regression_rows(
                    protocol, setting, split, y, matrices, residual, width, task_ids, SEED + fold, prior):
                class_values = {f"pred_{scale}": calibration.levels(prediction)
                                for scale, calibration in calibrations.items()}
                save_prediction("regression", name, score=prediction, gain_db=prediction, **class_values)
                fits.append({**eval_fit, "method": "regression", "model": name,
                             "validation_loss": validation_mse, "loss": "mse_db2", "provenance": provenance})
            save_prediction("baseline", "novelty", score=matrices["novelty"][test])
            fits.append({**eval_fit, "method": "baseline", "model": "novelty"})
            for scale, calibration in calibrations.items():
                method = f"ordinal_{scale}"
                for name, matrix in ordinal_inputs.items():
                    out, validation_loss, chosen, trials, checkpoint = fit_head_ordinal(
                        name, matrix, width, split, labels[scale][train], labels[scale][val],
                        calibration, SEED + fold)
                    probabilities, median, score, gain = out
                    if float(probabilities.min()) < -1e-7 or not torch.allclose(probabilities.sum(1),
                                                                               torch.ones(len(test))):
                        raise ValueError(f"Invalid cumulative probabilities for {method}, {name}.")
                    cdf_error = probabilities.cumsum(1)[:, :-1] - (1 - targets(labels[scale][test], scale))
                    rps = cdf_error.square().mean(dim=1)
                    save_prediction(method, name, score=score, gain_db=gain, **{f"pred_{scale}": median},
                                    probability_no_gain=probabilities[:, 0], rps=rps)
                    fits.append({**eval_fit, "method": method, "model": name,
                                 "validation_loss": validation_loss, "loss": "ordinal_bce",
                                 "provenance": "frozen_lvsm_ordinal", "best_epoch": chosen["epoch"]})
                    tuning.write(json.dumps({**identity, "method": method, "model": name,
                                             "chosen": chosen, "trials": trials}, allow_nan=False) + "\n")
                    if setting["size"] == "full":
                        atomic_save({**checkpoint, "db_cutoffs": calibration.cutoffs,
                                     "db_representatives": calibration.representatives,
                                     "head": name, "scale": scale, "validation_ordinal_bce": validation_loss},
                                    folder / f"{method}_{name}.pt")
            print(f"{protocol}/{fold} size={setting['size']} repeat={setting['repeat']} "
                  f"finished in {time.perf_counter() - clock:.1f}s", flush=True)
    write_csv(folder / "fits.csv", fits)
    write_csv(folder / "label_support.csv", profiles)
    write_json(folder / "complete.json", {"fits": len(fits), "subsets": len(settings)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--verified-inputs", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    with TemporaryDirectory(prefix="ordinal-inputs-") as temp:
        if args.verified_inputs:
            path = args.verified_inputs.resolve()
            audit = json.loads(path.with_name("data_audit.json").read_text())
            audited_paths = {name: (path.parent / reference).resolve()
                             for name, reference in audit["input_paths"].items()}
            if any(file_sha256(source) != audit["input_sha256"][name]
                   for name, source in audited_paths.items()):
                raise ValueError("Previously verified inputs no longer match the on-disk data.")
            audit["input_paths"] = {name: os.path.relpath(source, args.output)
                                    for name, source in audited_paths.items()}
            write_json(args.output / "data_audit.json", audit)
            dataset = torch.load(path, weights_only=True)
        else:
            path = Path(temp) / "study.pt"
            dataset = prepare(args.output)
            atomic_save(dataset, path)
        rows, _, _, y, _, historical = dataset
        if not np.allclose(y.numpy(), [row["gain_db"] for row in rows]):
            raise ValueError("The analysis and head fitting must use the same signed gains.")
        groups, audits, assignment = build_splits(rows, historical)
        parameters = {
            "scales": SCALES, "heads": HEADS, "ordinary_heads_grid": NEURAL_GRID,
            "linear_ordinal_grid_weight_decay": [.01, .1, 1.],
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "seed": SEED,
            "calibration": "Unweighted empirical positive gain deciles from the full outer training pool only.",
            "variant_selection": "Validation MSE for regression, ordered threshold BCE for ordinal training.",
            "torch": str(torch.__version__), "numpy": np.__version__, "derived_inputs_sha256": file_sha256(path),
        }
        specs = {f"{protocol}_{fold}": values for (protocol, fold), values in groups.items()}
        settings_path = args.output / "settings.json"
        splits_path = args.output / "splits.json"
        if args.resume and (json.loads(splits_path.read_text()) != specs or
                            json.loads(settings_path.read_text()) != json.loads(json.dumps(parameters))):
            raise ValueError("Resume requires identical data, settings, and splits.")
        write_json(settings_path, parameters)
        write_json(splits_path, specs)
        write_json(args.output / "split_audit.json", {"audits": audits, "view_assignment": assignment})
        write_json(args.output / "action_index.json", rows)
        del rows, dataset
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker) as executor:
            pending = {}
            for key, settings in groups.items():
                stem = f"{key[0]}_{key[1]}"
                if args.resume and (args.output / "folds" / stem / "complete.json").exists():
                    print(f"Reusing {stem}", flush=True)
                else:
                    pending[key] = executor.submit(run_fold, path, args.output, key, settings)
            for future in pending.values():
                future.result()
    receipt = {
        "elapsed_seconds": time.perf_counter() - start,
        "completed_folds": len(groups), "completed_training_subsets": sum(map(len, groups.values())),
        "newly_executed_folds": len(pending),
    }
    write_json(args.output / "completion.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
