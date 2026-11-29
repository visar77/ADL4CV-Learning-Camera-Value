"""Compare three classification objectives on the saved full-training folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from gain_predictor.artifacts import atomic_save, file_sha256
from fit import MAX_EPOCHS, NEURAL_GRID, PATIENCE
from inputs import prepare
from ordinal_models import (HEADS, SCALES, calibrate, feature_matrix, fit_head_ordinal)
from prepare import write_json
from run import write_csv
from study_splits import PARTITIONS
from train_study import SEED, initialize_worker


HERE = Path(__file__).resolve().parent
ORDINAL = HERE.parent / "results"
OBJECTIVES = ("ordinal_bce", "ordered_ce", "softmax_ce")
PROTOCOLS = ("views", "contexts", "all_objects")
COLUMNS = ("method", "head", "scale", "action", "expected_tier", "expected_gain_db", "median",
           *[f"p{k}" for k in range(11)])


def train_fold(dataset_path, output, ordinal_path, stem, spec):
    _, matrices, residual, y, width, _ = torch.load(dataset_path, weights_only=True)
    train, val, test = split = tuple(torch.tensor(spec[part]) for part in PARTITIONS)
    fold = int(stem.rsplit("_", 1)[1])
    path = output / "folds" / stem
    path.mkdir(parents=True, exist_ok=True)
    original = json.loads((ordinal_path / "folds" / stem / "calibration.json").read_text())
    if original["training_indices"] != spec["train"]:
        raise ValueError(f"Calibration membership changed for {stem}.")
    if set(spec["train"]) & (set(spec["test"]) | set(spec["validation"])):
        raise ValueError(f"Calibration overlaps validation or test in {stem}.")
    if set(spec["test"]) & set(spec["validation"]):
        raise ValueError(f"Validation and test overlap in {stem}.")

    fit_rows = []
    with (gzip.open(path / "predictions.csv.gz", "wt", newline="") as stream,
          gzip.open(path / "tuning.jsonl.gz", "wt") as tuning):
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for scale in SCALES:
            c = calibrate(y[train], scale)
            archived = original["scales"][str(scale)]
            if (c.cutoffs.tolist() != archived["db_cutoffs"]
                    or c.representatives.tolist() != archived["db_representatives"]):
                raise ValueError(f"Calibration values changed in {stem}, {scale}.")
            labels_train, labels_val = c.levels(y[train]), c.levels(y[val])
            for name in HEADS:
                x = feature_matrix(name, matrices, residual)
                for method in OBJECTIVES:
                    begin = time.perf_counter()
                    decoded, val_rps, chosen, trials, ckpt = fit_head_ordinal(
                        name, x, width, split, labels_train, labels_val, c, SEED + fold,
                        objective=method, select_by_rps=True)
                    probabilities, median, tier_score, gain = decoded
                    if (not all(t.isfinite().all() for t in decoded)
                            or (probabilities < -1e-7).any()
                            or not torch.allclose(probabilities.sum(1), torch.ones(len(test)))):
                        raise ValueError(f"Invalid probabilities from {stem}, {name}, {scale}, {method}.")
                    row = {"method": method, "head": name, "scale": scale}
                    writer.writerows({**row, "action": idx, "expected_tier": tier, "expected_gain_db": db,
                                      "median": cls, **{f"p{k}": value for k, value in enumerate(probs)}}
                                     for idx, tier, db, cls, probs in zip(
                                         spec["test"], tier_score.tolist(), gain.tolist(), median.tolist(),
                                         probabilities.tolist(), strict=True))
                    fit_rows.append({**row, "validation_rps": val_rps, "best_epoch": chosen["epoch"],
                                     "test_actions": len(test), "seconds": time.perf_counter() - begin})
                    tuning.write(json.dumps({**row, "chosen": chosen, "trials": trials}, allow_nan=False) + "\n")
                    atomic_save({**ckpt, **row, "db_cutoffs": c.cutoffs, "db_representatives": c.representatives,
                                 "validation_rps": val_rps}, path / f"{method}_{scale}_{name}.pt")
                print(f"{stem} scale={scale} head={name} completed all three loss runs", flush=True)
    write_csv(path / "fits.csv", fit_rows)
    write_json(path / "complete.json", {"fits": len(fit_rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--ordinal-results", type=Path, default=ORDINAL)
    parser.add_argument("--verified-inputs", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    with TemporaryDirectory(prefix="ce-comparison-") as tmp:
        if args.verified_inputs:
            path = args.verified_inputs.resolve()
            audit = json.loads(path.with_name("data_audit.json").read_text())
        else:
            path = Path(tmp) / "study.pt"
            atomic_save(prepare(args.output), path)
            audit = json.loads((args.output / "data_audit.json").read_text())
        old_audit = json.loads((args.ordinal_results / "data_audit.json").read_text())
        same_data = old_audit["input_sha256"] == audit["input_sha256"]
        action_index = json.loads((args.ordinal_results / "action_index.json").read_text())
        if not same_data or torch.load(path, weights_only=True)[0] != action_index:
            raise ValueError("The input data must match the prior ordinal experiment.")
        splits_path = args.ordinal_results / "splits.json"
        previous_splits = json.loads(splits_path.read_text())
        specs = {stem: next(spec for spec in trials if spec["size"] == "full")
                 for stem, trials in previous_splits.items() if stem.rsplit("_", 1)[0] in PROTOCOLS}
        settings = {
            "source_data_sha256": audit["input_sha256"], "prior_splits_sha256": file_sha256(splits_path),
            "action_index_sha256": file_sha256(args.ordinal_results / "action_index.json"),
            "training_objectives": list(OBJECTIVES), "validation_objective": "ranked probability score",
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "neural_grid": list(NEURAL_GRID),
            "seed": SEED, "torch": str(torch.__version__),
        }
        settings_path = args.output / "settings.json"
        if args.resume and (json.loads(settings_path.read_text()) != settings
                            or json.loads((args.output / "splits.json").read_text()) != specs):
            raise ValueError("Resume requires identical data, settings, and splits.")
        write_json(settings_path, settings)
        write_json(args.output / "splits.json", specs)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker) as executor:
            jobs = [executor.submit(train_fold, path, args.output, args.ordinal_results, stem, spec)
                    for stem, spec in specs.items()
                    if not (args.resume and (args.output / "folds" / stem / "complete.json").is_file())]
            for job in jobs:
                job.result()
    receipt = {"elapsed_seconds": time.perf_counter() - start, "folds": len(specs),
               "scales": list(SCALES), "model_fits": len(specs) * len(SCALES) * len(HEADS) * len(OBJECTIVES)}
    write_json(args.output / "completion.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
