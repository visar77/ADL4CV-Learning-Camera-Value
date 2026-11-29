"""Fit both losses at fixed widths on the saved nested object splits."""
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

from fit import MAX_EPOCHS, NEURAL_GRID, PATIENCE
from gain_predictor.artifacts import atomic_save, file_sha256
from inputs import prepare
from ordinal_models import calibrate, fit_head_ordinal
from prepare import write_json
from study_splits import PARTITIONS
from train_study import SEED, initialize_worker


HERE = Path(__file__).resolve().parent
ORDINAL = HERE.parent / "results"
OBJECTIVES = ("softmax_ce", "categorical_ordinal_bce")
WIDTHS = (32, 128)
SIZES = ("4", "9", "14", "full")
SCALE = 10
FIELDS = ("size", "repeat", "width", "loss", "action", *(f"p{i}" for i in range(SCALE + 1)))


def run_fold(data, output, ordinal, stem, subsets):
    rows, matrices, _, gains, embedding_dim, _ = torch.load(data, weights_only=True)
    fold = int(stem.rsplit("_", 1)[-1])
    full = next(spec for spec in subsets if spec["size"] == "full")
    calibration_path = ordinal / "folds" / stem / "calibration.json"
    archived = json.loads(calibration_path.read_text())
    calibration = calibrate(gains[full["train"]], SCALE)
    scene_sets = [{rows[i]["scene"] for i in full[name]} for name in PARTITIONS]
    if (any(a & b for i, a in enumerate(scene_sets) for b in scene_sets[i + 1:])
            or full["train"] != archived["training_indices"]
            or calibration.cutoffs.tolist() != archived["scales"][str(SCALE)]["db_cutoffs"]):
        raise ValueError(f"Invalid object partitions or training calibration for {stem}.")
    levels = calibration.levels(gains)
    path = output / "folds" / stem
    path.mkdir(parents=True, exist_ok=True)
    fits = 0
    with (gzip.open(path / "predictions.csv.gz", "wt", newline="") as stream,
          gzip.open(path / "tuning.jsonl.gz", "wt") as tuning):
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for spec in subsets:
            size, repeat = spec["size"], spec["repeat"]
            if (not set(spec["train"]) <= set(full["train"])
                    or any(spec[p] != full[p] for p in ("validation", "test"))):
                raise ValueError(f"Invalid nested subset in {stem}: {size}, {repeat}.")
            train, val, test = split = tuple(torch.tensor(spec[part]) for part in PARTITIONS)
            for width in WIDTHS:
                grid = tuple({**settings, "width": width} for settings in NEURAL_GRID)
                for objective in OBJECTIVES:
                    decoded, _, chosen, trials, checkpoint = fit_head_ordinal(
                        "lvsm_pose", matrices["lvsm_pose"], embedding_dim, split, levels[train], levels[val],
                        calibration, SEED + fold, objective=objective, select_by_rps=True, grid=grid,
                    )
                    p = decoded[0]
                    if not torch.isfinite(p).all() or not torch.allclose(p.sum(1), torch.ones(len(test))):
                        raise ValueError(f"Invalid probabilities in {stem}: {size}, {repeat}, {width}, {objective}.")
                    tag = {"size": size, "repeat": repeat, "width": width, "loss": objective}
                    writer.writerows(
                        {**tag, "action": i, **{f"p{k}": value for k, value in enumerate(probabilities)}}
                        for i, probabilities in zip(spec["test"], p.tolist(), strict=True)
                    )
                    parameters = sum(t.numel() for t in checkpoint["model"].values())
                    tuning.write(json.dumps({**tag, "chosen": chosen, "trials": trials,
                                             "parameters": parameters}, allow_nan=False) + "\n")
                    if size == "full":
                        atomic_save({**checkpoint, **tag, "db_cutoffs": calibration.cutoffs},
                                    path / f"{objective}_{width}.pt")
                    fits += 1
            print(f"{stem} size={size} repeat={repeat}: four models scored", flush=True)
    write_json(path / "complete.json", {"fits": fits})
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--ordinal-results", type=Path, default=ORDINAL)
    parser.add_argument("--verified-inputs", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    ordinal = args.ordinal_results
    splits_path = ordinal / "splits.json"
    rows_path = ordinal / "action_index.json"
    splits = {stem: [s for s in subsets if s["size"] in SIZES and s["repeat"] < 3]
              for stem, subsets in json.loads(splits_path.read_text()).items()
              if stem.startswith("all_objects_")}
    expected = {(size, repeat) for size in SIZES for repeat in range(1 if size == "full" else 3)}
    if len(splits) != 5 or any({(s["size"], s["repeat"]) for s in data} != expected
                               or len(data) != len(expected) for data in splits.values()):
        raise ValueError("Missing expected object folds or nested training draws.")
    with TemporaryDirectory(prefix="gain-width-study-") as tmp:
        data = args.verified_inputs or Path(tmp) / ".verified_inputs.pt"
        if args.verified_inputs is None:
            atomic_save(prepare(Path(tmp)), data)
        audit = json.loads(data.with_name("data_audit.json").read_text())
        source_audit = json.loads((ordinal / "data_audit.json").read_text())
        if (audit["input_sha256"] != source_audit["input_sha256"]
                or torch.load(data, weights_only=True)[0] != json.loads(rows_path.read_text())):
            raise ValueError("Inputs differ from the archived ordinal study.")
        settings = {"losses": list(OBJECTIVES), "widths": list(WIDTHS), "positive_tiers": SCALE,
                    "source_data_sha256": audit["input_sha256"], "source_splits_sha256": file_sha256(splits_path),
                    "action_index_sha256": file_sha256(rows_path), "validation": "ranked probability score",
                    "grid": [{k: v for k, v in entry.items() if k != "width"} for entry in NEURAL_GRID],
                    "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "seed": SEED, "torch": str(torch.__version__)}
        settings_path = args.output / "settings.json"
        if settings_path.exists() and not args.resume:
            raise ValueError("Use --resume or a new output directory.")
        if args.resume and (json.loads(settings_path.read_text()) != settings
                            or json.loads((args.output / "splits.json").read_text()) != splits):
            raise ValueError("Resume requires the original splits and settings.")
        write_json(settings_path, settings)
        write_json(args.output / "splits.json", splits)
        counts = {}
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker) as executor:
            jobs = {}
            for stem, subsets in splits.items():
                receipt = args.output / "folds" / stem / "complete.json"
                if args.resume and receipt.is_file():
                    counts[stem] = json.loads(receipt.read_text())["fits"]
                else:
                    jobs[stem] = executor.submit(run_fold, data, args.output, ordinal, stem, subsets)
            counts.update({stem: job.result() for stem, job in jobs.items()})
    receipt = {"elapsed_seconds": time.perf_counter() - start, "model_fits": sum(counts.values()),
               "fits_per_fold": counts}
    write_json(args.output / "completion.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
