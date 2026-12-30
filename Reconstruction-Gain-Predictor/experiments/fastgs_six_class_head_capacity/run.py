"""Compare four larger LVSM classifiers against the matched 32-unit baseline."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from statistics import mean, stdev
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from lvsm_features import FeatureStore
from src.data.records import signed_gains
from src.data.splits import load_actions, object_splits
from src.models.classifier import (CLASSES, GainTiers, classification_loss, decode_probabilities,
                                   ranked_probability_score)
from src.models.heads import PoseGainHead
from src.utils.file_io import atomic_save
from src.utils.scoring import classification_metrics, classifier_inputs
from train import MIN_DELTA, SCHEDULER_OPTIONS, fit_classifier

DEFAULT_INPUTS = {
    "dataset": "data/fastgs-all/all-psnr.jsonl",
    "views_root": "data/fastgs-all/views",
    "features": "data/fastgs-all/features.pt",
    "split_seed": 77,
}
BASELINE = (32,)
STAGES = ((BASELINE, (128,), (128, 64)), ((256,), (256, 128)))
SEEDS = (77, 78, 79)
EPOCHS = 100
BATCH = 128
SMOOTHING = .1
DROPOUT = .2
DATA = {}


def name(widths):
    return "mlp-" + "-".join(map(str, widths))


def build_head(dimension, widths, output_dim=CLASSES):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(dimension, width), nn.GELU(), nn.Dropout(DROPOUT)))
        dimension = width
    layers.append(nn.Linear(dimension, output_dim))
    return nn.Sequential(*layers)


def build_study_head(widths):
    classes = DATA["log_prior"].numel()
    if DATA.get("model_kind") == "pose-only":
        return PoseGainHead(0, DROPOUT, widths[0], output_dim=classes)
    return build_head(DATA["features"].shape[1], widths, classes)


def prepare(reference, output, *, model_kind="lvsm"):
    protocol = json.loads(reference.read_text()) if reference is not None else {}
    inputs = {**DEFAULT_INPUTS, **protocol}
    samples = load_actions(Path(inputs["dataset"]), Path(inputs["views_root"]))
    indices, assignments = object_splits(samples, inputs["split_seed"])
    if assignments != protocol.get("split_objects", assignments):
        raise ValueError("Object assignments differ from the reference sweep.")
    gains = signed_gains(samples)
    training = indices["train"]
    calibration = GainTiers.fit(gains[training])
    levels = calibration.levels(gains)
    feature_source = {}
    if model_kind == "pose-only":
        features = classifier_inputs(samples)
        center = features.new_zeros(features.shape[1])
        std = features.new_ones(features.shape[1])
    else:
        store = FeatureStore(inputs["features"])
        if store.identity != protocol.get("feature_identity", store.identity):
            raise ValueError("LVSM cache differs from the reference sweep.")
        features = store.matrix(samples)
        center = features[training].mean(0)
        std = features[training].std(0, unbiased=False).clamp_min(1e-5)
        feature_source = {"features": inputs["features"], "feature_identity": store.identity}
    counts = torch.bincount(levels[training], minlength=CLASSES).float() + .5
    DATA.update(features=(features - center) / std, levels=levels, gains=gains, samples=samples,
                indices=indices, calibration=calibration, center=center, std=std,
                log_prior=(counts / counts.sum()).log(), model_kind=model_kind)
    sample_counts = {split: len(rows) for split, rows in indices.items()}
    cutoffs = calibration.cutoffs.tolist()
    checks = {"db_cutoffs": cutoffs, "samples": sample_counts, "scheduler": SCHEDULER_OPTIONS,
              "minimum_rps_improvement": MIN_DELTA}
    if CLASSES != 6 or any(protocol.get(key, value) != value for key, value in checks.items()):
        raise ValueError("Six-class calibration, sample counts, or optimizer schedule differ from the reference.")
    (output / "protocol.json").write_text(json.dumps({
        "reference": str(reference) if reference is not None else None,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__), "threads_per_fit": torch.get_num_threads(),
        "stages": STAGES, "seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH,
        "loss": "softmax-ce", "label_smoothing": SMOOTHING, "dropout": DROPOUT,
        "learning_rate": .003, "weight_decay": .1, **checks,
        "checkpoint_metric": "validation RPS", "head_selection": ["validation top-1", "validation top-2"],
        "model_kind": model_kind, **feature_source,
        **{key: inputs[key] for key in ("dataset", "views_root", "split_seed")}, "split_objects": assignments,
    }, indent=2) + "\n")
    print(f"Prepared {len(training)} training actions on the matched object split.", flush=True)


@torch.no_grad()
def evaluate(model, split):
    indices = DATA["indices"][split]
    levels = DATA["levels"][indices]
    predictions = decode_probabilities(model(DATA["features"][indices]), DATA["calibration"].representatives)
    metrics = classification_metrics([DATA["samples"][i] for i in indices], predictions,
                                     DATA["gains"][indices], levels)
    top2 = predictions.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
    hits = torch.stack((predictions.tier == levels, (top2 == levels[:, None]).any(dim=1))).numpy()
    return metrics, hits


def fit(widths, seed, output, *, training_loss_weights=None, focal_gamma=0.0, label_smoothing=SMOOTHING,
        epoch_inputs=None):
    torch.manual_seed(seed)
    model = build_study_head(widths)
    weights = DATA["features"].new_tensor(training_loss_weights) if training_loss_weights is not None else None
    with torch.no_grad():
        output_layer = model.correction[-1] if isinstance(model, PoseGainHead) else model[-1]
        output_layer.bias.copy_(DATA["log_prior"])

    def loss(logits, levels):
        if not model.training:
            return ranked_probability_score(logits.softmax(dim=1), levels)
        if weights is None and not focal_gamma:
            return classification_loss(logits, levels, "softmax-ce", label_smoothing=label_smoothing)
        action_losses = nn.functional.cross_entropy(logits, levels, label_smoothing=label_smoothing, reduction="none")
        if focal_gamma:
            true_prob = logits.softmax(dim=1).gather(1, levels[:, None]).squeeze(1)
            action_losses = action_losses * (1 - true_prob).pow(focal_gamma)
        if weights is not None:
            action_losses = action_losses * weights[levels]
        return action_losses.mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    key = f"{name(widths)}-seed{seed}"
    started = time.monotonic()
    with (output / "logs" / f"{key}.log").open("w") as log, redirect_stdout(log):
        with SummaryWriter(log_dir=str(output / "tensorboard" / key)) as writer:
            model_state, epoch, rps, epochs_run = fit_classifier(
                model, DATA["features"], DATA["levels"], DATA["indices"]["train"],
                DATA["indices"]["validation"], optimizer=optimizer, scheduler=scheduler,
                loss_fn=loss, epochs=EPOCHS, batch_size=BATCH,
                generator=torch.Generator().manual_seed(seed), writer=writer, epoch_inputs=epoch_inputs,
            )
    model.load_state_dict(model_state)
    row = {"head": name(widths), "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
           "best_epoch": epoch, "epochs": epochs_run, "seconds": time.monotonic() - started,
           **evaluate(model, "validation")[0]}
    if row["rps"] != rps:
        raise ValueError(f"{key} did not reproduce its validation RPS.")
    atomic_save({"hidden_widths": widths, "dropout": DROPOUT, "seed": seed, "model": model_state,
                 "model_kind": DATA.get("model_kind", "lvsm"),
                 "input_mean": DATA["center"], "input_std": DATA["std"],
                 "db_cutoffs": DATA["calibration"].cutoffs, "upper_inclusive": DATA.get("upper_inclusive", False),
                 "db_representatives": DATA["calibration"].representatives,
                 "training_loss_weights": weights, "focal_gamma": focal_gamma, "label_smoothing": label_smoothing,
                 "validation": row}, output / "checkpoints" / f"{key}.pt")
    return row


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, widths, split):
    group = [row for row in rows if row["head"] == name(widths)]
    summary = {"head": name(widths), "partition": split, "parameters": group[0]["parameters"],
               "seeds": len(group)}
    for metric in ("accuracy", "top2_accuracy", "rps"):
        values = [row[metric] for row in group]
        summary[metric] = mean(values)
        summary[f"{metric}_seed_sd"] = stdev(values)
    return summary


def paired_deltas(test_hits):
    objects = {}
    for position, i in enumerate(DATA["indices"]["test"]):
        objects.setdefault(DATA["samples"][i].scene_id, []).append(position)
    object_indices = list(objects.values())
    counts = np.array([len(indices) for indices in object_indices])
    rng = np.random.default_rng(77)
    draws = rng.integers(len(counts), size=(10000, len(counts)))
    baseline = np.array(test_hits[name(BASELINE)], dtype=float)
    rows = []
    for head, hits in test_hits.items():
        differences = (np.array(hits, dtype=float) - baseline).mean(0)
        grouped = np.array([differences[:, indices].sum(1) for indices in object_indices])
        intervals = np.quantile(grouped[draws].sum(1) / counts[draws].sum(1)[:, None], [.025, .975], axis=0)
        for i, metric in enumerate(("accuracy", "top2_accuracy")):
            rows.append({"head": head, "metric": metric, "delta": float(differences[i].mean()),
                         "paired_object_95_low": float(intervals[0, i]),
                         "paired_object_95_high": float(intervals[1, i])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Optional saved protocol to verify inputs against.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare(args.reference, args.output)

    validation = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for index, stage in enumerate(STAGES, start=1):
            print(f"Starting stage {index} with {', '.join(map(name, stage))}", flush=True)
            jobs = [pool.submit(fit, widths, seed, args.output) for widths in stage for seed in SEEDS]
            for future in as_completed(jobs):
                row = future.result()
                validation.append(row)
                print(f"{row['head']} seed={row['seed']} validation "
                      f"top1={row['accuracy']:.4f} top2={row['top2_accuracy']:.4f} "
                      f"epoch={row['best_epoch']} duration={row['seconds']:.1f}s", flush=True)
            write_csv(args.output / "validation_by_seed.csv", validation)
            print(f"Finished stage {index}", flush=True)

    widths_by_name = {name(widths): widths for stage in STAGES for widths in stage}
    key = lambda row: (-row["accuracy"], -row["top2_accuracy"])
    ranked = sorted((summarize(validation, widths, "validation") for widths in widths_by_name.values()), key=key)
    write_csv(args.output / "validation.csv", ranked)
    test, test_hits = [], {}
    for row in ranked:
        widths = widths_by_name[row["head"]]
        test_hits[row["head"]] = []
        model = build_head(DATA["features"].shape[1], widths).eval()
        for seed in SEEDS:
            checkpoint = args.output / "checkpoints" / f"{row['head']}-seed{seed}.pt"
            model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
            metrics, hits = evaluate(model, "test")
            test_hits[row["head"]].append(hits)
            test.append({"head": row["head"], "seed": seed, "parameters": row["parameters"], **metrics})
    write_csv(args.output / "test_by_seed.csv", test)
    write_csv(args.output / "test.csv", [summarize(test, widths_by_name[row["head"]], "test") for row in ranked])
    write_csv(args.output / "paired_test_deltas.csv", paired_deltas(test_hits))
    print(f"Finished. Validation top-1 selected {ranked[0]['head']}.", flush=True)


if __name__ == "__main__":
    main()
