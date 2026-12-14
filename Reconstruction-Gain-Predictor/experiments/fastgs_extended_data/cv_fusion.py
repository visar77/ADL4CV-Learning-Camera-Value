"""Cross-validate LVSM + relative-pose fusion against each input alone on development objects only.

The frozen G/H test cohorts are excluded. The 767 development objects are split
into five seeded object folds. Fold k is evaluated, fold k+1 selects the
checkpoint by validation RPS, and the other three folds train. Every
development object is therefore scored exactly once per fit seed.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from experiments.fastgs_extended_data import study
from experiments.fastgs_six_class_head_capacity import run as baseline
from lvsm_features import FeatureStore
from src.data.records import signed_gains
from src.data.splits import load_actions
from src.models.classifier import decode_probabilities
from src.models.heads import PoseGainHead
from src.utils.scoring import classification_metrics, classifier_inputs

FOLDS = 5
FOLD_SEED = 20261213
SEEDS = (77, 78, 79)
MODELS = ("pose", "lvsm", "fusion")
CLASS_COUNTS = (6, 5)
EMBEDDING_DIM = 768
STATE = {}


def build(model, classes):
    if model == "lvsm":
        return baseline.build_head(EMBEDDING_DIM, (32,), classes)
    return PoseGainHead(EMBEDDING_DIM if model == "fusion" else 0, baseline.DROPOUT, 32, output_dim=classes)


def prepare(model, classes, fold):
    """Fold-specific labels, train-only normalization of the LVSM part, and priors."""
    indices = STATE["folds"][fold]
    training = indices["train"]
    data, _ = study.tier_data(classes, "lvsm", STATE["gains"], training, STATE["lvsm"])
    if model == "pose":
        data["features"] = STATE["pose"]
    elif model == "fusion":
        data["features"] = torch.cat((data["features"], STATE["pose"]), dim=1)
    data["model_kind"] = model
    return data, indices


def run_fit(job):
    model, classes, fold, seed, output = job
    data, indices = prepare(model, classes, fold)
    baseline.DATA.clear()
    baseline.DATA.update(data, samples=STATE["samples"], indices=indices)
    baseline.build_study_head = lambda _widths: build(model, classes)
    torch.set_num_threads(1)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    row = baseline.fit((32,), seed, output)
    return job, row


@torch.no_grad()
def predict(model, classes, fold, seed, output):
    data, indices = prepare(model, classes, fold)
    head = build(model, classes).eval()
    path = output / "checkpoints" / f"mlp-32-seed{seed}.pt"
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    rows = indices["test"]
    return rows, decode_probabilities(head(data["features"][rows]), data["calibration"].representatives), data["levels"][rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()

    samples = load_actions(study.DATASET, study.VIEWS)
    split = study.build_split(samples)
    test_objects = set(split["test"])
    development = sorted({s.scene_id for s in samples} - test_objects)
    shuffled = development[:]
    random.Random(FOLD_SEED).shuffle(shuffled)
    fold_objects = [sorted(shuffled[k::FOLDS]) for k in range(FOLDS)]
    rows_of = defaultdict(list)
    for i, sample in enumerate(samples):
        rows_of[sample.scene_id].append(i)
    gather = lambda objects: [i for o in objects for i in rows_of[o]]
    folds = []
    for k in range(FOLDS):
        val = (k + 1) % FOLDS
        train = [o for j in range(FOLDS) if j not in (k, val) for o in fold_objects[j]]
        folds.append({"train": gather(train), "validation": gather(fold_objects[val]), "test": gather(fold_objects[k])})
    if any(set(f["test"]) & set(gather(test_objects)) for f in folds):
        raise ValueError("A frozen test object entered cross-validation.")
    store = FeatureStore(study.FEATURES)
    STATE.update(samples=samples, gains=signed_gains(samples), lvsm=store.matrix(samples),
                 pose=classifier_inputs(samples), folds=folds)
    (args.output / "folds.json").write_text(json.dumps({"fold_seed": FOLD_SEED, "excluded_test_objects": len(test_objects),
                                                        "folds": fold_objects}, indent=1) + "\n")
    (args.output / "protocol.json").write_text(json.dumps({
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "feature_identity": store.identity,
        "models": {"pose": "relative-pose set encoder, width 32", "lvsm": "MLP 768-32",
                   "fusion": "relative-pose set encoder with the normalized LVSM embedding in its correction MLP, width 32"},
        "class_counts": CLASS_COUNTS, "cutoffs": study.CUTOFFS, "folds": FOLDS, "seeds": SEEDS,
        "epochs": baseline.EPOCHS, "batch_size": baseline.BATCH, "label_smoothing": baseline.SMOOTHING,
        "dropout": baseline.DROPOUT, "checkpoint_metric": "validation RPS on the next fold",
        "development_objects": len(development), "development_actions": sum(len(f["test"]) for f in folds),
    }, indent=1) + "\n")
    print(f"{len(development)} development objects in {FOLDS} folds; {len(test_objects)} G/H objects excluded.", flush=True)

    jobs = [(m, c, k, s, args.output / f"{c}tier" / m / f"fold{k}")
            for c in CLASS_COUNTS for m in MODELS for k in range(FOLDS) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(run_fit, job) for job in jobs]):
            (m, c, k, s, _), row = future.result()
            print(f"{c}tier {m} fold{k} seed={s} val top1={row['accuracy']:.4f} epoch={row['best_epoch']} "
                  f"{row['seconds']:.0f}s", flush=True)

    # Pool held-out fold predictions so every development object is scored once per seed.
    objects = development
    rng = np.random.default_rng(77)
    draws = rng.integers(len(objects), size=(10000, len(objects)))
    summary, deltas, per_seed = [], [], []
    for classes in CLASS_COUNTS:
        pooled = {}
        for model in MODELS:
            hits, ranking_by_seed, tier_acc = [], [], []
            for seed in SEEDS:
                order, probabilities, levels = [], [], []
                for k in range(FOLDS):
                    rows, prediction, lv = predict(model, classes, k, seed, args.output / f"{classes}tier" / model / f"fold{k}")
                    order.extend(rows); probabilities.append(prediction.probabilities); levels.append(lv)
                probabilities, levels = torch.cat(probabilities), torch.cat(levels)
                permutation = np.argsort(order)
                probabilities, levels = probabilities[permutation], levels[permutation]
                rows = sorted(order)
                prediction = decode_probabilities(probabilities.log(), STATE["gains"].new_zeros(classes))
                ordered = [samples[i] for i in rows]
                gains = STATE["gains"][rows]
                metrics = classification_metrics(ordered, prediction, gains, levels)
                top2 = probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
                hit = torch.stack((prediction.tier == levels, (top2 == levels[:, None]).any(1))).numpy()
                per_tier = [hit[:, (levels == t).numpy()].mean(1) for t in range(classes)]
                metrics.update(macro_top1=float(np.mean([p[0] for p in per_tier])),
                               macro_top2=float(np.mean([p[1] for p in per_tier])),
                               **{f"tier{t}_top1": float(p[0]) for t, p in enumerate(per_tier)})
                hits.append(hit)
                ranking_by_seed.append(study.per_object_ranking(ordered, prediction.expected_tier.numpy(), gains.numpy()))
                per_seed.append({"classes": classes, "model": model, "seed": seed, **metrics})
            seeds = [r for r in per_seed if r["classes"] == classes and r["model"] == model]
            row = {"classes": classes, "model": model}
            for key in ("accuracy", "top2_accuracy", "macro_top1", "macro_top2", "rps",
                        "within_context_spearman", "selection_regret_db",
                        *(f"tier{t}_top1" for t in range(classes))):
                row[key] = float(np.mean([r[key] for r in seeds]))
            row["accuracy_seed_sd"] = float(np.std([r["accuracy"] for r in seeds], ddof=1))
            summary.append(row)
            positions = defaultdict(list)
            for p, i in enumerate(rows):
                positions[samples[i].scene_id].append(p)
            pooled[model] = (np.mean(hits, axis=0), ranking_by_seed, positions)
        counts = np.array([len(pooled["pose"][2][o]) for o in objects])
        for new, ref in (("fusion", "pose"), ("fusion", "lvsm"), ("lvsm", "pose")):
            (h_new, r_new, positions), (h_ref, r_ref, _) = pooled[new], pooled[ref]
            for m, metric in enumerate(("accuracy", "top2_accuracy")):
                diff = np.array([(h_new[m, positions[o]] - h_ref[m, positions[o]]).sum() for o in objects])
                boot = diff[draws].sum(1) / counts[draws].sum(1)
                deltas.append({"classes": classes, "comparison": f"{new} - {ref}", "metric": metric,
                               "delta": float(diff.sum() / counts.sum()),
                               "paired_object_95_low": float(np.quantile(boot, .025)),
                               "paired_object_95_high": float(np.quantile(boot, .975))})
            for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
                mean_over_seeds = lambda r: {o: np.nanmean([s[o][k] if o in s else np.nan for s in r]) for o in objects}
                d, lo, hi = study.bootstrap_delta(objects, mean_over_seeds(r_ref), mean_over_seeds(r_new), draws)
                deltas.append({"classes": classes, "comparison": f"{new} - {ref}", "metric": metric, "delta": d,
                               "paired_object_95_low": lo, "paired_object_95_high": hi})
    study.write_csv(args.output / "cv_by_seed.csv", per_seed)
    study.write_csv(args.output / "cv_summary.csv", summary)
    study.write_csv(args.output / "cv_paired_deltas.csv", deltas)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
