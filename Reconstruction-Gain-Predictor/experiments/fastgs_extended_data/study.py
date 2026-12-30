"""Measure what the ten-sweep FastGS-all corpus adds, scored on a frozen held-out cohort split.

Cohorts G and H form the final test set: no earlier experiment, variant choice or
plot used them. Validation is a fixed seeded subset of the original six-sweep
objects and is shared by every arm, so arms differ only in their training objects.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import csv
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import random
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from experiments.fastgs_six_class_head_capacity import run as baseline
from lvsm_features import FeatureStore
from src.data.records import context_key, signed_gains
from src.data.splits import load_actions
from src.models.classifier import GainTiers, decode_probabilities
from src.utils.scoring import classification_metrics, classifier_inputs

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/fastgs-all/all-psnr.jsonl"
OLD_DATASET = ROOT / "data/fastgs-all/all-psnr.jsonl.six-sweeps"
VIEWS = ROOT / "data/fastgs-all/views"
FEATURES = ROOT / "data/fastgs-all/features.pt"
TEST_SWEEPS = ("fastgs-new100-g-20261208", "fastgs-new100-h-20261208")
NEW_DEV_SWEEPS = ("fastgs-new100-e-20261207", "fastgs-new100-f-20261207")
VALIDATION_SEED = 20261213
VALIDATION_OBJECTS = 58
CURVE_SEED = 77
CURVE_FRACTIONS = (.25, .5, .75)
SEEDS = baseline.SEEDS
CUTOFFS = {5: (0, .5, 1, 1.5), 6: (0, .5, 1, 1.5, 2)}
# name: (classes, model kind, hidden widths, focal gamma)
RECIPES = {
    "lvsm-6tier-mlp32": (6, "lvsm", (32,), 0.0),
    "lvsm-5tier-mlp32": (5, "lvsm", (32,), 0.0),
    "lvsm-6tier-mlp32-focal5": (6, "lvsm", (32,), 5.0),
    "lvsm-6tier-mlp128-64": (6, "lvsm", (128, 64), 0.0),
    "lvsm-6tier-mlp256-128": (6, "lvsm", (256, 128), 0.0),
    "pose-6tier-set32": (6, "pose-only", (32,), 0.0),
}
MAIN = "lvsm-6tier-mlp32"
TEST_CAMERAS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / np.sqrt(3)
STATE = {}


def sweeps_by_object():
    """Map each object to its source sweep using the raw manifest's relative image paths."""
    sweeps = defaultdict(set)
    for line in DATASET.open():
        record = json.loads(line)
        match = re.search(r"(fastgs-[^/]+)/views/", record["context_image_paths"][0])
        if match is None:
            raise ValueError(f"Cannot read the sweep of {record['scene_id']}.")
        sweeps[record["scene_id"]].add(match.group(1))
    return sweeps


def build_split(samples):
    sweeps = sweeps_by_object()
    if set(sweeps) != {sample.scene_id for sample in samples}:
        raise ValueError("Scored objects differ from the manifest objects.")
    if any(len(names) != 1 for names in sweeps.values()):
        raise ValueError("An object name occurs in more than one sweep.")
    sweep = {scene: names.pop() for scene, names in sweeps.items()}
    old_objects = {json.loads(line)["scene_id"] for line in OLD_DATASET.open()}
    test = sorted(s for s, name in sweep.items() if name in TEST_SWEEPS)
    new_dev = sorted(s for s, name in sweep.items() if name in NEW_DEV_SWEEPS)
    old = sorted(s for s in sweep if s in old_objects)
    if set(test) & old_objects or set(new_dev) & old_objects or len(test) + len(new_dev) + len(old) != len(sweep):
        raise ValueError("Cohort pools overlap or miss objects.")
    shuffled = old[:]
    random.Random(VALIDATION_SEED).shuffle(shuffled)
    validation = sorted(shuffled[:VALIDATION_OBJECTS])
    old_train = sorted(set(old) - set(validation))
    full_train = sorted(old_train + new_dev)
    curve_order = full_train[:]
    random.Random(CURVE_SEED).shuffle(curve_order)
    arms = {"old": old_train, "full": full_train}
    for fraction in CURVE_FRACTIONS:
        arms[f"curve{round(fraction * 100)}"] = sorted(curve_order[:round(fraction * len(full_train))])
    return {"test": test, "validation": validation, "arms": arms, "sweep_by_object": sweep}


def tier_data(classes, kind, gains, training, raw):
    cutoffs = gains.new_tensor(CUTOFFS[classes])
    levels = torch.bucketize(gains, cutoffs, right=False)  # A gain exactly at a cutoff takes the lower tier.
    train_levels = levels[training]
    counts = torch.bincount(train_levels, minlength=classes)
    if (counts == 0).any():
        raise ValueError("A tier has no training actions.")
    reps = torch.stack([gains[training][train_levels == k].mean() for k in range(classes)])
    prior = counts.float() + .5
    if kind == "lvsm":
        center = raw[training].mean(0)
        std = raw[training].std(0, unbiased=False).clamp_min(1e-5)
    else:
        center, std = raw.new_zeros(raw.shape[1]), raw.new_ones(raw.shape[1])
    return dict(features=(raw - center) / std, levels=levels, center=center, std=std, gains=gains,
                calibration=GainTiers(cutoffs, reps), log_prior=(prior / prior.sum()).log(),
                model_kind=kind, upper_inclusive=True), counts.tolist()


def run_fit(job):
    recipe, arm, seed, output = job
    classes, kind, widths, gamma = RECIPES[recipe]
    baseline.DATA.clear()
    baseline.DATA.update(STATE["data"][(recipe, arm)])
    baseline.DATA.update(samples=STATE["samples"], indices=STATE["indices"][arm])
    torch.set_num_threads(1)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    row = baseline.fit(widths, seed, output, focal_gamma=gamma)
    return recipe, arm, row


def per_object_ranking(samples, scores, gains):
    """Per-object mean of within-context Spearman and selection regret, as in classification_metrics."""
    slates = defaultdict(list)
    for i, sample in enumerate(samples):
        slates[context_key(sample)].append(i)
    rows = defaultdict(list)
    for indices in slates.values():
        if len(indices) < 2:
            continue
        y, s = gains[indices], scores[indices]
        picked = y[np.isclose(s, s.max(), rtol=1e-7, atol=1e-9)].mean()
        a, p = (np.unique(v, return_inverse=True, return_counts=True) for v in (y, s))
        ranks = [(c.cumsum() - (c + 1) / 2)[inv] for _, inv, c in (a, p)]
        ranks = [r - r.mean() for r in ranks]
        norm = np.linalg.norm(ranks[0]) * np.linalg.norm(ranks[1])
        rho = float(np.clip(ranks[0] @ ranks[1] / norm, -1, 1)) if norm else np.nan
        rows[samples[indices[0]].scene_id].append((rho, float(y.max() - picked)))
    return {scene: (np.nanmean([r[0] for r in v]) if any(np.isfinite(r[0]) for r in v) else np.nan,
                    np.mean([r[1] for r in v])) for scene, v in rows.items()}


@torch.no_grad()
def score(recipe, arm, output, split):
    classes, kind, widths, _ = RECIPES[recipe]
    data = STATE["data"][(recipe, arm)]
    baseline.DATA.clear()
    baseline.DATA.update(data, samples=STATE["samples"])
    indices = STATE["split_indices"][split]
    samples = [STATE["samples"][i] for i in indices]
    gains = data["gains"][indices]
    levels = data["levels"][indices]
    model = baseline.build_study_head(widths).eval()
    per_seed, hits, rankings = [], [], []
    for seed in SEEDS:
        path = output / "checkpoints" / f"{baseline.name(widths)}-seed{seed}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        prediction = decode_probabilities(model(data["features"][indices]), data["calibration"].representatives)
        metrics = classification_metrics(samples, prediction, gains, levels)
        top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
        hits.append(torch.stack((prediction.tier == levels, (top2 == levels[:, None]).any(1))).numpy())
        ranking = per_object_ranking(samples, prediction.expected_tier.numpy(), gains.numpy())
        regret = np.mean([v[1] for v in ranking.values()])
        if not np.isclose(regret, metrics["selection_regret_db"]):
            raise ValueError("Per-object regret does not reproduce classification_metrics.")
        rankings.append(ranking)
        per_seed.append({"recipe": recipe, "arm": arm, "seed": seed, "split": split, **metrics})
    return per_seed, np.mean(hits, axis=0), rankings


def heuristic_scores(samples):
    poses = np.array([np.asarray(s.candidate_pose, float).reshape(4, 4) for s in samples])
    centers = poses[:, :3, 3] / np.linalg.norm(poses[:, :3, 3], axis=1, keepdims=True)
    test_angle = np.degrees(np.arccos(np.clip(centers @ TEST_CAMERAS.T, -1, 1))).min(1)
    novelty = []
    for sample, center in zip(samples, centers):
        context = np.array([np.asarray(p, float).reshape(4, 4)[:3, 3] for p in sample.context_poses])
        context /= np.linalg.norm(context, axis=1, keepdims=True)
        novelty.append(np.degrees(np.arccos(np.clip(context @ center, -1, 1))).min())
    return {"nearest-test-camera": -test_angle, "most-novel": np.array(novelty),
            "uniform": np.zeros(len(samples))}


def bootstrap_delta(objects, per_object_ref, per_object_new, draws):
    """Paired object bootstrap of a difference in object-averaged metrics."""
    ref = np.array([per_object_ref[o] for o in objects])
    new = np.array([per_object_new[o] for o in objects])
    ok = np.isfinite(ref) & np.isfinite(new)
    diff = (new - ref)
    samples = np.array([np.nanmean(np.where(ok[d], diff[d], np.nan)) for d in draws])
    return float(np.nanmean(diff[ok])), *np.quantile(samples, [.025, .975]).tolist()


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--score-only", action="store_true", help="Rescore existing checkpoints.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not args.score_only:
        args.output.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()
    samples = load_actions(DATASET, VIEWS)
    split = build_split(samples)
    index_of = defaultdict(list)
    for i, sample in enumerate(samples):
        index_of[sample.scene_id].append(i)
    gather = lambda objects: [i for o in objects for i in index_of[o]]
    split_indices = {"test": gather(split["test"]), "validation": gather(split["validation"])}
    indices = {arm: {"train": gather(objs), "validation": split_indices["validation"],
                     "test": split_indices["test"]} for arm, objs in split["arms"].items()}
    gains = signed_gains(samples)
    store = FeatureStore(FEATURES)
    raw = {"lvsm": store.matrix(samples), "pose-only": classifier_inputs(samples)}
    data, class_counts = {}, {}
    jobs = []
    for recipe, (classes, kind, _, _) in RECIPES.items():
        arms = ("old", "full") + (tuple(f"curve{round(f * 100)}" for f in CURVE_FRACTIONS) if recipe == MAIN else ())
        for arm in arms:
            data[(recipe, arm)], class_counts[f"{recipe}/{arm}"] = tier_data(
                classes, kind, gains, indices[arm]["train"], raw[kind])
            jobs.extend((recipe, arm, seed, args.output / recipe / arm) for seed in SEEDS)
    STATE.update(samples=samples, indices=indices, split_indices=split_indices, data=data)
    counts = {arm: {"objects": len(objs), "actions": len(indices[arm]["train"])} for arm, objs in split["arms"].items()}
    print(json.dumps({"test": [len(split["test"]), len(split_indices["test"])],
                      "validation": [len(split["validation"]), len(split_indices["validation"])],
                      "train": counts}), flush=True)

    if not args.score_only:
        (args.output / "split.json").write_text(json.dumps(
            {"rule": "test = cohorts G and H (never used before); validation = 58 seeded objects of the "
                     "six-sweep pool, shared by every arm; old = remaining six-sweep objects; full = old + "
                     "cohorts E and F; curveNN = nested seeded subsets of full.",
             "test_sweeps": TEST_SWEEPS, "new_development_sweeps": NEW_DEV_SWEEPS,
             "validation_seed": VALIDATION_SEED, "curve_seed": CURVE_SEED,
             "test": split["test"], "validation": split["validation"], "arms": split["arms"]}, indent=1) + "\n")
        (args.output / "protocol.json").write_text(json.dumps({
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "dataset": str(DATASET.relative_to(ROOT)), "features": str(FEATURES.relative_to(ROOT)),
            "feature_identity": store.identity, "torch_version": str(torch.__version__), "threads_per_fit": 1,
            "seeds": SEEDS, "epochs": baseline.EPOCHS, "batch_size": baseline.BATCH,
            "label_smoothing": baseline.SMOOTHING, "dropout": baseline.DROPOUT, "learning_rate": .003,
            "weight_decay": .1, "checkpoint_metric": "validation RPS", "cutoffs": CUTOFFS,
            "cutoff_convention": "upper-inclusive (gain at a cutoff takes the lower tier)",
            "recipes": {k: {"classes": v[0], "model_kind": v[1], "hidden_widths": v[2], "focal_gamma": v[3]}
                        for k, v in RECIPES.items()},
            "train_class_counts": class_counts, "arm_sizes": counts,
            "test_size": [len(split["test"]), len(split_indices["test"])],
            "validation_size": [len(split["validation"]), len(split_indices["validation"])],
        }, indent=1) + "\n")
        validation = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for future in as_completed([pool.submit(run_fit, job) for job in jobs]):
                recipe, arm, row = future.result()
                validation.append({"recipe": recipe, "arm": arm, **row})
                print(f"{recipe}/{arm} seed={row['seed']} val top1={row['accuracy']:.4f} "
                      f"top2={row['top2_accuracy']:.4f} epoch={row['best_epoch']} {row['seconds']:.0f}s", flush=True)
        write_csv(args.output / "validation_by_seed.csv", sorted(validation, key=lambda r: (r["recipe"], r["arm"], r["seed"])))

    # Score every arm on the frozen test cohorts.
    test_samples = [samples[i] for i in split_indices["test"]]
    test_gains = gains[split_indices["test"]].numpy()
    objects = sorted({s.scene_id for s in test_samples})
    positions = defaultdict(list)
    for p, s in enumerate(test_samples):
        positions[s.scene_id].append(p)
    rng = np.random.default_rng(77)
    draws = rng.integers(len(objects), size=(10000, len(objects)))
    per_seed, hits, rankings = [], {}, {}
    for recipe, arm in data:
        rows, hits[(recipe, arm)], rankings[(recipe, arm)] = score(recipe, arm, args.output / recipe / arm, "test")
        per_seed.extend(rows)
    write_csv(args.output / "test_by_seed.csv", per_seed)

    def object_metric(r, k):  # mean over seeds of per-object values
        return {o: np.nanmean([seed[o][k] if o in seed else np.nan for seed in r]) for o in objects}

    summary = []
    for (recipe, arm), h in hits.items():
        rows = [r for r in per_seed if r["recipe"] == recipe and r["arm"] == arm]
        row = {"recipe": recipe, "arm": arm, "train_objects": counts[arm]["objects"],
               "train_actions": counts[arm]["actions"]}
        for metric in ("accuracy", "top2_accuracy", "rps", "within_context_spearman", "selection_regret_db"):
            values = [r[metric] for r in rows]
            row[metric] = float(np.mean(values))
            row[f"{metric}_seed_sd"] = float(np.std(values, ddof=1))
        summary.append(row)
    heuristics = heuristic_scores(test_samples)
    for heuristic, scores in heuristics.items():
        ranking = per_object_ranking(test_samples, scores, test_gains)
        rankings[(heuristic, "none")] = [ranking]
        summary.append({"recipe": heuristic, "arm": "none",
                        "within_context_spearman": float(np.nanmean([v[0] for v in ranking.values()])),
                        "selection_regret_db": float(np.mean([v[1] for v in ranking.values()]))})
    write_csv(args.output / "test_summary.csv", summary)

    deltas = []
    counts_by_object = np.array([len(positions[o]) for o in objects])
    for recipe in RECIPES:
        for arm in [a for (r, a) in hits if r == recipe and a != "old"]:
            ref, new = hits[(recipe, "old")], hits[(recipe, arm)]
            for m, metric in enumerate(("accuracy", "top2_accuracy")):
                diff = np.array([(new[m, positions[o]] - ref[m, positions[o]]).sum() for o in objects])
                boot = diff[draws].sum(1) / counts_by_object[draws].sum(1)
                deltas.append({"recipe": recipe, "comparison": f"{arm} - old", "metric": metric,
                               "delta": float(diff.sum() / counts_by_object.sum()),
                               "paired_object_95_low": float(np.quantile(boot, .025)),
                               "paired_object_95_high": float(np.quantile(boot, .975))})
            for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
                d, lo, hi = bootstrap_delta(objects, object_metric(rankings[(recipe, "old")], k),
                                            object_metric(rankings[(recipe, arm)], k), draws)
                deltas.append({"recipe": recipe, "comparison": f"{arm} - old", "metric": metric, "delta": d,
                               "paired_object_95_low": lo, "paired_object_95_high": hi})
    # LVSM main head against the pose-only head and the best heuristic, both trained on full data.
    for other in ("pose-6tier-set32/full", "nearest-test-camera/none"):
        r, a = other.split("/")
        for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
            d, lo, hi = bootstrap_delta(objects, object_metric(rankings[(r, a)], k),
                                        object_metric(rankings[(MAIN, "full")], k), draws)
            deltas.append({"recipe": MAIN, "comparison": f"full - {other}", "metric": metric, "delta": d,
                           "paired_object_95_low": lo, "paired_object_95_high": hi})
    write_csv(args.output / "paired_test_deltas.csv", deltas)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
