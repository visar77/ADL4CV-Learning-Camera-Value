"""Cross-validate DA3-LARGE-1.1 token, geometry and visual-hull features on development objects.

Same five object folds, fit seeds, tier cutoffs and 32-unit recipe as
experiments/fastgs_extended_data/cv_fusion.py; the frozen G/H objects are excluded.
Arms:
  pose        relative-pose set encoder (reproduces cv_fusion "pose")
  pose_hull   pose encoder + 10 hull + 20 projected-depth features in its correction MLP
  pose_da3    pose encoder + hull/geometry + PCA-64 of visible tokens (layers 15, 23) and of the
              context foreground token (layer 23); PCA is fitted on each fold's training rows
  da3         MLP-32 on the pose_da3 extras alone (compare with lvsm)
  lvsm        MLP 768-32 on the production LVSM cache (reproduces cv_fusion "lvsm")
With --texture, two more arms add the 8 image-texture features (texture.py):
  pose_texture       pose encoder + texture
  pose_da3_texture   pose_da3 extras + texture
With --extra dinov3,lvsm (the cache must hold them), per extra backbone:
  pose_dino      pose encoder + hull/geometry + PCA-64 of DINOv3 visible L12, L24 and context L24
  pose_lvsmtok   pose encoder + hull/geometry + PCA-64 of LVSM-encoder visible and context tokens
  pose_all       pose_da3 extras + every requested extra's PCA blocks
Two training-free scores (hull novel-pixel and novel-surface fractions) are ranked as well.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.fastgs_extended_data import cv_fusion, study
from experiments.fastgs_six_class_head_capacity import run as baseline
from lvsm_features import FeatureStore, context_identity, feature_identity
from src.data.records import signed_gains
from src.data.splits import load_actions
from src.models.classifier import decode_probabilities
from src.models.heads import PoseGainHead
from src.utils.file_io import image_hashes
from src.utils.scoring import classification_metrics, classifier_inputs
from da3_geometry.hull import HULL_COLUMNS
from da3_geometry.texture import TEXTURE_COLUMNS
from da3_geometry.tokens import CHANNELS, COMPATIBLE_FORMATS, EXTRA_SHAPES, FORMAT, LAYERS, VIEW_GRID
from da3_geometry.views import EXTRAS

ARMS = ("pose", "pose_hull", "pose_da3", "da3", "lvsm")
COMPARISONS = (("pose_hull", "pose"), ("pose_da3", "pose"), ("pose_da3", "lvsm"), ("da3", "lvsm"), ("lvsm", "pose"))
TEXTURE_ARMS = ("pose_texture", "pose_da3_texture")
TEXTURE_COMPARISONS = (("pose_texture", "pose"), ("pose_da3_texture", "pose_da3"), ("pose_da3_texture", "lvsm"))
EXTRA_ARMS = {"dinov3": "pose_dino", "lvsm": "pose_lvsmtok"}
EXTRA_COMPARISONS = {"pose_dino": ("pose", "pose_da3", "lvsm"), "pose_lvsmtok": ("pose", "pose_da3", "lvsm"),
                     "pose_all": ("pose", "pose_da3", "lvsm")}
HEURISTICS = ("novel_pixel_fraction", "novel_surface_fraction")
PCA_DIM = 64
REFERENCE = Path(__file__).resolve().parents[1] / "experiments/fastgs_extended_data/cv-fusion-20261213"
STATE = {}


def make_folds(samples):
    """cv_fusion's object folds, rebuilt and checked against its saved folds.json."""
    split = study.build_split(samples)
    test_objects = set(split["test"])
    development = sorted({s.scene_id for s in samples} - test_objects)
    shuffled = development[:]
    random.Random(cv_fusion.FOLD_SEED).shuffle(shuffled)
    fold_objects = [sorted(shuffled[k::cv_fusion.FOLDS]) for k in range(cv_fusion.FOLDS)]
    reference = json.loads((REFERENCE / "folds.json").read_text())
    if reference["folds"] != fold_objects or reference["fold_seed"] != cv_fusion.FOLD_SEED:
        raise ValueError("Rebuilt folds differ from the cv_fusion reference folds.")
    rows_of = defaultdict(list)
    for i, sample in enumerate(samples):
        rows_of[sample.scene_id].append(i)
    gather = lambda objects: [i for o in objects for i in rows_of[o]]
    folds = []
    for k in range(cv_fusion.FOLDS):
        val = (k + 1) % cv_fusion.FOLDS
        train = [o for j in range(cv_fusion.FOLDS) if j not in (k, val) for o in fold_objects[j]]
        folds.append({"train": gather(train), "validation": gather(fold_objects[val]), "test": gather(fold_objects[k])})
    return folds, development, test_objects


def load_da3(path, samples, rows, synthetic, extra=()):
    """Per-sample DA3 (and extra-backbone) blocks, zeros outside `rows`, joined by image-and-camera fingerprint."""
    hashes = image_hashes([samples[i] for i in rows])
    keys = {i: feature_identity(samples[i], hashes) for i in rows}
    n = len(samples)
    d = dict(hull=torch.zeros(n, len(HULL_COLUMNS)), geometry=torch.zeros(n, 20),
             texture=torch.zeros(n, len(TEXTURE_COLUMNS)), visible=torch.zeros(n, len(LAYERS), 1024),
             context=torch.zeros(n, 1024))
    for name in extra:
        d[f"visible_{name}"], d[f"context_{name}"] = torch.zeros(n, *EXTRA_SHAPES[name]), torch.zeros(n, EXTRA_SHAPES[name][1])
    if synthetic:
        generator = torch.Generator().manual_seed(0)
        target = torch.tensor(rows)
        for field, block in d.items():
            draw = torch.rand if field in ("hull", "geometry", "texture") else torch.randn
            block[target] = draw(len(rows), *block.shape[1:], generator=generator)
        return d, {"synthetic": True, "extras": list(extra)}
    cache = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)  # v3 caches are several GB
    if cache.get("format") not in COMPATIBLE_FORMATS:
        raise ValueError(f"{path} is not a {FORMAT} cache. Re-run tokens.py.")
    absent = [name for name in extra if name not in cache["extras"]]
    if absent:
        raise ValueError(f"{path} has no {', '.join(absent)} tokens. Extract them with tokens.py --extra.")
    index = {k: j for j, k in enumerate(cache["keys"])}
    missing = sum(keys[i] not in index for i in rows)
    if missing:
        raise ValueError(f"DA3 cache misses {missing} development actions (images or cameras differ).")
    order = torch.tensor([index[keys[i]] for i in rows])
    target = torch.tensor(rows)
    contexts = cache["context_index"][order]
    for field in ("hull", "geometry", "visible", "texture"):
        d[field][target] = cache[field][order].float()
    d["context"][target] = cache["context_tokens"][contexts, -1].float()
    for name in extra:
        d[f"visible_{name}"][target] = cache[f"visible_{name}"][order].float()
        d[f"context_{name}"][target] = cache[f"context_tokens_{name}"][contexts, -1].float()
    return d, {"identity": cache["identity"], "identities": cache["identities"], "spec": cache["spec"],
               "extra_specs": cache["extra_specs"], "stats": cache["stats"], "extras": list(extra)}


VIEW_BACKBONES = ("da3", "dinov3", "lvsm")


def load_view_contexts(path, samples, rows, names=VIEW_BACKBONES, grid=False, synthetic=False):
    """Candidate-independent per-view encodings (tokens.py v3) for the contexts of `rows`.

    Returns a dict with context_of [n] (row -> context, -1 outside rows), views [C] (views per context),
    offsets [C + 1] into the flat per-view arrays, and per backbone name: tokens [sum V, channels] (last
    layer) and, with grid, grid [sum V, VIEW_GRID**2, channels] (half precision) and grid_foreground
    [sum V, VIEW_GRID**2].
    Views follow each sample's context order, the order of its relative pose tokens."""
    hashes = image_hashes([samples[i] for i in rows])
    first = {}
    for i in rows:
        first.setdefault(context_identity(samples[i], hashes), i)
    local = {key: j for j, key in enumerate(first)}
    context_of = torch.full((len(samples),), -1, dtype=torch.long)
    for i in rows:
        context_of[i] = local[context_identity(samples[i], hashes)]
    views = torch.tensor([len(samples[i].context_poses) for i in first.values()])
    out = dict(context_of=context_of, views=views, offsets=torch.cat((torch.zeros(1, dtype=torch.long), views.cumsum(0))))
    channels = {"da3": CHANNELS, **{n: shape[1] for n, shape in EXTRA_SHAPES.items()}}
    cells = VIEW_GRID * VIEW_GRID
    if synthetic:
        generator = torch.Generator().manual_seed(0)
        total = int(views.sum())
        for name in names:
            out[name] = dict(tokens=torch.randn(total, channels[name], generator=generator))
            if grid:
                out[name].update(grid=torch.randn(total, cells, channels[name], generator=generator).half(),
                                 grid_foreground=torch.rand(total, cells, generator=generator))
        return out
    cache = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if "context_view_offsets" not in cache:
        raise ValueError(f"{path} has no per-view context encodings. Re-run tokens.py (format v3).")
    index = {k: j for j, k in enumerate(cache["keys"])}
    actions = [index.get(feature_identity(samples[i], hashes)) for i in first.values()]
    if None in actions:
        raise ValueError(f"View cache misses {actions.count(None)} contexts (images or cameras differ).")
    contexts = cache["context_index"][torch.tensor(actions)]
    cached = cache["context_view_offsets"]
    if not torch.equal(cached[contexts + 1] - cached[contexts], views):
        raise ValueError("View cache and samples disagree on the number of context views.")
    flat = torch.cat([torch.arange(int(cached[c]), int(cached[c + 1])) for c in contexts])
    for name in names:
        suffix = "" if name == "da3" else f"_{name}"
        out[name] = dict(tokens=cache[f"context_view_tokens{suffix}"][flat, -1].float())
        if grid:
            out[name].update(grid=cache[f"context_view_grid{suffix}"][flat].reshape(len(flat), cells, -1),
                             grid_foreground=cache[f"context_view_grid_foreground{suffix}"][flat].reshape(len(flat), cells).float())
    return out


def pca(blocks, training):
    """Project each token block on its top PCA_DIM training components (exact eigendecomposition)."""
    out = []
    for block in blocks:
        x = block.double()
        center = x[training].mean(0)
        centered = x[training] - center
        _, vectors = torch.linalg.eigh(centered.T @ centered)
        out.append(((x - center) @ vectors[:, -PCA_DIM:].flip(1)).float())
    return torch.cat(out, 1)


def token_blocks(d, name):
    """Visible blocks per layer plus the last-layer context block."""
    visible = d["visible" if name == "da3" else f"visible_{name}"]
    return [visible[:, j] for j in range(visible.shape[1])] + [d["context" if name == "da3" else f"context_{name}"]]


def extras(fold):
    training = STATE["folds"][fold]["train"]
    d = STATE["da3"]
    geometry = torch.cat((d["hull"], d["geometry"]), 1)
    tokens = pca(token_blocks(d, "da3"), training)
    texture = d["texture"]
    out = {"pose_hull": geometry, "pose_da3": torch.cat((geometry, tokens), 1), "pose_texture": texture,
           "pose_da3_texture": torch.cat((geometry, tokens, texture), 1)}
    if STATE["extra"]:
        reduced = {name: pca(token_blocks(d, name), training) for name in STATE["extra"]}
        for name, block in reduced.items():
            out[EXTRA_ARMS[name]] = torch.cat((geometry, block), 1)
        out["pose_all"] = torch.cat((geometry, tokens, *reduced.values()), 1)
    return out


def build(arm, classes, dim):
    if arm == "lvsm":
        return baseline.build_head(cv_fusion.EMBEDDING_DIM, (32,), classes)
    if arm == "da3":
        return baseline.build_head(dim, (32,), classes)
    return PoseGainHead(dim, baseline.DROPOUT, 32, output_dim=classes)


def prepare(arm, classes, fold):
    """Fold labels; train-only standardization of the non-pose inputs (as cv_fusion)."""
    indices = STATE["folds"][fold]
    training = indices["train"]
    if arm == "lvsm":
        raw = STATE["lvsm"]
    elif arm == "pose":
        raw = STATE["pose"].new_zeros(len(STATE["pose"]), 0)
    else:
        raw = STATE["extras"][fold]["pose_da3" if arm == "da3" else arm]
    data, _ = study.tier_data(classes, "lvsm", STATE["gains"], training, raw)
    dim = data["features"].shape[1]
    if arm.startswith("pose"):
        data["features"] = torch.cat((data["features"], STATE["pose"]), dim=1)
    data["model_kind"] = arm
    return data, indices, dim


def run_fit(job):
    arm, classes, fold, seed, output = job
    data, indices, dim = prepare(arm, classes, fold)
    baseline.DATA.clear()
    baseline.DATA.update(data, samples=STATE["samples"], indices=indices)
    baseline.build_study_head = lambda _widths: build(arm, classes, dim if arm != "pose" else 0)
    torch.set_num_threads(1)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    return job, baseline.fit((32,), seed, output)


@torch.no_grad()
def predict(arm, classes, fold, seed, output):
    data, indices, dim = prepare(arm, classes, fold)
    head = build(arm, classes, dim if arm != "pose" else 0).eval()
    state = torch.load(output / "checkpoints" / f"mlp-32-seed{seed}.pt", map_location="cpu", weights_only=True)
    head.load_state_dict(state["model"])
    rows = indices["test"]
    return rows, decode_probabilities(head(data["features"][rows]), data["calibration"].representatives), data["levels"][rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=Path, help="tokens.pt from da3_geometry/tokens.py")
    parser.add_argument("--synthetic", action="store_true", help="Random DA3 features: checks the pipeline and "
                        "that pose/lvsm reproduce the cv_fusion reference")
    parser.add_argument("--texture", action="store_true", help="Also fit the two texture arms")
    parser.add_argument("--extra", default="", help="Comma list of extra token backbones to fit: dinov3,lvsm")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if (args.tokens is None) == (not args.synthetic):
        parser.error("Pass exactly one of --tokens and --synthetic.")
    extra = tuple(n for n in EXTRAS if n in args.extra.split(","))
    if set(filter(None, args.extra.split(","))) - set(extra):
        parser.error(f"Choose extras from {', '.join(EXTRAS)}.")
    args.output.mkdir(parents=True, exist_ok=True)
    extra_arms = tuple(EXTRA_ARMS[n] for n in extra) + (("pose_all",) if extra else ())
    arms = ARMS + (TEXTURE_ARMS if args.texture else ()) + extra_arms
    comparisons = (COMPARISONS + (TEXTURE_COMPARISONS if args.texture else ())
                   + tuple((arm, ref) for arm in extra_arms for ref in EXTRA_COMPARISONS[arm]))
    torch.set_num_threads(4)
    started = time.monotonic()

    samples = load_actions(study.DATASET, study.VIEWS)
    folds, development, test_objects = make_folds(samples)
    rows = sorted(i for f in folds for i in f["test"])
    if {samples[i].scene_id for i in rows} & test_objects:
        raise ValueError("A frozen test object entered cross-validation.")
    da3, provenance = load_da3(args.tokens, samples, rows, args.synthetic, extra)
    store = FeatureStore(study.FEATURES)
    STATE.update(samples=samples, gains=signed_gains(samples), lvsm=store.matrix(samples),
                 pose=classifier_inputs(samples), folds=folds, da3=da3, extra=extra)
    STATE["extras"] = [extras(k) for k in range(cv_fusion.FOLDS)]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (args.output / "protocol.json").write_text(json.dumps({
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "lvsm_identity": store.identity,
        "da3": provenance, "arms": arms, "pca_dim": PCA_DIM, "class_counts": cv_fusion.CLASS_COUNTS,
        "cutoffs": study.CUTOFFS, "folds": cv_fusion.FOLDS, "fold_seed": cv_fusion.FOLD_SEED,
        "seeds": cv_fusion.SEEDS, "epochs": baseline.EPOCHS, "batch_size": baseline.BATCH,
        "label_smoothing": baseline.SMOOTHING, "dropout": baseline.DROPOUT,
        "checkpoint_metric": "validation RPS on the next fold", "development_objects": len(development),
        "development_actions": len(rows), "excluded_test_objects": len(test_objects),
    }, indent=1, default=str) + "\n")
    print(f"{len(development)} development objects, {len(rows)} actions; {len(test_objects)} G/H objects excluded.",
          flush=True)

    jobs = [(a, c, k, s, args.output / f"{c}tier" / a / f"fold{k}")
            for c in cv_fusion.CLASS_COUNTS for a in arms for k in range(cv_fusion.FOLDS) for s in cv_fusion.SEEDS]
    jobs = [j for j in jobs if not (j[4] / "checkpoints" / f"mlp-32-seed{j[3]}.pt").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(run_fit, job) for job in jobs]):
            (a, c, k, s, _), row = future.result()
            print(f"{c}tier {a} fold{k} seed={s} val top1={row['accuracy']:.4f} epoch={row['best_epoch']}", flush=True)

    objects = development
    draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
    ordered = [samples[i] for i in rows]
    gains = STATE["gains"][rows]
    summary, deltas, per_seed = [], [], []
    for name in HEURISTICS:
        scores = da3["hull"][rows, HULL_COLUMNS.index(name)].numpy()
        ranking = study.per_object_ranking(ordered, scores, gains.numpy())
        summary.append({"classes": "-", "model": f"heuristic:{name}",
                        "within_context_spearman": float(np.nanmean([v[0] for v in ranking.values()])),
                        "selection_regret_db": float(np.mean([v[1] for v in ranking.values()]))})
    for classes in cv_fusion.CLASS_COUNTS:
        pooled = {}
        for arm in arms:
            hits, ranking_by_seed = [], []
            for seed in cv_fusion.SEEDS:
                order, probabilities, levels = [], [], []
                for k in range(cv_fusion.FOLDS):
                    r, prediction, lv = predict(arm, classes, k, seed, args.output / f"{classes}tier" / arm / f"fold{k}")
                    order.extend(r); probabilities.append(prediction.probabilities); levels.append(lv)
                probabilities, levels = torch.cat(probabilities), torch.cat(levels)
                permutation = np.argsort(order)
                probabilities, levels = probabilities[permutation], levels[permutation]
                prediction = decode_probabilities(probabilities.log(), gains.new_zeros(classes))
                metrics = classification_metrics(ordered, prediction, gains, levels)
                top2 = probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
                hit = torch.stack((prediction.tier == levels, (top2 == levels[:, None]).any(1))).numpy()
                per_tier = [hit[:, (levels == t).numpy()].mean(1) for t in range(classes)]
                metrics.update(macro_top1=float(np.mean([p[0] for p in per_tier])),
                               **{f"tier{t}_top1": float(p[0]) for t, p in enumerate(per_tier)})
                hits.append(hit)
                ranking_by_seed.append(study.per_object_ranking(ordered, prediction.expected_tier.numpy(), gains.numpy()))
                per_seed.append({"classes": classes, "model": arm, "seed": seed, **metrics})
            seeds = [r for r in per_seed if r["classes"] == classes and r["model"] == arm]
            row = {"classes": classes, "model": arm}
            for key in ("accuracy", "top2_accuracy", "macro_top1", "rps", "within_context_spearman",
                        "selection_regret_db", *(f"tier{t}_top1" for t in range(classes))):
                row[key] = float(np.mean([r[key] for r in seeds]))
            row["accuracy_seed_sd"] = float(np.std([r["accuracy"] for r in seeds], ddof=1))
            summary.append(row)
            positions = defaultdict(list)
            for p, i in enumerate(rows):
                positions[samples[i].scene_id].append(p)
            pooled[arm] = (np.mean(hits, axis=0), ranking_by_seed, positions)
        counts = np.array([len(pooled["pose"][2][o]) for o in objects])
        for new, ref in comparisons:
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

    with (REFERENCE / "cv_summary.csv").open() as handle:
        reference = {(r["classes"], r["model"]): r for r in csv.DictReader(handle)}
    for row in summary:
        ref = reference.get((str(row["classes"]), row["model"]))
        if ref is not None:
            gap = max(abs(float(ref[m]) - row[m]) for m in ("accuracy", "top2_accuracy", "within_context_spearman"))
            print(f"{row['classes']}tier {row['model']}: max |difference| to cv_fusion reference {gap:.2e}", flush=True)
    for row in summary:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ("classes", "model", "accuracy", "top2_accuracy", "within_context_spearman",
                                   "selection_regret_db")}), flush=True)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
