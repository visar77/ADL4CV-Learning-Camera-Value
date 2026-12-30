"""Context-first heads: relate the context views to each other, then read the result out for a candidate.

Every context view becomes one token from candidate-independent inputs only: the PCA of its own
foreground-mean token per backbone (DA3 layer 23, DINOv3 layer 24, LVSM encoder; tokens.py v3
context_view_tokens*), optionally the PCA of its 4x4 foreground-pooled grid, and its pose in the
context frame (src.utils.geometry.context_frame: first-camera orientation, mean centre, extent).
ContextFirstHead runs self-attention over these tokens without any candidate information, then adds
each view's pose relative to the candidate and pools with candidate-query cross-attention, mean and
max. Arms differ only in the number of view-view attention blocks and the candidate-specific extras:

  ctx_pool       0 context blocks (no view-view relations)
  ctx_attn       2 context blocks
  ctx_pool_da3   ctx_pool + the pose_da3 candidate features (hull/depth 30 + PCA of DA3 readouts 192)
  ctx_attn_da3   ctx_attn + the same

Seeds 77-79, fixed and dynamic six-class boundaries, checkpoints by validation RPS (I/J), test K/L,
paired object bootstraps of each _attn arm against its _pool twin. --synthetic-views replaces the
per-view encodings with noise of the right shapes (pipeline check before the v3 cache exists).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import run
import pose_jitter
from pose_jitter import pose9
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study
from src.data.batches import collate_cameras
from src.models.classifier import classification_loss, decode_probabilities, ranked_probability_score
from src.models.heads import ContextFirstHead
from src.utils.geometry import RELATIVE_POSE_DIM, apply_frame, context_frame
from src.utils.scoring import classification_metrics
from train import SCHEDULER_OPTIONS

ARMS = {"ctx_pool": (0, None), "ctx_attn": (2, None), "ctx_pool_da3": (0, "pose_da3"), "ctx_attn_da3": (2, "pose_da3")}
PAIRS = (("ctx_attn", "ctx_pool"), ("ctx_attn_da3", "ctx_pool_da3"))
RECIPE = dict(lr=1e-3, weight_decay=.05, smoothing=.1, batch=128, dropout=.2, width=64, heads=4, hidden=32,
              epochs=100, clip=1., pose_jitter=pose_jitter.DEFAULT)
VIEW_PCA, GRID_PCA = 64, 8
GEOMETRY = 30  # leading hull and depth columns of the pose_da3 features, before the backbone features
KEYS = ("accuracy", "top2_accuracy", "rps", "within_context_spearman", "selection_regret_db")
STATE = {}


def fit_pca(x, training, dim, chunk=65536):
    """Project x [n, c] on the top `dim` principal components of x[training], in chunks (x may be half)."""
    rows = training.nonzero().squeeze(1)
    center = torch.zeros(x.shape[1], dtype=torch.float64)
    for part in rows.split(chunk):
        center += x[part].double().sum(0)
    center /= len(rows)
    covariance = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
    for part in rows.split(chunk):
        centered = x[part].double() - center
        covariance += centered.T @ centered
    vectors = torch.linalg.eigh(covariance)[1][:, -dim:].flip(1)
    return torch.cat([((x[part].double() - center) @ vectors).float() for part in torch.arange(len(x)).split(chunk)])


def view_inputs(view_contexts, train_contexts, grid):
    """Per-context padded view features [C, Vmax, F] and masks [C, Vmax]: PCA blocks, grid blocks, context-frame pose."""
    views, offsets = view_contexts["views"], view_contexts["offsets"]
    owner = torch.repeat_interleave(torch.arange(len(views)), views)
    training = train_contexts[owner]
    blocks = []
    for name in cv_tokens.VIEW_BACKBONES:
        block = view_contexts[name]
        blocks.append(fit_pca(block["tokens"], training, VIEW_PCA))
        if grid:
            cells = block["grid_foreground"]
            reduced = fit_pca(block["grid"].flatten(0, 1), (training[:, None] & (cells > 0)).flatten(), GRID_PCA)
            reduced = reduced.reshape(*cells.shape, GRID_PCA) * (cells > 0)[..., None]  # empty cells stay zero
            blocks += [reduced.flatten(1), cells]
    features = torch.cat(blocks, 1)
    center, std = features[training].mean(0), features[training].std(0).clamp_min(1e-5)
    features = (features - center) / std
    vmax = STATE["vmax"]
    padded = torch.zeros(len(views), vmax, features.shape[1] + RELATIVE_POSE_DIM)
    mask = torch.arange(vmax)[None] < views[:, None]
    padded[mask] = torch.cat((features, STATE["context_pose"][mask]), 1)
    return padded, mask


def camera_inputs(samples, context_of, first_rows):
    """Candidate-relative view tokens [n, Vmax, 9] with masks, candidate in context frame [n, 9], view poses per context."""
    if RECIPE["pose_jitter"]:
        run.jitter_state()  # before the workers fork
    cameras = collate_cameras(samples)
    mask = cameras["mask"]
    poses = cameras["context_poses"].reshape(*mask.shape, 4, 4)
    frame, scale = context_frame(poses, mask)
    context_pose = pose9(apply_frame(poses, frame, scale)).masked_fill(~mask[..., None], 0)
    candidate = pose9(apply_frame(cameras["candidate_pose"].reshape(-1, 1, 4, 4), frame, scale)[:, 0])
    relative = STATE["pose"].reshape(len(samples), -1, RELATIVE_POSE_DIM + 1)
    if not torch.equal(relative[..., -1].bool(), mask):
        raise ValueError("Relative pose tokens and context cameras disagree on the views.")
    return relative[..., :-1], mask, candidate, context_pose[first_rows]


def build(arm, view_dim, extra_dim, classes=6):
    layers, _ = ARMS[arm]
    return ContextFirstHead(view_dim, extra_dim, width=RECIPE["width"], context_layers=layers, heads=RECIPE["heads"],
                            dropout=RECIPE["dropout"], hidden_dim=RECIPE["hidden"], output_dim=classes)


def extra_features(arm):
    name = ARMS[arm][1]
    if name is None:
        return torch.zeros(len(STATE["samples"]), 0)
    raw = run.STATE["blocks"][name]
    training = STATE["indices"]["train"]
    return (raw - raw[training].mean(0)) / raw[training].std(0, unbiased=False).clamp_min(1e-5)


def logits(model, rows, extra, rotation=None, noise=0.):
    """With a rotation per lattice camera (pose_jitter.py), every pose input follows the rotated cameras.

    noise adds Gaussian noise of that standard deviation to the standardized backbone features of the views
    and of the candidate. Poses, hull and depth features stay clean."""
    context = STATE["context_of"][rows]
    views, relative, candidate = STATE["views"][context], STATE["relative"][rows], STATE["candidate"][rows]
    if rotation is not None:
        relative, in_context, candidate = pose_jitter.pose_inputs(run.jitter_state(), rows, rotation)
        views = torch.cat((views[..., :-RELATIVE_POSE_DIM], in_context), -1)
    extra = extra[rows]
    if noise:
        views, extra = views.clone(), extra.clone()
        views[..., :-RELATIVE_POSE_DIM] += noise * torch.randn_like(views[..., :-RELATIVE_POSE_DIM])
        extra[:, GEOMETRY:] += noise * torch.randn_like(extra[:, GEOMETRY:])
    return model(views, STATE["view_mask"][context], relative, candidate, extra)


def fit(job):
    arm, scheme, seed, output = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    calibration, levels, log_prior, _ = run.STATE["tiers"][scheme]
    extra = extra_features(arm)
    model = build(arm, STATE["views"].shape[-1], extra.shape[1])
    with torch.no_grad():
        model.head[-1].bias.copy_(log_prior)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    train, validation = torch.tensor(STATE["indices"]["train"]), torch.tensor(STATE["indices"]["validation"])
    generator = torch.Generator().manual_seed(seed)
    jitter = pose_jitter.sampler(run.jitter_state(), RECIPE["pose_jitter"]) if RECIPE["pose_jitter"] else None
    step = 0
    best, best_epoch, best_state = float("inf"), 0, None
    (output / "logs").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (output / "logs" / f"seed{seed}.log").open("w") as log, redirect_stdout(log):
        for epoch in range(1, RECIPE["epochs"] + 1):
            model.train()
            total = 0.
            for batch in train[torch.randperm(len(train), generator=generator)].split(RECIPE["batch"]):
                step += 1
                rotation = jitter.rotations(seed, step)[0] if jitter else None
                loss = classification_loss(logits(model, batch, extra, rotation), levels[batch], "softmax-ce",
                                           label_smoothing=RECIPE["smoothing"])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["clip"])
                optimizer.step()
                total += float(loss) * len(batch)
            model.eval()
            with torch.no_grad():
                rps = float(ranked_probability_score(logits(model, validation, extra).softmax(1), levels[validation]))
            scheduler.step(rps)
            if rps < best:
                best, best_epoch = rps, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"epoch {epoch} train_loss {total / len(train):.5f} val_rps {rps:.5f}", flush=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    torch.save({"arm": arm, "scheme": scheme, "seed": seed, "model": best_state, "best_epoch": best_epoch,
                "recipe": RECIPE}, output / "checkpoints" / f"seed{seed}.pt")
    return job, {"best_epoch": best_epoch, "val_rps": best, "seconds": time.monotonic() - started}


@torch.no_grad()
def score(arm, scheme, split, output):
    calibration, levels, _, _ = run.STATE["tiers"][scheme]
    extra = extra_features(arm)
    model = build(arm, STATE["views"].shape[-1], extra.shape[1]).eval()
    rows = torch.tensor(STATE["indices"][split])
    samples = [STATE["samples"][i] for i in rows]
    gains, target = STATE["gains"][rows], levels[rows]
    per_seed, hits, rankings = [], [], []
    for seed in run.SEEDS:
        checkpoint = torch.load(output / "checkpoints" / f"seed{seed}.pt", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        prediction = decode_probabilities(logits(model, rows, extra), calibration.representatives)
        metrics = classification_metrics(samples, prediction, gains, target)
        top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
        hits.append(torch.stack((prediction.tier == target, (top2 == target[:, None]).any(1))).numpy())
        rankings.append(study.per_object_ranking(samples, prediction.expected_tier.numpy(), gains.numpy()))
        per_seed.append({"arm": arm, "scheme": scheme, "split": split, "seed": seed,
                         "best_epoch": checkpoint["best_epoch"], **{k: float(metrics[k]) for k in KEYS}})
    return per_seed, np.mean(hits, axis=0), rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True, help="tokens.pt (v3 for the per-view encodings)")
    parser.add_argument("--lvsm-features", type=Path, default=run.ROOT / "data/fastgs-ijkl/lvsm-features.pt")
    parser.add_argument("--grid", action="store_true", help="Add the 4x4 per-view grids to the view tokens")
    parser.add_argument("--synthetic-views", action="store_true", help="Noise per-view encodings (pipeline check)")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    parser.add_argument("--workers", type=int, default=12)
    pose_jitter.add_option(parser)
    args = parser.parse_args()
    pose_jitter.check_resume(args.output, args.pose_jitter)
    RECIPE["pose_jitter"] = args.pose_jitter
    args.synthetic = False
    RECIPE["epochs"] = args.epochs
    arms = [a for a in args.arms.split(",") if a]
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, split = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples))
    run.STATE["tiers"] = {s: run.tiers(gains, indices["train"], s) for s in run.SCHEMES}
    rows = sorted(i for part in indices.values() for i in part)
    if any(ARMS[a][1] for a in arms):
        run.STATE["blocks"], skipped, provenance = run.feature_blocks(args, samples, rows)
        if "pose_da3" not in run.STATE["blocks"]:
            raise ValueError(f"pose_da3 features unavailable: {skipped.get('pose_da3')}")
    else:
        provenance = {}
    view_contexts = cv_tokens.load_view_contexts(args.tokens, samples, rows, grid=args.grid,
                                                 synthetic=args.synthetic_views)
    context_of = view_contexts["context_of"]
    first_rows = torch.full((len(view_contexts["views"]),), -1, dtype=torch.long)
    for i in reversed(rows):
        first_rows[context_of[i]] = i
    STATE.update(samples=samples, indices=indices, gains=gains, pose=run.STATE["pose"], context_of=context_of)
    relative, mask, candidate, context_pose = camera_inputs(samples, context_of, first_rows)
    STATE.update(relative=relative, candidate=candidate, context_pose=context_pose, vmax=mask.shape[1])
    train_contexts = torch.zeros(len(first_rows), dtype=torch.bool)
    train_contexts[context_of[indices["train"]]] = True
    STATE["views"], STATE["view_mask"] = view_inputs(view_contexts, train_contexts, args.grid)
    del view_contexts
    if not torch.equal(STATE["view_mask"][context_of[rows]], mask[rows]):
        raise ValueError("Per-view encodings and relative pose tokens disagree on the views.")
    (args.output / "protocol.json").write_text(json.dumps({
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "split_rule": split["rule"],
        "arms": {a: ARMS[a] for a in arms}, "recipe": RECIPE, "pose_jitter": RECIPE["pose_jitter"], "view_pca": VIEW_PCA, "grid": args.grid,
        "grid_pca": GRID_PCA if args.grid else None, "view_dim": STATE["views"].shape[-1],
        "contexts": len(first_rows), "synthetic_views": args.synthetic_views, "tokens": str(args.tokens),
        "merged_features": provenance, "scheduler": SCHEDULER_OPTIONS, "seeds": run.SEEDS,
        "checkpoint_metric": "validation RPS",
    }, indent=1, default=str) + "\n")
    print(f"{len(first_rows)} contexts, view tokens {STATE['views'].shape[-1]}-D, arms {arms}", flush=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    jobs = [(a, s, seed, args.output / a / s) for a in arms for s in run.SCHEMES for seed in run.SEEDS]
    jobs = [j for j in jobs if not (j[3] / "checkpoints" / f"seed{j[2]}.pt").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            (a, s, seed, _), row = future.result()
            print(f"{a}/{s} seed={seed} best_epoch={row['best_epoch']} val_rps={row['val_rps']:.5f} "
                  f"({row['seconds']:.0f}s)", flush=True)

    per_seed, summary, deltas = [], [], []
    for split_name in ("validation", "test"):
        part = [samples[i] for i in indices[split_name]]
        objects = sorted({s.scene_id for s in part})
        positions = {o: [p for p, s in enumerate(part) if s.scene_id == o] for o in objects}
        counts = np.array([len(positions[o]) for o in objects])
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        results = {}
        for a in arms:
            for s in run.SCHEMES:
                seeds, hits, rankings = score(a, s, split_name, args.output / a / s)
                per_seed.extend(seeds)
                results[a, s] = hits, rankings
                summary.append({"split": split_name, "arm": a, "scheme": s,
                                **{k: float(np.mean([r[k] for r in seeds])) for k in (*KEYS, "best_epoch")},
                                "accuracy_seed_sd": float(np.std([r["accuracy"] for r in seeds], ddof=1))})
        for new, ref in PAIRS:
            if new not in arms or ref not in arms:
                continue
            for s in run.SCHEMES:
                comparison = f"{new} - {ref} ({s})"
                for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
                    per_object = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in results[v, s][1]])
                                   for o in objects} for v in (ref, new)]
                    d, lo, hi = study.bootstrap_delta(objects, *per_object, draws)
                    deltas.append({"split": split_name, "comparison": comparison, "metric": metric,
                                   "delta": d, "low": lo, "high": hi})
                for m, metric in enumerate(("accuracy", "top2_accuracy")):
                    diff = np.array([(results[new, s][0][m, positions[o]] - results[ref, s][0][m, positions[o]]).sum()
                                     for o in objects])
                    boot = diff[draws].sum(1) / counts[draws].sum(1)
                    deltas.append({"split": split_name, "comparison": comparison, "metric": metric,
                                   "delta": float(diff.sum() / counts.sum()),
                                   "low": float(np.quantile(boot, .025)), "high": float(np.quantile(boot, .975))})
    study.write_csv(args.output / "by_seed.csv", per_seed)
    study.write_csv(args.output / "summary.csv", summary)
    if deltas:
        study.write_csv(args.output / "paired_deltas.csv", deltas)
    for row in summary:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    for row in deltas:
        if row["split"] == "test":
            mark = "*" if row["low"] > 0 or row["high"] < 0 else ""
            print(f"{row['comparison']:36s} {row['metric']:24s} {row['delta']:+.4f} "
                  f"[{row['low']:+.4f}, {row['high']:+.4f}] {mark}", flush=True)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
