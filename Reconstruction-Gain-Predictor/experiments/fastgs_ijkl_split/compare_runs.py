"""Paired object bootstraps between arms of different runs, replayed from their saved checkpoints.

Each run script only compares arms within its own run. This script replays the checkpoints of the
four runs below on validation (I/J) and test (K/L), checks every replay against the run's
summary.csv, and writes output/cross-run-deltas.csv (10,000 object draws, 95 % intervals).
"""
from argparse import Namespace
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import attention_study
import context_first as cf
import run
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study

OUT = HERE / "output"
TOKENS = run.ROOT / "data/fastgs-ijkl/tokens-v3.pt"
BASE, ATTN, STUDY = "run-20261216", "attn-20261217", "attn-study-20261217"
CTX, GRID = "context-first-20261218", "context-first-grid-20261218"
PAIRS = [((CTX, "ctx_pool_da3"), ref) for ref in (
            (BASE, "pose"), (BASE, "lvsm"), (BASE, "pose_da3"), (BASE, "pose_dino"), (BASE, "pose_lvsmtok"),
            (BASE, "pose_all"), (ATTN, "pose_da3"), (ATTN, "pose_dino"), (ATTN, "pose_dino_attn"),
            (STUDY, "da3_xfer_attn"), (CTX, "ctx_pool"))]
PAIRS += [((CTX, "ctx_pool"), (BASE, "pose")), ((CTX, "ctx_pool"), (BASE, "pose_da3")),
          ((GRID, "ctx_pool_da3"), (CTX, "ctx_pool_da3")), ((GRID, "ctx_attn_da3"), (CTX, "ctx_attn_da3")),
          ((GRID, "ctx_attn_da3"), (CTX, "ctx_pool_da3"))]
METRICS = ("within_context_spearman", "selection_regret_db", "accuracy", "top2_accuracy")


def context_state(samples, indices, gains, rows, grid):
    """The setup of context_first.main()."""
    views = cv_tokens.load_view_contexts(TOKENS, samples, rows, grid=grid)
    context_of = views["context_of"]
    first_rows = torch.full((len(views["views"]),), -1, dtype=torch.long)
    for i in reversed(rows):
        first_rows[context_of[i]] = i
    cf.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.STATE["pose"], context_of=context_of)
    relative, mask, candidate, context_pose = cf.camera_inputs(samples, context_of, first_rows)
    cf.STATE.update(relative=relative, candidate=candidate, context_pose=context_pose, vmax=mask.shape[1])
    training = torch.zeros(len(first_rows), dtype=torch.bool)
    training[context_of[indices["train"]]] = True
    cf.STATE["views"], cf.STATE["view_mask"] = cf.view_inputs(views, training, grid)


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, _ = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples))
    run.STATE["tiers"] = {s: run.tiers(gains, indices["train"], s) for s in run.SCHEMES}
    rows = sorted(i for part in indices.values() for i in part)
    args = Namespace(tokens=TOKENS, lvsm_features=run.DATA / "lvsm-features.pt", synthetic=False)
    run.STATE["blocks"], _, _ = run.feature_blocks(args, samples, rows)

    results, arms = {}, sorted({a for pair in PAIRS for a in pair})
    for source in (BASE, ATTN, STUDY, CTX, GRID):
        if source in (CTX, GRID):
            context_state(samples, indices, gains, rows, source == GRID)
        scorer = {BASE: run, ATTN: run, STUDY: attention_study}.get(source, cf)
        saved = {(r["split"], r.get("arm") or r.get("variant"), r["scheme"]): r
                 for r in csv.DictReader(open(OUT / source / "summary.csv"))}
        for arm in (a for r, a in arms if r == source):
            for s in run.SCHEMES:
                for split in ("validation", "test"):
                    per_seed, hits, rankings = scorer.score(arm, s, split, OUT / source / arm / s)
                    for k in METRICS:
                        replay, stored = np.mean([r[k] for r in per_seed]), float(saved[split, arm, s][k])
                        if abs(replay - stored) > 2e-3:
                            raise ValueError(f"{source}/{arm}/{s}/{split} {k}: replay {replay:.4f}, summary {stored:.4f}")
                    results[source, arm, s, split] = hits, rankings
        print(f"{source}: replays match summary.csv", flush=True)

    deltas = []
    for split in ("validation", "test"):
        scenes = np.array([samples[i].scene_id for i in indices[split]])
        objects = sorted(set(scenes))
        positions = {o: np.flatnonzero(scenes == o) for o in objects}
        counts = np.array([len(positions[o]) for o in objects])
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        for new, ref in PAIRS:
            for s in run.SCHEMES:
                a, b = results[(*new, s, split)], results[(*ref, s, split)]
                for k, metric in enumerate(METRICS):
                    if k < 2:
                        per_object = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in x[1]]) for o in objects}
                                      for x in (b, a)]
                        d, lo, hi = study.bootstrap_delta(objects, *per_object, draws)
                    else:
                        diff = np.array([(a[0][k - 2, positions[o]] - b[0][k - 2, positions[o]]).sum() for o in objects])
                        boot = diff[draws].sum(1) / counts[draws].sum(1)
                        d, (lo, hi) = diff.sum() / counts.sum(), np.quantile(boot, (.025, .975))
                    deltas.append({"split": split, "new": "/".join(new), "reference": "/".join(ref), "scheme": s,
                                   "metric": metric, "delta": float(d), "low": float(lo), "high": float(hi)})
    study.write_csv(OUT / "cross-run-deltas.csv", deltas)
    for r in deltas:
        mark = "*" if r["low"] > 0 or r["high"] < 0 else ""
        print(f"{r['split'][:4]} {r['new'][-32:]:32s} - {r['reference']:36s} {r['scheme']:7s} {r['metric'][:12]:12s} "
              f"{r['delta']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] {mark}")


if __name__ == "__main__":
    main()
