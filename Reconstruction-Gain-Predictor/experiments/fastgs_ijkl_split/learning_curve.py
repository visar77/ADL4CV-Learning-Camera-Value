"""Learning curve of one context_first.py arm over the number of training objects.

Each seed draws its own nested object subsets, balanced over the training sweeps, so the spread over
seeds contains the subset choice. PCA, standardization, class prior and tier representatives are
refitted on the subset. The class boundaries stay those of all training objects, so every fraction
solves the same task. The subset is repeated 1/fraction times per epoch: all fits get the same number
of optimizer steps and validation checks. Validation and test sets never change. 100% is not refitted
but taken from --context-run, and rescoring it must reproduce that run's by_seed.csv.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import context_first as cf
import run
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study
from src.models.classifier import GainTiers

FRACTIONS = (.125, .25, .5, 1.)
METRICS = ("within_context_spearman", "selection_regret_db", "accuracy", "top2_accuracy")
SETUPS = {}


def object_order(samples, training, sweeps, seed):
    """Training objects in a seeded order whose every prefix is balanced over the sweeps."""
    groups = defaultdict(set)
    for i in training:
        groups[sweeps[samples[i].scene_id]].add(samples[i].scene_id)
    rng = np.random.default_rng(seed)
    ranked = [(rank, rng.random(), name) for sweep in sorted(groups)
              for rank, name in enumerate(rng.permutation(sorted(groups[sweep])))]
    return [name for _, _, name in sorted(ranked)]


def subset_tiers(full, gains, training):
    cutoffs, levels = full[0].cutoffs, full[1]
    train_levels = levels[training]
    counts = torch.bincount(train_levels, minlength=len(cutoffs) + 1)
    representatives = torch.stack([gains[training][train_levels == k].mean() for k in range(len(counts))])
    prior = counts.float() + .5
    return GainTiers(cutoffs, representatives), levels, (prior / prior.sum()).log(), counts.tolist()


def activate(key):
    base, blocks, tiers = SETUPS[key]
    cf.STATE.update(base)
    run.STATE.update(blocks={"pose_da3": blocks}, tiers=tiers)


def run_fit(job):
    arm, fraction, scheme, seed, output = job
    activate((fraction, seed))
    return (fraction, scheme, seed), cf.fit((arm, scheme, seed, output))[1]


def folder(args, fraction, scheme):
    return (args.context_run / args.arm if fraction == 1 else args.output / f"train-{fraction}") / scheme


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-run", type=Path, required=True, help="context_first.py output on the same data")
    parser.add_argument("--tokens", type=Path, default=run.DATA / "tokens-v3.pt")
    parser.add_argument("--arm", default="ctx_attn_da3")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--check-only", action="store_true", help="Stop after reproducing the 100%% run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # All fractions use the pose jitter of the 100% run (none before 2026-12-20).
    protocol = json.loads((args.context_run / "protocol.json").read_text())
    cf.RECIPE["pose_jitter"] = protocol.get("pose_jitter", 0.)
    print(f"pose jitter {cf.RECIPE['pose_jitter']:g} lattice radii, as in {args.context_run.name}", flush=True)
    torch.set_num_threads(4)
    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, split = run.split_indices(samples)
    gains, pose = run.signed_gains(samples), run.classifier_inputs(samples)
    rows = sorted(i for part in indices.values() for i in part)
    full_tiers = {s: run.tiers(gains, indices["train"], s) for s in run.SCHEMES}
    d, _ = cv_tokens.load_da3(args.tokens, samples, rows, False, ())
    geometry, blocks = torch.cat((d["hull"], d["geometry"]), 1), cv_tokens.token_blocks(d, "da3")
    contexts = cv_tokens.load_view_contexts(args.tokens, samples, rows, grid=False)
    context_of = contexts["context_of"]
    first_rows = torch.full((len(contexts["views"]),), -1, dtype=torch.long)
    for i in reversed(rows):
        first_rows[context_of[i]] = i
    run.STATE.update(samples=samples, gains=gains, pose=pose, indices=indices)
    cf.STATE.update(samples=samples, gains=gains, pose=pose, context_of=context_of)
    relative, mask, candidate, context_pose = cf.camera_inputs(samples, context_of, first_rows)
    cf.STATE.update(relative=relative, candidate=candidate, context_pose=context_pose, vmax=mask.shape[1])

    record = {}
    full_setup = None
    for seed in run.SEEDS:
        order = object_order(samples, indices["train"], split["sweep_by_object"], seed)
        for fraction in FRACTIONS:
            if fraction == 1 and full_setup is not None:
                SETUPS[fraction, seed] = full_setup
                continue
            chosen = set(order[:round(fraction * len(order))])
            subset = [i for i in indices["train"] if samples[i].scene_id in chosen]
            in_training = torch.zeros(len(first_rows), dtype=torch.bool)
            in_training[context_of[subset]] = True
            views, view_mask = cf.view_inputs(contexts, in_training, False)
            base = dict(indices={**indices, "train": subset * round(1 / fraction)}, views=views, view_mask=view_mask)
            setup = (base, torch.cat((geometry, cv_tokens.pca(blocks, subset)), 1),
                     {s: subset_tiers(full_tiers[s], gains, subset) for s in run.SCHEMES})
            SETUPS[fraction, seed] = setup
            if fraction == 1:
                full_setup = setup
            else:
                record[f"{fraction}/{seed}"] = sorted(chosen)
            print(f"{fraction:.1%} seed={seed}: {len(chosen)} objects, {len(subset)} actions, "
                  f"dynamic classes {setup[2]['dynamic'][3]}", flush=True)
    del contexts, blocks, d
    (args.output / "subsets.json").write_text(json.dumps(record, indent=1) + "\n")

    with (args.context_run / "by_seed.csv").open() as f:
        stored = {(r["scheme"], r["split"], int(r["seed"])): r for r in csv.DictReader(f) if r["arm"] == args.arm}

    def evaluate(fraction, scheme, part):
        seeds, hits, rankings = [], [], []
        for seed in all_seeds:
            activate((fraction, seed))
            run.SEEDS = (seed,)
            one, hit, ranking = cf.score(args.arm, scheme, part, folder(args, fraction, scheme))
            seeds += one
            hits.append(hit)
            rankings += ranking
        run.SEEDS = all_seeds
        return seeds, np.mean(hits, axis=0), rankings

    all_seeds = run.SEEDS
    worst = 0.
    for scheme in run.SCHEMES:
        for part in ("validation", "test"):
            for row in evaluate(1., scheme, part)[0]:
                worst = max(worst, *(abs(row[k] - float(stored[scheme, part, row["seed"]][k])) for k in cf.KEYS))
    print(f"100% rescored: largest metric difference to {args.context_run.name} {worst:.1e}", flush=True)
    if worst > 2e-3:
        raise ValueError("The 100% setup does not reproduce the stored run.")
    if args.check_only:
        return

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs = [(args.arm, f, s, seed, folder(args, f, s)) for f in FRACTIONS if f < 1 for s in run.SCHEMES for seed in all_seeds]
    jobs = [j for j in jobs if not (j[4] / "checkpoints" / f"seed{j[3]}.pt").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(run_fit, j) for j in jobs]):
            (f, s, seed), row = future.result()
            print(f"{f:.1%}/{s} seed={seed} best_epoch={row['best_epoch']} val_rps={row['val_rps']:.5f} "
                  f"({row['seconds']:.0f}s)", flush=True)

    per_seed, summary, deltas = [], [], []
    for part in ("validation", "test"):
        scenes = np.array([samples[i].scene_id for i in indices[part]])
        objects = sorted(set(scenes))
        positions = {o: np.flatnonzero(scenes == o) for o in objects}
        counts = np.array([len(positions[o]) for o in objects])
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        for scheme in run.SCHEMES:
            results = {}
            for f in FRACTIONS:
                seeds, hits, rankings = evaluate(f, scheme, part)
                results[f] = hits, rankings
                per_seed += [{"fraction": f, **r} for r in seeds]
                summary.append({"split": part, "scheme": scheme, "fraction": f,
                                **{k: float(np.mean([r[k] for r in seeds])) for k in (*cf.KEYS, "best_epoch")},
                                **{f"{k}_sd": float(np.std([r[k] for r in seeds], ddof=1)) for k in cf.KEYS}})
            for ref, new in [*zip(FRACTIONS, FRACTIONS[1:]), (.25, 1.)]:
                for k, metric in enumerate(METRICS):
                    if k < 2:
                        values = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in results[f][1]]) for o in objects}
                                  for f in (ref, new)]
                        delta, low, high = study.bootstrap_delta(objects, *values, draws)
                    else:
                        diff = np.array([(results[new][0][k - 2, positions[o]] - results[ref][0][k - 2, positions[o]]).sum()
                                         for o in objects])
                        delta = diff.sum() / counts.sum()
                        low, high = np.quantile(diff[draws].sum(1) / counts[draws].sum(1), (.025, .975))
                    deltas.append({"split": part, "scheme": scheme, "comparison": f"{new:.1%} - {ref:.1%}", "metric": metric,
                                   "delta": float(delta), "low": float(low), "high": float(high)})
    for name, table in (("by_seed", per_seed), ("summary", summary), ("paired_deltas", deltas)):
        study.write_csv(args.output / f"{name}.csv", table)
    for row in summary:
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    for r in deltas:
        mark = "*" if r["low"] > 0 or r["high"] < 0 else ""
        print(f"{r['split'][:4]} {r['scheme']:7s} {r['comparison']:15s} {r['metric'][:12]:12s} "
              f"{r['delta']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] {mark}", flush=True)


if __name__ == "__main__":
    main()
