"""Workstation step: our best model (hl_reg_wide) trained with the redundant views and the class <= 0 dB.

Head, inputs, regularization, seeds and epochs are those of balanced_tiers.py --experiment hlgauss. New: all actions
train, validate and are tested in six classes: <= 0, > 0-.25, > .25-.5, > .5-1, > 1-1.5 and > 1.5 dB. The class <= 0
holds every redundant view (0 dB by definition, two per context) and the few retrained candidates that did not help.

  zero_split   the HL-Gauss target stays on its side of 0 dB (zero_split.py), so that <= 0 can be predicted at all
References, from their saved checkpoints: hl_reg_wide (no gains <= 0 in training) and hl_reg_wide_all (with the
retrained gains <= 0, without redundant views). Every model has the same bins, so all are scored in the same classes.

Three evaluations:
  all12    six classes and rankings on every action, redundant views included. A redundant view has the pose of
           a context view, so it is easy to spot: these numbers are not comparable with earlier tables
  real     six classes and rankings on the retrained candidates only
  real5    the earlier evaluation: classes from the positive gains, rankings on the retrained candidates
PCA and standardization are fitted on the retrained training actions, as before.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fastgs_ijkl_split"), str(HERE)]

import fisherrf_compare as fc  # sets the import paths and the complete-data folder

import numpy as np
import torch

import balanced_tiers as bt
import compare_runs
import context_first as cf
import run
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study
from lvsm_features import feature_identity
from src.data.records import deduplicate_samples
from src.utils.file_io import image_hashes
from src.utils.manifest import load_manifest
from zero_split import ZeroSplitHLGaussLoss

BEST = bt.EXPERIMENTS["hlgauss"][1]["hl_reg_wide"]


class SplitArm(bt.Arm):
    """An arm with ZeroSplitHLGaussLoss."""


ARMS = {"zero_split": SplitArm(*BEST)}
REFERENCES = ("hl_reg_wide", "hl_reg_wide_all")
PAIRS = [(a, r) for a in ARMS for r in REFERENCES]
METRICS = ("within_context_spearman", "selection_regret_db", "accuracy")
original_histogram = bt.histogram


def histogram(arm):
    loss = original_histogram(arm)
    return ZeroSplitHLGaussLoss(len(loss.centers), -.2, arm.max_db) if isinstance(arm, SplitArm) else loss


def redundant_blocks(path, samples, real, d):
    """Fill the DA3 blocks of the redundant rows, after comparing the retrained check rows with tokens-v3.pt."""
    cache = torch.load(path, map_location="cpu", weights_only=True)
    spec = torch.load(compare_runs.TOKENS, map_location="cpu", weights_only=True, mmap=True)["spec"]
    if any(cache["spec"][k] != spec[k] for k in cache["spec"]):
        raise ValueError(f"{path} was not extracted like tokens-v3.pt: {cache['spec']}")
    index = {k: j for j, k in enumerate(cache["keys"])}
    hashes = image_hashes(samples)
    where = [index.get(feature_identity(s, hashes), -1) for s in samples]
    missing = [i for i in range(real, len(samples)) if where[i] < 0]
    if missing:
        raise ValueError(f"{path} misses {len(missing)} redundant views")
    checked = [i for i in range(real) if where[i] >= 0]
    j = torch.tensor([where[i] for i in checked])
    cosine = torch.nn.functional.cosine_similarity(cache["visible"][j].float(), d["visible"][checked], dim=-1)
    seen = d["visible"][checked].norm(dim=-1) > 0
    off = {f: float((cache[f][j] - d[f][checked]).abs().mean()) for f in ("geometry", "hull")}
    report = dict(check_rows=len(checked), min_cosine=float(cosine[seen].min()), mean_abs_difference=off)
    print("extraction check", json.dumps(report), flush=True)
    if not checked or cosine[seen].quantile(.01) < .99 or max(off.values()) > .01:
        raise ValueError("The new extraction does not reproduce tokens-v3.pt.")
    new = torch.arange(real, len(samples))
    j = torch.tensor(where[real:])
    for f in ("visible", "geometry", "hull"):
        d[f][new] = cache[f][j].float()
    return report


def borrowed_blocks(samples, real, d):
    """Pipeline check without the cluster file: each redundant view gets the features of a random action."""
    donor = torch.randint(real, (len(samples) - real,), generator=torch.Generator().manual_seed(0))
    for f in ("visible", "geometry", "hull"):
        d[f][real:] = d[f][donor]
    return dict(borrowed=True)


def setup(tokens):
    manifest = run.DATA / "view14.jsonl"
    samples = run.load_actions(manifest)
    real = len(samples)
    samples += deduplicate_samples([s for s in load_manifest(manifest) if s.label_kind == "redundancy_control"],
                                   average_base=True)
    everything, _ = run.split_indices(samples)
    retrained = {k: [i for i in v if i < real] for k, v in everything.items()}
    gains = run.signed_gains(samples)
    assert (gains[real:] == 0).all()
    run.STATE.update(samples=samples, indices=retrained, gains=gains, pose=run.classifier_inputs(samples))
    run.STATE["tiers"] = {s: run.tiers(gains, [i for i in everything["train"] if s == "quarter" or gains[i] > 0], s)
                          for s in ("quarter", "quarter5")}
    levels = run.STATE["tiers"]["quarter"][1]
    if (levels[real:] != 0).any() or not torch.equal(levels == 0, gains <= 0):
        raise ValueError("The lowest class must hold exactly the gains <= 0, with every redundant view.")
    rows = sorted(i for part in everything.values() for i in part)
    compare_runs.TOKENS = run.DATA / "tokens-v3.pt"
    d, _ = cv_tokens.load_da3(compare_runs.TOKENS, samples, [i for i in rows if i < real], False)
    report = redundant_blocks(tokens, samples, real, d) if tokens else borrowed_blocks(samples, real, d)
    compare_runs.context_state(samples, retrained, gains, rows, False)
    # The context token is a property of the context, so redundant views take it from a retrained action.
    context_of = cf.STATE["context_of"]
    owner = torch.full((int(context_of.max()) + 1,), -1)
    owner[context_of[:real]] = torch.arange(real)
    if (owner[context_of[real:]] < 0).any():
        raise ValueError("A redundant view belongs to a context without retrained candidates.")
    d["context"][real:] = d["context"][owner[context_of[real:]]]
    geometry = torch.cat((d["hull"], d["geometry"]), 1)
    pca = cv_tokens.pca(cv_tokens.token_blocks(d, "da3"), retrained["train"])
    run.STATE["blocks"] = {"pose_da3": torch.cat((geometry, pca), 1)}
    features = cf.extra_features(bt.MODEL)
    cf.extra_features = lambda arm: features
    if not all(torch.isfinite(x).all() for x in (features, cf.STATE["relative"], cf.STATE["candidate"])):
        raise ValueError("Non-finite inputs")
    run.jitter_state()  # before the workers fork
    return samples, everything, retrained, gains, report


def evaluate(paths, sets, samples, output):
    by_seed, summary, deltas = [], [], []
    for name, (scheme, scored, ranked) in sets.items():
        cf.STATE.update(indices=scored, ranking_indices=ranked)
        for split in ("validation", "test"):
            scenes = np.array([samples[i].scene_id for i in scored[split]])
            objects = sorted({samples[i].scene_id for i in ranked[split]})
            owner = np.searchsorted(objects, scenes)
            draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
            sizes = np.bincount(owner, minlength=len(objects))
            results = {}
            for arm, files in paths.items():
                setup = ARMS.get(arm) or bt.EXPERIMENTS["hlgauss"][1][arm]
                rows, results[arm], confusion = bt.score(arm, split, files, scheme, hlgauss=histogram(setup))
                by_seed += [{"evaluation": name, **r} for r in rows]
                keys = [k for k in rows[0] if k not in ("split", "arm", "scheme", "seed")]
                summary.append({"evaluation": name, "split": split, "arm": arm,
                                **{k: float(np.mean([r[k] for r in rows])) for k in keys}})
                np.savetxt(output / f"confusion-{name}-{arm}-{split}.csv", confusion.numpy(), fmt="%.1f", delimiter=",")
            for new, ref in PAIRS:
                for k, metric in enumerate(METRICS):
                    if k < 2:
                        per_object = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in results[x][1]])
                                       for o in objects} for x in (ref, new)]
                        values = study.bootstrap_delta(objects, *per_object, draws)
                    else:
                        hits = np.bincount(owner, results[new][0] - results[ref][0], minlength=len(objects))
                        boot = hits[draws].sum(1) / sizes[draws].sum(1)
                        values = hits.sum() / sizes.sum(), *np.quantile(boot, (.025, .975))
                    deltas.append(dict(evaluation=name, split=split, new=new, reference=ref, metric=metric,
                                       **dict(zip(("delta", "low", "high"), map(float, values)))))
    study.write_csv(output / "by_seed.csv", by_seed)
    for name in sets:  # the evaluations have different class columns
        study.write_csv(output / f"summary-{name}.csv", [r for r in summary if r["evaluation"] == name])
    study.write_csv(output / "paired_deltas.csv", deltas)
    for r in summary:
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))
    for d in deltas:
        mark = "*" if d["low"] > 0 or d["high"] < 0 else ""
        print(f"{d['evaluation']:6s}{d['split'][:4]} {d['new']:10s} - {d['reference']:15s} {d['metric']:24s} "
              f"{d['delta']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] {mark}")
    return summary


def check_replay(summary, stored):
    """The references must reproduce their published numbers in the earlier evaluation."""
    import csv
    saved = {(r["split"], r["arm"]): r for r in csv.DictReader(open(stored))}
    for r in summary:
        if r["evaluation"] == "real5" and r["arm"] in REFERENCES:
            for k in METRICS:
                if abs(r[k] - float(saved[r["split"], r["arm"]][k])) > 2e-3:
                    raise ValueError(f"{r['arm']} {r['split']} {k}: replay {r[k]:.4f}, stored {saved[r['split'], r['arm']][k]}")
    print("References reproduce their stored results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=Path, default=run.DATA / "redundant-tokens.pt", help="extract.py output")
    parser.add_argument("--borrowed-features", action="store_true", help="check the pipeline without --tokens")
    parser.add_argument("--combined", type=Path, default=HERE.parent / "fastgs_ijkl_split/output/hlgauss-combined-20261220")
    parser.add_argument("--output", type=Path, default=HERE / "output/run")
    parser.add_argument("--epochs", type=int, default=100, help="100 as in the hl_reg_wide run")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    samples, everything, retrained, gains, report = setup(None if args.borrowed_features else args.tokens)
    bt.SCHEME, bt.ARMS, bt.histogram = "quarter", ARMS, histogram
    cf.RECIPE["epochs"] = args.epochs
    cf.STATE.update(indices=everything, ranking_indices=everything)
    levels = run.STATE["tiers"]["quarter"][1]
    counts = {k: torch.bincount(levels[v], minlength=6).tolist() for k, v in everything.items()}
    redundant = {k: len(everything[k]) - len(retrained[k]) for k in everything}
    protocol = dict(class_counts=counts, redundant=redundant, recipe=cf.RECIPE, seeds=run.SEEDS, extraction=report,
                    cutoffs=run.PRESET_CUTOFFS["quarter"], arms={a: p._asdict() for a, p in ARMS.items()},
                    checkpoint_metric="validation RPS, six classes, redundant views included")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=1) + "\n")
    print("class counts", counts, "of which redundant", redundant, flush=True)
    torch.set_num_threads(1)
    jobs = [(a, s, args.output) for a in ARMS for s in run.SEEDS if not (args.output / a / f"seed{s}.pt").is_file()]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(bt.fit, j) for j in jobs]):
            print("{}/seed{} best_epoch={} val_rps={:.5f} ({:.0f}s)".format(*future.result()), flush=True)
    torch.set_num_threads(4)
    folders = {**{a: args.output / a for a in ARMS}, **{r: args.combined / r for r in REFERENCES}}
    paths = {a: [f / f"seed{s}.pt" for s in run.SEEDS] for a, f in folders.items()}
    positive = {k: [i for i in v if gains[i] > 0] for k, v in retrained.items()}
    sets = {"all12": ("quarter", everything, everything), "real": ("quarter", retrained, retrained),
            "real5": ("quarter5", positive, retrained)}
    check_replay(evaluate(paths, sets, samples, args.output), args.combined / "summary.csv")


if __name__ == "__main__":
    main()
