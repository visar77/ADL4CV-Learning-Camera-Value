"""FisherRF against the best predictor of RESULTS.md (hl_reg_wide: HL-Gauss, dropout .4, noise .5, bins to 8.2 dB).

FisherRF (baselines/fisherrf/score.py, run on the cluster) ranks the candidates of a context by the Fisher information they
add to the saved base reconstruction. It needs that fitted base, which the predictor never uses, and it predicts
no gain, so only the ranking metrics compare: within-context Spearman with the true 14-view gains and the regret
of the top-ranked candidate, both averaged per object and then over objects (study.per_object_ranking, as in every
other comparison). Every candidate of a context is ranked, also those without gain (as for hl_reg_wide).

Rows, on validation I/J and test K/L, restricted to the contexts FisherRF scored completely:
  hl_reg_wide   the saved checkpoints of output/hlgauss-combined-20261220, seeds 77-79, ranked by predicted dB
  fisherrf      largest Fisher score first
  farthest      no learning: the candidate farthest (camera centres) from its nearest context camera
  random        expected Spearman 0 and the mean gain of the context as expected pick
Paired object bootstraps (10,000 draws) of hl_reg_wide against each of the others.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
os.environ.setdefault("FASTGS_IJKL_DATA", str(HERE.parents[1] / "data/fastgs-ijkl-full"))

import numpy as np
import torch

import balanced_tiers as bt
import compare_runs
import context_first as cf
import run
from experiments.fastgs_extended_data import study
from src.data.records import context_key

METRICS = ("within_context_spearman", "selection_regret_db")


def setup():
    """The data state of balanced_tiers.py --experiment hlgauss (five tiers, all actions ranked)."""
    bt.SCHEME, bt.ARMS = bt.EXPERIMENTS["hlgauss"]
    samples = run.load_actions(run.DATA / "view14.jsonl")
    everything, _ = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=everything, gains=gains, pose=run.classifier_inputs(samples))
    indices = {k: [i for i in v if gains[i] > 0] for k, v in everything.items()}
    run.STATE["tiers"] = {bt.SCHEME: run.tiers(gains, indices["train"], bt.SCHEME)}
    rows = sorted(i for part in everything.values() for i in part)
    compare_runs.TOKENS = run.DATA / "tokens-v3.pt"
    features = argparse.Namespace(tokens=compare_runs.TOKENS, lvsm_features=run.DATA / "lvsm-features.pt", synthetic=False)
    run.STATE["blocks"], _, _ = run.feature_blocks(features, samples, rows)
    compare_runs.context_state(samples, everything, gains, rows, False)
    extra = cf.extra_features(bt.MODEL)
    cf.extra_features = lambda arm: extra
    cf.STATE.update(indices=indices, ranking_indices=everything)
    return samples, everything, gains


@torch.no_grad()
def predicted_db(checkpoints, rows):
    """[seeds, len(rows)] predicted gain in dB of hl_reg_wide, the score it ranks by."""
    loss = bt.histogram(bt.ARMS["hl_reg_wide"])
    extra = cf.extra_features(bt.MODEL)
    model = cf.build(bt.MODEL, cf.STATE["views"].shape[-1], extra.shape[1], len(loss.centers)).eval()
    out = []
    for path in checkpoints:
        model.load_state_dict(torch.load(path, weights_only=True)["model"])
        out.append(loss.predict_db(cf.logits(model, torch.tensor(rows), extra)).numpy())
    return np.stack(out)


def load_scores(path):
    """{(object, experiment): {camera: score}} from the last successful line per context, and the timings."""
    contexts, seconds, checks, failed = {}, [], [], {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        key = (row["scene"], row["experiment"])
        if "error" in row:
            failed[key] = row["error"]
            continue
        failed.pop(key, None)
        if "scores" in row:
            contexts[key] = {int(c): s for c, s in row["scores"].items()}
            seconds.append(row["seconds"]["total"])
            checks.append(row["base_view_psnr"])
    return contexts, np.array(seconds), np.array(checks), failed


def camera_of(samples):
    import candidate_view
    return [int(k.split("\x1f")[1]) for k in candidate_view.camera_of(samples)]


def farthest(samples):
    """Distance from the candidate camera centre to its nearest context camera centre."""
    out = []
    for s in samples:
        centre = np.array(s.candidate_pose).reshape(4, 4)[:3, 3]
        context = np.array(s.context_poses).reshape(-1, 4, 4)[:, :3, 3]
        out.append(np.linalg.norm(context - centre, axis=1).min())
    return np.array(out)


def random_choice(samples, gains):
    """Per object: expected Spearman 0 and the expected regret of a uniformly random pick."""
    slates = {}
    for i, s in enumerate(samples):
        slates.setdefault(context_key(s), []).append(i)
    rows = {}
    for idx in slates.values():
        if len(idx) >= 2:
            rows.setdefault(samples[idx[0]].scene_id, []).append(float(gains[idx].max() - gains[idx].mean()))
    return {o: (0., float(np.mean(v))) for o, v in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=run.DATA / "fisherrf-scores.jsonl")
    parser.add_argument("--best", type=Path, default=HERE / "output/hlgauss-combined-20261220/hl_reg_wide")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    samples, everything, gains = setup()
    contexts, seconds, checks, failed = load_scores(args.scores)
    gains = gains.numpy()
    summary, deltas, coverage = [], [], {}
    for split in ("validation", "test"):
        ranked = everything[split]
        cameras = camera_of([samples[i] for i in ranked])
        fisher = np.array([contexts.get((samples[i].scene_id, samples[i].experiment_id), {}).get(c, np.nan)
                           for i, c in zip(ranked, cameras)])
        # Keep only contexts in which FisherRF scored every candidate, for all methods alike.
        complete = {}
        for j, i in enumerate(ranked):
            key = context_key(samples[i])
            complete[key] = complete.get(key, True) and bool(np.isfinite(fisher[j]))
        keep = [j for j, i in enumerate(ranked) if complete[context_key(samples[i])]]
        coverage[split] = dict(actions=len(ranked), kept_actions=len(keep), contexts=len(complete),
                               kept_contexts=sum(complete.values()))
        rows = [ranked[j] for j in keep]
        part, y = [samples[i] for i in rows], gains[rows]
        per_object = {
            "hl_reg_wide": [study.per_object_ranking(part, s, y)
                            for s in predicted_db([args.best / f"seed{s}.pt" for s in run.SEEDS], rows)],
            "fisherrf": [study.per_object_ranking(part, fisher[keep], y)],
            "farthest": [study.per_object_ranking(part, farthest(part), y)],
            "random": [random_choice(part, y)],
        }
        objects = sorted({s.scene_id for s in part})
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        means = {m: [{o: np.nanmean([r[o][k] for r in runs if o in r]) for o in objects} for k in range(2)]
                 for m, runs in per_object.items()}
        for method, (rho, regret) in means.items():
            summary.append(dict(split=split, method=method, objects=len(objects),
                                within_context_spearman=float(np.nanmean(list(rho.values()))),
                                selection_regret_db=float(np.nanmean(list(regret.values())))))
        for other in ("fisherrf", "farthest", "random"):
            for k, metric in enumerate(METRICS):
                d, lo, hi = study.bootstrap_delta(objects, means[other][k], means["hl_reg_wide"][k], draws)
                deltas.append(dict(split=split, new="hl_reg_wide", reference=other, metric=metric,
                                   delta=d, low=lo, high=hi))
    protocol = dict(scores=str(args.scores), best=str(args.best), coverage=coverage, failed_contexts=len(failed),
                    failures=[f"{s}/{e}: {m}" for (s, e), m in list(failed.items())[:20]],
                    fisherrf_seconds_per_context=dict(median=float(np.median(seconds)), mean=float(seconds.mean())),
                    base_view_render_psnr=dict(min=float(checks.min()), median=float(np.median(checks))))
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=1) + "\n")
    study.write_csv(args.output / "summary.csv", summary)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    print(json.dumps(protocol, indent=1))
    for r in summary:
        print(f"{r['split']:10s} {r['method']:12s} Spearman {r['within_context_spearman']:.3f}  "
              f"regret {r['selection_regret_db']:.3f} dB  ({r['objects']} objects)")
    for d in deltas:
        mark = "*" if d["low"] > 0 or d["high"] < 0 else ""
        print(f"{d['split'][:4]} hl_reg_wide - {d['reference']:9s} {d['metric']:24s} {d['delta']:+.4f} "
              f"[{d['low']:+.4f}, {d['high']:+.4f}] {mark}")


if __name__ == "__main__":
    main()
