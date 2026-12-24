"""The comparison table of baselines.md: hl_reg_wide against every baseline measured on the complete data.

All methods rank the same candidates (every action of validation I/J and test K/L, also those without gain).
Spearman and regret are averaged per object, then over objects and seeds; differences are paired object
bootstraps (10,000 draws). Nothing is trained: learned baselines are replayed from output/run-full (dynamic
tiers) and checked against its summary.csv, FisherRF and the references against output/fisherrf-compare. VIN-NBV
(experiments/vin_nbv) is added once its cluster scores are in the data folder as vin-scores.pt.

Run:  python experiments/fastgs_ijkl_split/baselines_table.py --output experiments/fastgs_ijkl_split/output/baselines
"""
import argparse
import csv
from pathlib import Path

import fisherrf_compare as fc  # sets the import paths and the complete-data folder

import numpy as np
import torch

import run
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study
from src.data.records import digest, sample_key

OUT = Path(__file__).resolve().parent / "output"
LEARNED = ("pose", "pose_texture", "pose_hull", "lvsm", "pose_lvsm")
SIZES = {"2-3": (2, 3), "4-6": (4, 6), "8-15": (8, 15)}
# The 14 held-out views of the label: 8 cube corners and 6 cube faces.
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / np.sqrt(3)
TEST_DIRECTIONS = np.concatenate((CORNERS, np.eye(3), -np.eye(3)))


def nearest_test_camera(samples):
    """Minus the angle between the candidate and its nearest evaluation camera."""
    centres = np.array([np.array(s.candidate_pose).reshape(4, 4)[:3, 3] for s in samples])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    return -np.degrees(np.arccos(np.clip(centres @ TEST_DIRECTIONS.T, -1, 1))).min(1)


def vin_scores(samples, gains, path):
    """{split: (rows, [seeds, rows] expected class)} of VIN-NBV, or None without its scores."""
    if not path.is_file():
        print(f"No {path}: VIN-NBV is left out.")
        return None
    data = torch.load(path, weights_only=True)
    keys = torch.load(run.DATA / "patch-inputs.pt", weights_only=True)["keys"]
    if data["identity"] != digest([[sample_key(s) for s in samples], keys, gains.tolist()]):
        raise ValueError(f"{path} was made for other actions or labels.")
    return {k: (data["indices"][k].tolist(), data["scores"][k].numpy()) for k in data["scores"]}


def stored(path, key):
    return {(r["split"], key(r)): (float(r["within_context_spearman"]), float(r["selection_regret_db"]))
            for r in csv.DictReader(open(path))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vin-scores", type=Path, default=run.DATA / "vin-scores.pt")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    samples, everything, gains = fc.setup()
    run.STATE["tiers"]["dynamic"] = run.tiers(gains, everything["train"], "dynamic")
    fisher, _, _, failed = fc.load_scores(run.DATA / "fisherrf-scores.jsonl")
    if failed:
        raise ValueError(f"FisherRF failed on {len(failed)} contexts")
    vin = vin_scores(samples, gains, args.vin_scores)
    reference = stored(OUT / "run-full/summary.csv",
                       lambda r: r["arm"] if r["scheme"] in ("dynamic", "-") else r["arm"] + "/fixed")
    reference.update(stored(OUT / "fisherrf-compare/summary.csv", lambda r: r["method"]))

    summary, deltas, sizes = [], [], []
    for split in ("validation", "test"):
        rows = everything[split]
        part, y = [samples[i] for i in rows], gains[rows].numpy()
        scores = {"hl_reg_wide": list(fc.predicted_db(
            [OUT / f"hlgauss-combined-20261220/hl_reg_wide/seed{s}.pt" for s in run.SEEDS], rows))}
        scores["farthest"] = [fc.farthest(part)]
        scores["nearest_test_camera"] = [nearest_test_camera(part)]
        for name in cv_tokens.HEURISTICS:
            scores[f"heuristic:{name}"] = [run.STATE["hull"][rows, cv_tokens.HULL_COLUMNS.index(name)].numpy()]
        scores["fisherrf"] = [np.array([fisher[s.scene_id, s.experiment_id][c]
                                        for s, c in zip(part, fc.camera_of(part))])]
        if vin:
            if vin[split][0] != list(rows):
                raise ValueError(f"The VIN-NBV scores cover other {split} actions.")
            scores["vin_nbv"] = list(vin[split][1])
        rankings = {m: [study.per_object_ranking(part, s, y) for s in runs] for m, runs in scores.items()}
        rankings["random"] = [fc.random_choice(part, y)]
        for arm in LEARNED:
            rankings[arm] = run.score(arm, "dynamic", split, OUT / "run-full" / arm / "dynamic")[2]

        objects = sorted({s.scene_id for s in part})
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        means = {m: [{o: np.nanmean([r[o][k] if o in r else np.nan for r in runs]) for o in objects} for k in range(2)]
                 for m, runs in rankings.items()}
        for m, per_object in means.items():
            values = [float(np.nanmean(list(v.values()))) for v in per_object]
            if (split, m) in reference and not np.allclose(values, reference[split, m], atol=2e-3):
                raise ValueError(f"{split}/{m}: replay {values}, stored {reference[split, m]}")
            summary.append(dict(split=split, method=m, objects=len(objects), actions=len(rows),
                                checked=(split, m) in reference,
                                within_context_spearman=values[0], selection_regret_db=values[1]))
            if m != "hl_reg_wide":
                for k, metric in enumerate(fc.METRICS):
                    d, lo, hi = study.bootstrap_delta(objects, per_object[k], means["hl_reg_wide"][k], draws)
                    deltas.append(dict(split=split, new="hl_reg_wide", reference=m, metric=metric, delta=d, low=lo, high=hi))
        count = np.array([len(np.array(s.context_poses).reshape(-1, 16)) for s in part])
        for label, (low, high) in SIZES.items():
            keep = np.flatnonzero((count >= low) & (count <= high))
            sub, ys = [part[j] for j in keep], y[keep]
            for m, runs in scores.items():
                r = [study.per_object_ranking(sub, np.asarray(s)[keep], ys) for s in runs]
                sizes.append(dict(split=split, views=label, actions=len(keep), method=m,
                                  within_context_spearman=float(np.mean([np.nanmean([v[0] for v in x.values()]) for x in r])),
                                  selection_regret_db=float(np.mean([np.mean([v[1] for v in x.values()]) for x in r]))))
    for name, table in (("summary", summary), ("paired_deltas", deltas), ("by_context_size", sizes)):
        study.write_csv(args.output / f"{name}.csv", table)
    for r in summary:
        print(f"{r['split']:10s} {r['method']:34s} {r['within_context_spearman']:.3f} {r['selection_regret_db']:.3f} "
              f"n={r['objects']}/{r['actions']} checked={r['checked']}")
    for d in deltas:
        mark = "*" if d["low"] > 0 or d["high"] < 0 else ""
        print(f"{d['split'][:4]} ours - {d['reference']:34s} {d['metric'][:12]} {d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] {mark}")
    for r in sizes:
        if r["split"] == "test":
            print(f"test {r['views']:5s} {r['method']:34s} {r['within_context_spearman']:.3f} {r['selection_regret_db']:.3f}")


if __name__ == "__main__":
    main()
