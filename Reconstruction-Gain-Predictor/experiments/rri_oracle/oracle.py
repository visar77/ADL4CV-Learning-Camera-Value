"""How well does the true RRI pick views for rendering, and how well do the PSNR-trained models rank by RRI?

Each method is ranked on both targets over the same K/L actions: within-context Spearman and the regret of its first
choice, in dB for the PSNR gain and in RRI points for the RRI. Nothing is trained. oracle_rri uses the true RRI,
oracle_rri_sampled its plain point-to-point version (labels.py).
Objects whose computed outline does not match their images (IoU below labels.MINIMUM_IOU) are left out for all methods.
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fastgs_ijkl_split"), str(HERE)]

import fisherrf_compare as fc  # sets the import paths and the complete-data folder

import numpy as np
import torch

import baselines_table as table
import run
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study
from labels import FORMAT, MINIMUM_IOU

TARGETS = ("psnr", "rri", "rri_sampled")  # RRI with seen surface at zero, and from plain point-to-point distances


def true_rri(path, samples, gains, rows):
    """RRI per action and the rows of the test split that have one."""
    data = torch.load(path, weights_only=True)
    identity = torch.load(run.DATA / "vin-inputs.pt", weights_only=True)
    if data["format"] != FORMAT or data["identity"] != identity["identity"] or identity["gains"].tolist() != gains.tolist():
        raise ValueError(f"{path} was made for other actions or labels.")
    # A base that already sees everything (CD = 0) cannot be improved.
    rri, sampled = (((c[:, 0] - c[:, 1]) / c[:, 0].clamp_min(1e-12)).numpy() for c in (data["chamfer"], data["chamfer_sampled"]))
    tested = {samples[i].scene_id for i in rows}
    bad = {o for o, v in data["iou"].items() if o in tested and min(v) < MINIMUM_IOU}
    kept = [i for i in rows if np.isfinite(rri[i]) and samples[i].scene_id not in bad]
    return rri, sampled, kept, sorted(bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=run.DATA / "rri-labels.pt")
    parser.add_argument("--vin-scores", type=Path, default=run.DATA / "vin-scores.pt")
    parser.add_argument("--vin-rri-scores", type=Path, default=run.DATA / "vin-scores-rri.pt")
    parser.add_argument("--our-rri-scores", type=Path, default=HERE / "output/ours-rri/scores.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    samples, everything, gains = fc.setup()
    test = list(everything["test"])
    rri, sampled, rows, bad = true_rri(args.labels, samples, gains, test)
    print(f"{len(rows)} of {len(test)} test actions; left out for their outline: {bad or 'none'}")
    part = [samples[i] for i in rows]
    truth = dict(psnr=gains[rows].numpy(), rri=rri[rows], rri_sampled=sampled[rows])
    column = lambda name: [run.STATE["hull"][rows, cv_tokens.HULL_COLUMNS.index(name)].numpy()]
    scores = {"oracle_psnr": [truth["psnr"]], "oracle_rri": [truth["rri"]], "oracle_rri_sampled": [sampled[rows]],
              "hl_reg_wide": list(fc.predicted_db([table.OUT / f"hlgauss-combined-20261220/hl_reg_wide/seed{s}.pt"
                                                   for s in run.SEEDS], rows)),
              "unseen_surface": column("novel_surface_fraction"), "farthest": [fc.farthest(part)]}
    for name, path in (("vin_nbv", args.vin_scores), ("vin_nbv_rri", args.vin_rri_scores), ("ours_rri", args.our_rri_scores)):
        saved = table.vin_scores(samples, gains, path)  # the same format for all three
        if saved:
            place = {i: j for j, i in enumerate(saved["test"][0])}
            scores[name] = list(saved["test"][1][:, [place[i] for i in rows]])
    objects = sorted({s.scene_id for s in part})
    draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
    views = np.array([len(s.context_poses) for s in part])
    summary, deltas = [], []
    for target in TARGETS:
        y, means = truth[target], {}
        for method, runs in [*scores.items(), ("random", None)]:
            ranked = [fc.random_choice(part, y)] if runs is None else [study.per_object_ranking(part, s, y) for s in runs]
            means[method] = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in ranked]) for o in objects} for k in range(2)]
            row = dict(target=target, method=method, objects=len(objects), actions=len(rows),
                       spearman=np.nanmean(list(means[method][0].values())), regret=np.nanmean(list(means[method][1].values())))
            for name, (low, high) in table.SIZES.items():
                keep = np.flatnonzero((views >= low) & (views <= high))
                if runs is not None and len(keep):
                    parts = [study.per_object_ranking([part[j] for j in keep], np.asarray(s)[keep], y[keep]) for s in runs]
                    row |= {f"spearman_{name}": np.mean([np.nanmean([v[0] for v in p.values()]) for p in parts]),
                            f"regret_{name}": np.mean([np.mean([v[1] for v in p.values()]) for p in parts])}
                else:
                    row |= {f"spearman_{name}": "", f"regret_{name}": ""}
            summary.append(row)
        for new, old in (("hl_reg_wide", "oracle_rri"), ("oracle_rri", "vin_nbv"), ("hl_reg_wide", "vin_nbv"),
                         ("oracle_rri", "random"), ("hl_reg_wide", "vin_nbv_rri"), ("vin_nbv", "vin_nbv_rri"),
                         ("ours_rri", "vin_nbv_rri"), ("hl_reg_wide", "ours_rri")):
            for k, metric in enumerate(("spearman", "regret")):
                if new in means and old in means and f"oracle_{target}" not in (new, old):
                    d, low, high = study.bootstrap_delta(objects, means[old][k], means[new][k], draws)
                    deltas.append(dict(target=target, new=new, reference=old, metric=metric, delta=d, low=low, high=high))
    study.write_csv(args.output / "summary.csv", summary)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    for r in summary:
        print(f"{r['target']:5s} {r['method']:15s} Spearman {r['spearman']:.3f}  regret {r['regret']:.4f}  " +
              "  ".join(f"{n}: {r[f'spearman_{n}']:.3f}/{r[f'regret_{n}']:.4f}" for n in table.SIZES if r[f"spearman_{n}"] != ""))
    for d in deltas:
        print(f"{d['target']:5s} {d['new']} - {d['reference']} {d['metric']} {d['delta']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]")


if __name__ == "__main__":
    main()
