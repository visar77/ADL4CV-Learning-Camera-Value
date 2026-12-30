"""The baselines of fastgs_ijkl_split/baselines.md, ranked by the SSIM gain, against our SSIM-trained models.

The five learned heads are refitted on the SSIM gain (dynamic tiers, their usual recipe plus the default pose jitter).
Rules and FisherRF have no training and are only scored again. VIN-NBV is the saved PSNR-trained run: its refit
needs the cluster. Regret is in SSIM x 1000. Run tiers.py first, it writes our predictions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import train_ssim as ts  # sets the import paths

import numpy as np
import torch

import baselines_table as table
import fisherrf_compare as fc
import run
import view_labels
from da3_geometry import cv_tokens
from experiments.fastgs_extended_data import study

OUT = ts.HERE / "output/baselines"
OURS = {"views_poses": "ours, 14 views", "mean": "ours, average"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    samples, everything, psnr = fc.setup()
    labels = torch.load(ts.ssim_labels.FILE, weights_only=True)
    if labels["identity"] != view_labels.identity(samples):
        raise ValueError("The SSIM labels were made for other actions.")
    gains = labels["gains"].mean(1)
    fisher, _, _, failed = fc.load_scores(run.DATA / "fisherrf-scores.jsonl")
    vin = table.vin_scores(samples, psnr, run.DATA / "vin-scores-200.pt")
    if failed or vin is None:
        raise ValueError("Missing baseline scores")
    run.STATE.update(gains=gains, indices=everything)
    run.STATE["tiers"]["dynamic"] = run.tiers(gains, everything["train"], "dynamic")
    run.jitter_state()
    folder = lambda arm: OUT / "fits" / arm / "dynamic"
    jobs = [(a, "dynamic", s, folder(a)) for a in table.LEARNED for s in run.SEEDS
            if not (folder(a) / f"checkpoints/mlp-32-seed{s}.pt").is_file()]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(run.run_fit, j) for j in jobs]):
            (arm, _, seed, _), row = future.result()
            print(f"{arm} seed {seed}: best epoch {row['best_epoch']}", flush=True)
    torch.set_num_threads(8)
    ours = torch.load(ts.HERE / "output/tiers/predictions.pt", weights_only=True)["predictions"]
    summary, deltas = [], []
    for split in ("validation", "test"):
        rows = everything[split]
        part, y = [samples[i] for i in rows], gains[rows].double().numpy()
        if vin[split][0] != list(rows):
            raise ValueError("VIN-NBV covers other actions.")
        scores = {name: [ours[arm, s, split].mean(1).numpy() for s in run.SEEDS] for arm, name in OURS.items()}
        scores["farthest camera"] = [fc.farthest(part)]
        scores["nearest evaluation camera"] = [table.nearest_test_camera(part)]
        for name in cv_tokens.HEURISTICS:
            scores[name] = [run.STATE["hull"][rows, cv_tokens.HULL_COLUMNS.index(name)].numpy()]
        scores["fisherrf"] = [np.array([fisher[s.scene_id, s.experiment_id][c] for s, c in zip(part, fc.camera_of(part))])]
        scores["vin_nbv (PSNR-trained)"] = list(vin[split][1])
        rankings = {m: [study.per_object_ranking(part, s, y) for s in runs] for m, runs in scores.items()}
        rankings["random"] = [fc.random_choice(part, y)]
        for arm in table.LEARNED:
            rankings[arm] = run.score(arm, "dynamic", split, folder(arm))[2]
        objects = sorted({s.scene_id for s in part})
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        means = {m: [{o: np.nanmean([r[o][k] if o in r else np.nan for r in runs]) for o in objects} for k in range(2)]
                 for m, runs in rankings.items()}
        for m, (rho, regret) in means.items():
            summary.append(dict(split=split, method=m, spearman=float(np.nanmean(list(rho.values()))),
                                regret_x1000=1000 * float(np.nanmean(list(regret.values())))))
            for name in OURS.values():
                if m not in OURS.values():
                    for k, (metric, unit) in enumerate((("spearman", 1), ("regret_x1000", 1000))):
                        d = study.bootstrap_delta(objects, means[m][k], means[name][k], draws)
                        deltas.append(dict(split=split, new=name, reference=m, metric=metric,
                                           **{n: unit * float(v) for n, v in zip(("delta", "low", "high"), d)}))
    study.write_csv(OUT / "summary.csv", summary)
    study.write_csv(OUT / "paired_deltas.csv", deltas)
    for r in sorted(summary, key=lambda r: (r["split"], r["regret_x1000"])):
        print(f"{r['split']:11s}{r['method']:28s}{r['spearman']:.3f} {r['regret_x1000']:.2f}")
    for d in deltas:
        mark = "*" if d["low"] > 0 or d["high"] < 0 else ""
        print(f"{d['split'][:4]} {d['new']:15s} - {d['reference']:28s}{d['metric']:13s}{d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] {mark}")


if __name__ == "__main__":
    main()
