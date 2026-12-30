"""Does views_poses predict the gain on test cameras it never trained on?

The network, recipe, jitter and seeds are those of views_poses (train_views.py). Each fold trains on some of the 14 test views and
is scored on the others. Together the two folds of a design hold out every view once:

  type   corners -> faces and faces -> corners: the held-out cameras are of another type
  half   two mirrored halves, each with 4 corners and 3 faces: held-out cameras of the same types at new places

The held-out views are not used in training: the choice of training actions (mean gain above 0 dB), the learning rate and
the checkpoint (error of the mean gain on I/J) all use the fold's training views only. Scored on I/J and K/L against
  all views      views_poses, trained on all 14 views (what holding out costs)
  nearest view   the fold model's prediction for its nearest training view, averaged over ties (is it more than copying?)
  closest candidate, mean, true mean gain   as in train_views.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import warnings

import train_views as tv  # sets the import paths

import numpy as np
import torch

import run
from experiments.fastgs_extended_data import study
from src.utils.file_io import atomic_save

ARM, ALL = "views_poses", list(range(tv.VIEWS))
CORNERS, FACES = ALL[:8], ALL[8:]
METRICS = ("spearman", "regret_db", "mae_db")


def folds():
    """{fold: training views}. half_a: corners with an even number of negative coordinates, and +x, +y, +z."""
    axes = tv.D["cameras"][:, :3, 3]
    even = [k for k in CORNERS if axes[k].prod() > 0] + [k for k in FACES if axes[k].sum() > 0]
    return {"corners": CORNERS, "faces": FACES, "half_a": even, "half_b": [k for k in ALL if k not in even]}


DESIGNS = {"type": ("corners", "faces"), "half": ("half_a", "half_b")}


def fit(job):
    """tv.fit on a data state that only contains the fold's training views."""
    fold, views, seed, output, epochs = job
    full = {k: tv.D[k] for k in ("single", "cameras", "gains", "trained")}
    single = full["single"][:, views]
    everything = torch.tensor(tv.D["ranked"]["train"])
    try:
        tv.D.update(single=single, cameras=full["cameras"][views], gains=single.mean(1),
                    trained=everything[single[everything].mean(1) > 0].tolist())
        count = len(tv.D["trained"])
        _, _, epoch, error, seconds = tv.fit((ARM, seed, output / fold, epochs))
    finally:
        tv.D.update(full)
    return fold, seed, count, epoch, error, seconds


def nearest(cameras, held, views):
    """[held, views] weights of the nearest training views, equal over ties."""
    direction = torch.nn.functional.normalize(cameras[:, :3, 3], dim=1)
    cosine = direction[held] @ direction[views].T
    weight = (cosine > cosine.amax(1, keepdim=True) - 1e-4).float()
    return weight / weight.sum(1, keepdim=True)


def predictions(paths, rows):
    """[seeds, n, 14 or 1] predicted gains of saved checkpoints for all 14 test cameras."""
    out = []
    for path, name in paths:
        arm = tv.ARMS[name]
        loss = tv.histogram(arm)
        model = tv.build(arm, len(loss.centers))
        model.load_state_dict(torch.load(path, weights_only=True)["model"])
        out.append(tv.predict(arm, model, loss, rows))
    return torch.stack(out)


def score(prediction, rows, held):
    """Per context: Spearman, regret and absolute error averaged over the held-out views, and the view-specific R2."""
    at = tv.slates(rows)
    single = tv.D["single"][rows].numpy()[at][..., held]
    predicted = prediction.expand(-1, tv.VIEWS).numpy()[at][..., held]
    rho, regret = tv.ranking(predicted, single)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # contexts whose predictions all tie
        values = np.stack((np.nanmean(rho, 1), regret.mean(1), np.abs(predicted - single).mean((1, 2))), 1)
    truth = tv.specific(single)
    return values, float(1 - ((tv.specific(predicted) - truth) ** 2).sum() / (truth ** 2).sum())


def report(output, reference):
    summary, deltas, average, saved = [], [], [], {}
    for split in ("validation", "test"):
        rows = torch.tensor(tv.D["ranked"][split])
        scenes = np.array([tv.D["identity"][i].split("\x1f")[0] for i in rows[tv.slates(rows)[:, 0]]])
        objects, owner = np.unique(scenes, return_inverse=True)
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        interval = lambda x: [float(np.nanmean(x)), *np.quantile(np.nanmean(x[draws], 1), (.025, .975)).tolist()]
        whole = {a: predictions([(reference / a / f"seed{s}.pt", a) for s in run.SEEDS], rows) for a in (ARM, "mean")}
        fixed = tv.references(rows)
        combined = {d: torch.full_like(whole[ARM], torch.nan) for d in DESIGNS}
        for fold, views in folds().items():
            held = [k for k in ALL if k not in views]
            own = predictions([(output / fold / ARM / f"seed{s}.pt", ARM) for s in run.SEEDS], rows)
            design = next(d for d, members in DESIGNS.items() if fold in members)
            combined[design][..., held] = own[..., held]
            copied = own.clone()
            copied[..., held] = own[..., views] @ nearest(tv.D["cameras"], held, views).T
            methods = {"held out": own, "all views": whole[ARM], "nearest view": copied, "mean": whole["mean"],
                       **{k: v[None] for k, v in fixed.items()}}
            means = {}
            for name, runs in methods.items():
                results = [score(p, rows, held) for p in runs]
                per_object = np.nanmean([tv.per_object(v, owner, len(objects)) for v, _ in results], 0)
                if name == "closest candidate":  # a cosine, not a gain
                    per_object[:, 2], results = np.nan, [(None, np.nan)]
                means[name] = per_object
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    row = np.nanmean(per_object, 0).tolist()
                summary.append(dict(split=split, trained_on=fold, held_out=len(held), method=name, **dict(zip(METRICS, row)),
                                    view_specific_r2=float(np.mean([r for _, r in results]))))
            for other in methods:
                if other != "held out":
                    for k, metric in enumerate(METRICS):
                        if not np.isnan(means[other][:, k]).all():
                            d, low, high = interval(means["held out"][:, k] - means[other][:, k])
                            deltas.append(dict(split=split, trained_on=fold, reference=other, metric=metric, delta=d,
                                               low=low, high=high))
        # The average gain from 14 predictions that were all made for held-out views.
        at, gains = tv.slates(rows), tv.D["gains"][rows].numpy()
        ranked = {}
        for name, runs in {**{f"held out ({d})": p for d, p in combined.items()}, "all views": whole[ARM],
                           "mean": whole["mean"]}.items():
            saved[f"{split}/{name}"] = runs
            ranked[name] = np.mean([tv.per_object(np.stack(tv.ranking(p.mean(1).numpy()[at], gains[at]), 1), owner,
                                                  len(objects)) for p in runs], 0)
        for name, values in ranked.items():
            row = dict(split=split, method=name, spearman=float(values[:, 0].mean()), regret_db=float(values[:, 1].mean()))
            for k, metric in enumerate(("spearman", "regret_db")):
                d, low, high = interval(values[:, k] - ranked["mean"][:, k])
                row.update({f"{metric}_minus_mean": d, f"{metric}_low": low, f"{metric}_high": high})
            average.append(row)
    study.write_csv(output / "summary.csv", summary)
    study.write_csv(output / "paired_deltas.csv", deltas)
    study.write_csv(output / "average_gain.csv", average)
    atomic_save(dict(identity=tv.D["identity"], ranked=tv.D["ranked"], scores=saved), output / "scores.pt")
    for r in summary:
        print(f"{r['split'][:4]} {r['trained_on']:8s}{r['method']:18s}" + " ".join(f"{r[k]:7.3f}" for k in (*METRICS, "view_specific_r2")))
    for d in deltas:
        if d["split"] == "test" and d["metric"] != "mae_db" and d["reference"] in ("all views", "nearest view", "closest candidate"):
            print(f"test {d['trained_on']:8s}held out - {d['reference']:18s}{d['metric']:10s}{d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
    for r in average:
        print(f"average gain {r['split'][:4]} {r['method']:16s} {r['spearman']:.3f} / {r['regret_db']:.3f}; minus mean "
              f"{r['spearman_minus_mean']:+.3f} [{r['spearman_low']:+.3f}, {r['spearman_high']:+.3f}] / "
              f"{r['regret_db_minus_mean']:+.3f} [{r['regret_db_low']:+.3f}, {r['regret_db_high']:+.3f}]")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=here / "output/heldout")
    parser.add_argument("--reference", type=Path, default=here / "output/run", help="Output of train_views.py")
    parser.add_argument("--epochs", type=int, default=tv.RECIPE["epochs"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    tv.prepare(here / "output/inputs.pt")
    protocol = json.dumps(dict(folds=folds(), arm=tv.ARMS[ARM]._asdict(), recipe={**tv.RECIPE, "epochs": args.epochs},
                               seeds=run.SEEDS, selection="validation MAE of the mean over the training views"), indent=1)
    path = args.output / "protocol.json"
    if path.is_file() and path.read_text() != protocol:
        raise ValueError(f"{args.output} was trained with other settings.")
    path.write_text(protocol)
    jobs = [(fold, views, s, args.output, args.epochs) for fold, views in folds().items() for s in run.SEEDS
            if not (args.output / fold / ARM / f"seed{s}.pt").is_file()]
    jobs.sort(key=lambda j: -len(j[1]))  # the slow ones first
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            print("trained on {}, seed {}: {} actions, best epoch {}, validation MAE {:.4f} dB ({:.0f} s)".format(*future.result()),
                  flush=True)
    torch.set_num_threads(8)
    report(args.output, args.reference)


if __name__ == "__main__":
    main()
