"""Does predicting the gain on each of the 14 test views beat predicting only their mean?

All arms use the inputs, regularization, training actions (mean gain above 0 dB), batches and seeds of hl_reg_wide
(fastgs_ijkl_split/balanced_tiers.py). They differ in what they know about the test cameras and in the target:

  mean           hl_reg_wide refitted: no test cameras, the mean gain
  mean_poses     test camera poses, but only the mean gain as target (HL-Gauss on the average of the 14 output rows)
  views_poses    the same network, trained on the 14 single gains
  views_noposes  hl_reg_wide with 14 output rows in a fixed order, trained on the 14 single gains, no test cameras

mean_poses against views_poses isolates the single-view targets; views_noposes shows whether poses are needed.
Checkpoints and learning rate follow one criterion for all arms: the absolute error of the predicted mean gain on I/J.
The prediction for the mean is the average of the 14 predicted gains. On single views, arms without single-view
outputs predict their mean gain for every view. Each arm is scored on validation I/J and test K/L.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time
import warnings
from typing import NamedTuple

import view_labels  # sets the import paths and the complete-data folder

import numpy as np
import torch

import context_first as cf
import fisherrf_compare as fc
from src.data import pose_jitter
import run
from experiments.fastgs_extended_data import study
from src.models.classifier import GainTiers
from src.models.hlgauss import ContinuousHLGaussLoss
from src.utils.file_io import atomic_save
from src.utils.geometry import RELATIVE_POSE_DIM
from train import SCHEDULER_OPTIONS
from baselines.per_view.model import TestViewHead, camera_inputs

HERE = Path(__file__).resolve().parent
VIEWS = view_labels.VIEWS
RECIPE = {**cf.RECIPE, "dropout": .4, "noise": .5, "epochs": 100}
SAVED = HERE.parent / "fastgs_ijkl_split/output/hlgauss-combined-20261220/hl_reg_wide"
D = {}


class Arm(NamedTuple):
    poses: bool  # test cameras as input
    single: bool  # trained on the 14 single gains
    low: float = -2.
    high: float = 10.
    hidden: int = RECIPE["hidden"]


ARMS = {"mean": Arm(False, False, -.2, 8.2), "mean_poses": Arm(True, False), "views_poses": Arm(True, True),
        "views_noposes": Arm(False, True)}
COMPARISONS = (("views_poses", "mean"), ("views_poses", "mean_poses"), ("views_poses", "views_noposes"),
               ("mean_poses", "mean"), ("views_noposes", "mean"), ("views_poses", "closest candidate"))


def prepare(path):
    """Everything the fits read, cached because loading the token file is slow."""
    if not path.is_file():
        samples, everything, gains = fc.setup()
        single, cameras = view_labels.load(samples)
        extra = cf.extra_features(None)
        keep = ("views", "view_mask", "context_of", "relative", "candidate")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(dict(identity=view_labels.identity(samples), gains=gains, single=single, cameras=cameras,
                         extra=extra, jitter=run.jitter_state(), ranked=everything, trained=cf.STATE["indices"]["train"],
                         **{k: cf.STATE[k].clone() for k in keep}), path)
    D.update(torch.load(path, weights_only=True))


def histogram(arm):
    return ContinuousHLGaussLoss(round((arm.high - arm.low) / .1), arm.low, arm.high)


def build(arm, bins):
    options = dict(width=RECIPE["width"], context_layers=0, heads=RECIPE["heads"], dropout=RECIPE["dropout"],
                   hidden_dim=arm.hidden)
    sizes = D["views"].shape[-1], D["extra"].shape[1]
    if arm.poses:
        return TestViewHead(*sizes, output_dim=bins, **options)
    return cf.ContextFirstHead(*sizes, output_dim=bins * (VIEWS if arm.single else 1), **options)


def outputs(arm, model, rows, rotation=None, noise=0.):
    """[B, 14, bins] or, for arms that only know the mean, [B, 1, bins]."""
    context = D["context_of"][rows]
    views, mask, extra = D["views"][context].clone(), D["view_mask"][context], D["extra"][rows].clone()
    if arm.poses:
        relative, in_context, candidate, *test = camera_inputs(D["jitter"], rows, D["cameras"], rotation)
    else:
        relative, in_context, candidate = pose_jitter.pose_inputs(D["jitter"], rows, rotation)
        test = ()
    views[..., -RELATIVE_POSE_DIM:] = in_context
    if noise:
        views[..., :-RELATIVE_POSE_DIM] += noise * torch.randn_like(views[..., :-RELATIVE_POSE_DIM])
        extra[:, cf.GEOMETRY:] += noise * torch.randn_like(extra[:, cf.GEOMETRY:])
    scores = model(views, mask, relative, candidate, extra, *test)
    scores = scores.reshape(len(rows), -1, model.head[-1].out_features if arm.poses or not arm.single
                            else model.head[-1].out_features // VIEWS)
    return scores if arm.single or not arm.poses else scores.mean(1, keepdim=True)


def targets(arm, rows):
    return D["single"][rows] if arm.single else D["gains"][rows, None]


@torch.no_grad()
def predict(arm, model, loss, rows):
    """[n, 14] or [n, 1] predicted gains in dB."""
    model.eval()
    return torch.cat([loss.predict_db(outputs(arm, model, part)) for part in rows.split(1024)])


def selection_error(prediction, gains):
    """What checkpoints and learning rate follow; ssim_gain/train_ssim.py replaces it."""
    return float((prediction.mean(1) - gains).abs().mean())


def fit(job):
    name, seed, output, epochs = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    arm, loss = ARMS[name], histogram(ARMS[name])
    model = build(arm, len(loss.centers))
    train, validation = torch.tensor(D["trained"]), torch.tensor(D["ranked"]["validation"])
    with torch.no_grad():
        prior = torch.stack([loss.targets(k[~k.isnan()]).mean(0) for k in targets(arm, train).T])  # one row per target
        prior = prior.flatten() if arm.single and not arm.poses else prior.mean(0)
        model.head[-1].bias.copy_(prior.log())
    optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    generator = torch.Generator().manual_seed(seed)
    jitter = pose_jitter.sampler(D["jitter"], RECIPE["pose_jitter"])
    best, best_epoch, best_state, history, step = float("inf"), 0, None, [], 0
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for batch in train[torch.randperm(len(train), generator=generator)].split(RECIPE["batch"]):
            step += 1
            value = loss(outputs(arm, model, batch, jitter.rotations(seed, step)[0], RECIPE["noise"]), targets(arm, batch))
            optimizer.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["clip"])
            optimizer.step()
            total += value.item() * len(batch)
        error = selection_error(predict(arm, model, loss, validation), D["gains"][validation])
        scheduler.step(error)
        history.append(dict(epoch=epoch, train_loss=total / len(train), val_mae_db=error,
                            lr=optimizer.param_groups[0]["lr"], seconds=round(time.monotonic() - started, 1)))
        if error < best:
            best, best_epoch = error, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / f"seed{seed}-epochs.csv", history)
    atomic_save(dict(arm=name, seed=seed, model=best_state, best_epoch=best_epoch, recipe=RECIPE), folder / f"seed{seed}.pt")
    return name, seed, best_epoch, best, time.monotonic() - started


def slates(rows):
    """[contexts, candidates] positions in rows; every context of the corpus has ten candidates."""
    order = torch.argsort(D["context_of"][rows], stable=True)
    counts = torch.bincount(D["context_of"][rows])
    if set(counts[counts > 0].tolist()) != {10}:
        raise ValueError("Expected ten candidates in every context.")
    return order.reshape(-1, 10).numpy()


def ranks(x):
    """Ranks along axis 1, ties averaged."""
    return ((x[:, :, None] > x[:, None]).sum(2) + .5 * (x[:, :, None] == x[:, None]).sum(2))


def ranking(scores, gains):
    """Per context (and view): Spearman and regret for [contexts, 10, ...] arrays."""
    a, b = (ranks(x) - 5. for x in (scores, gains))
    norm = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    rho = np.divide((a * b).sum(1), norm, out=np.full(norm.shape, np.nan), where=norm > 0)
    picked = np.take_along_axis(gains, scores.argmax(1)[:, None], 1)[:, 0]
    return rho, gains.max(1) - picked


def specific(x):
    """What is special about a view: [contexts, 10, 14] without the candidate means and the view means."""
    return x - x.mean(1, keepdims=True) - x.mean(2, keepdims=True) + x.mean((1, 2), keepdims=True)


METRICS = ("mean_spearman", "mean_regret_db", "mean_mae_db", "dynamic_top1", "view_spearman", "view_regret_db", "view_mae_db")


def evaluate(prediction, rows, cutoffs):
    """Per-context values of METRICS, and the share of the view-specific variance the prediction explains."""
    at = slates(rows)
    gains, single = D["gains"][rows].numpy()[at], D["single"][rows].numpy()[at]
    predicted = prediction.numpy()
    mean = predicted.mean(1)[at]
    predicted = np.broadcast_to(predicted, (len(rows), VIEWS))[at]
    level = lambda x: np.searchsorted(cutoffs, x)
    rho, regret = ranking(mean, gains)
    view_rho, view_regret = ranking(predicted, single)
    values = np.stack((rho, regret, np.abs(mean - gains).mean(1), (level(mean) == level(gains)).mean(1),
                       np.nanmean(view_rho, 1), view_regret.mean(1), np.abs(predicted - single).mean((1, 2))), 1)
    truth = specific(single)
    return values, 1 - ((specific(predicted) - truth) ** 2).sum() / (truth ** 2).sum()


def references(rows):
    """No model: the true mean gain used for every view, and the candidate closest to each test camera.

    Closeness says nothing about the mean gain, so only its single-view metrics have a meaning."""
    direction = [torch.nn.functional.normalize(p[:, :3, 3], dim=1) for p in (D["jitter"]["candidate_pose"][rows], D["cameras"])]
    return {"true mean gain": D["gains"][rows, None], "closest candidate": direction[0] @ direction[1].T}


def per_object(values, owner, count):
    """[objects, metrics] means over the contexts of each object, skipping undefined Spearmans."""
    ok = np.isfinite(values)
    return np.stack([np.bincount(owner, np.where(ok[:, k], values[:, k], 0), count)
                     / np.bincount(owner, ok[:, k], count) for k in range(values.shape[1])], 1)


def report(output):
    cutoffs = GainTiers.fit(D["gains"][D["ranked"]["train"]]).cutoffs.numpy()
    summary, deltas, scores = [], [], {}
    paths = {a: [output / a / f"seed{s}.pt" for s in run.SEEDS] for a in ARMS}
    paths["saved hl_reg_wide"] = [SAVED / f"seed{s}.pt" for s in run.SEEDS]
    paths = {a: p for a, p in paths.items() if all(f.is_file() for f in p)}
    for split in ("validation", "test"):
        rows = torch.tensor(D["ranked"][split])
        scenes = np.array([D["identity"][i].split("\x1f")[0] for i in rows[slates(rows)[:, 0]]])
        objects, owner = np.unique(scenes, return_inverse=True)
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        means = {}
        for name, files in paths.items():
            arm = ARMS.get(name, ARMS["mean"])
            loss, results = histogram(arm), []
            model = build(arm, len(loss.centers))
            for file in files:
                checkpoint = torch.load(file, weights_only=True)
                model.load_state_dict(checkpoint["model"])
                prediction = predict(arm, model, loss, rows)
                scores[f"{split}/{name}/{checkpoint['seed']}"] = prediction
                values, explained = evaluate(prediction, rows, cutoffs)
                results.append(per_object(values, owner, len(objects)))
                summary.append(dict(split=split, arm=name, seed=checkpoint["seed"], best_epoch=checkpoint["best_epoch"],
                                    **dict(zip(METRICS, np.nanmean(results[-1], 0).tolist())),
                                    view_specific_r2=float(explained)))
            means[name] = np.nanmean(results, 0)
        for name, prediction in references(rows).items():
            values, explained = evaluate(prediction, rows, cutoffs)
            if name == "closest candidate":  # a cosine, not a gain
                values[:, [k for k, m in enumerate(METRICS) if m not in ("view_spearman", "view_regret_db")]] = np.nan
                explained = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
                means[name] = per_object(values, owner, len(objects))
                row = np.nanmean(means[name], 0).tolist()
            summary.append(dict(split=split, arm=name, seed="-", best_epoch=np.nan, **dict(zip(METRICS, row)),
                                view_specific_r2=float(explained)))
        for new, reference in COMPARISONS:
            if new in means and reference in means:
                difference = means[new] - means[reference]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    boot = np.nanmean(difference[draws], 1)
                for k, metric in enumerate(METRICS):
                    if np.isnan(difference[:, k]).all():
                        continue
                    low, high = np.quantile(boot[:, k], (.025, .975))
                    deltas.append(dict(split=split, new=new, reference=reference, metric=metric,
                                       delta=float(np.nanmean(difference[:, k])), low=float(low), high=float(high)))
    study.write_csv(output / "by_seed.csv", summary)
    study.write_csv(output / "paired_deltas.csv", deltas)
    atomic_save(dict(identity=D["identity"], ranked=D["ranked"], scores=scores), output / "scores.pt")
    keys = (*METRICS, "view_specific_r2", "best_epoch")
    averaged = [dict(split=split, arm=name, **{k: float(np.mean([r[k] for r in summary if (r["split"], r["arm"])
                                                                == (split, name)])) for k in keys})
                for split in ("validation", "test") for name in (*paths, "true mean gain", "closest candidate")]
    study.write_csv(output / "summary.csv", averaged)
    print(f"{'':28s}" + " ".join(f"{k[:14]:>14s}" for k in keys))
    for r in averaged:
        print(f"{r['split'][:4]:5s}{r['arm']:23s}" + " ".join(f"{r[k]:14.4f}" for k in keys))
    for d in deltas:
        if d["metric"] in ("mean_spearman", "mean_regret_db", "view_spearman", "view_regret_db"):
            print(f"{d['split'][:4]} {d['new']:14s} - {d['reference']:14s} {d['metric']:15s} {d['delta']:+.4f} "
                  f"[{d['low']:+.4f}, {d['high']:+.4f}] {'*' if d['low'] > 0 or d['high'] < 0 else ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=HERE / "output/run")
    parser.add_argument("--inputs", type=Path, default=HERE / "output/inputs.pt")
    parser.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--seeds", type=int, default=len(run.SEEDS), help="Only the first seeds (timing runs)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    prepare(args.inputs)
    print(f"{len(D['identity'])} actions, {len(D['trained'])} for training", flush=True)
    protocol = json.dumps(dict(arms={a: v._asdict() for a, v in ARMS.items()}, recipe={**RECIPE, "epochs": args.epochs},
                               seeds=run.SEEDS, data=str(run.DATA), selection="validation MAE of the mean gain"),
                          indent=1, default=str)
    saved = args.output / "protocol.json"
    if saved.is_file() and saved.read_text() != protocol:
        raise ValueError(f"{args.output} was trained with other settings.")
    saved.write_text(protocol)
    jobs = [(a, s, args.output, args.epochs) for a in args.arms.split(",") for s in run.SEEDS[:args.seeds]
            if not (args.output / a / f"seed{s}.pt").is_file()]
    jobs.sort(key=lambda j: not ARMS[j[0]].poses)  # the slow ones first
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            print("{} seed {}: best epoch {}, validation MAE {:.4f} dB ({:.0f} s)".format(*future.result()), flush=True)
    if not args.no_report:
        torch.set_num_threads(8)
        report(args.output)


if __name__ == "__main__":
    main()
