"""Does a ListNet loss improve the ranking of the 14-view model (views_poses, SSIM gain)?

Every arm continues from the saved views_poses checkpoint of its seed for 20 epochs, with whole contexts in each
batch, the HL-Gauss loss and a learning rate falling from 5e-4 to 0 (cosine). The last epoch is kept, so nothing is
selected on I/J. Arms differ only in the added loss, the cross-entropy of softmax(predicted / T) against
softmax(true / T) over the ten candidates of a context, on the asinh scale of train_ssim.py:

  control      no ranking loss
  average      candidates ranked by the average gain, weight 1 (T = .25, close to the usual spread in a context)
  average_x3   the same with weight 3
  views        candidates ranked separately for each of the 14 test views, weight 1 (T = .5, their spread is larger)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import train_ssim as ts  # sets the import paths

import numpy as np
import torch

from src.data import pose_jitter
import run
import train_views as tv
from experiments.fastgs_extended_data import study
from src.utils.file_io import atomic_save

OUT = ts.HERE / "output/listnet"
START = ts.HERE / "output/run/views_poses"
ARMS = {"control": ("average", 0.), "average": ("average", 1.), "average_x3": ("average", 3.), "views": ("views", 1.)}
TEMPERATURE = {"average": .25, "views": .5}
EVEN = (.0007, .00183, .00403, .00802, .01693)  # tiers.py
CONTEXTS, LR = 13, 5e-4  # 130 actions per batch


def listnet(predicted, gains, target):
    """predicted, gains: [contexts, 10, 14] SSIM gains."""
    if target == "average":
        predicted, gains = predicted.mean(2, keepdim=True), gains.mean(2, keepdim=True)
    a, b = (ts.stretch(x) / TEMPERATURE[target] for x in (predicted, gains))
    return -(b.softmax(1) * a.log_softmax(1)).sum(1).mean()


def load(path):
    arm = ts.ARMS["views_poses"]
    loss = ts.histogram(arm)
    model = tv.build(arm, len(loss.centers))
    model.load_state_dict(torch.load(path, weights_only=True)["model"])
    return arm, loss, model


def fit(job):
    name, seed, epochs, output = job
    torch.set_num_threads(1)
    torch.manual_seed(1000 + seed)
    arm, loss, model = load(START / f"seed{seed}.pt")
    target, weight = ARMS[name]
    rows = torch.tensor(tv.D["ranked"]["train"])
    slates = rows[torch.from_numpy(tv.slates(rows))]
    steps = epochs * -(-len(slates) // CONTEXTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=tv.RECIPE["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator().manual_seed(1000 + seed)
    jitter = pose_jitter.sampler(tv.D["jitter"], tv.RECIPE["pose_jitter"])
    history, step, started = [], 0, time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        totals = np.zeros(2)
        for part in slates[torch.randperm(len(slates), generator=generator)].split(CONTEXTS):
            step += 1
            batch = part.flatten()
            scores = tv.outputs(arm, model, batch, jitter.rotations(1000 + seed, step)[0], tv.RECIPE["noise"])
            gains = tv.D["single"][batch]
            base = loss(scores, gains)
            shape = (len(part), 10, -1)
            rank = listnet(loss.predict_db(scores).reshape(shape), gains.reshape(shape), target)
            optimizer.zero_grad()
            (base + weight * rank).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tv.RECIPE["clip"])
            optimizer.step()
            scheduler.step()
            totals += np.array((base.item(), rank.item())) * len(part)
        history.append(dict(epoch=epoch, hlgauss=totals[0] / len(slates), listnet=totals[1] / len(slates),
                            seconds=round(time.monotonic() - started, 1)))
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / f"seed{seed}-epochs.csv", history)
    atomic_save(dict(arm=name, seed=seed, model=model.state_dict(), epochs=epochs), folder / f"seed{seed}.pt")
    return name, seed, time.monotonic() - started


def report(output):
    names = ("start", *ARMS)
    columns = ("spearman", "regret_x1000", "view_spearman", "view_regret_x1000", "even_top1", "error_asinh")
    summary, deltas = [], []
    for split in ("validation", "test"):
        rows = torch.tensor(tv.D["ranked"][split])
        at = tv.slates(rows)
        owner = np.unique([tv.D["identity"][i].split("\x1f")[0] for i in rows[at[:, 0]]], return_inverse=True)[1]
        count = owner.max() + 1
        draws = np.random.default_rng(77).integers(count, size=(10000, count))
        true, means = tv.D["gains"][rows], {}
        for name in names:
            seeds = []
            for seed in run.SEEDS:
                arm, loss, model = load((START if name == "start" else output / name) / f"seed{seed}.pt")
                prediction = tv.predict(arm, model, loss, rows)
                values = tv.evaluate(prediction, rows, np.array(EVEN, np.float32))[0]
                error = (ts.stretch(prediction.mean(1)) - ts.stretch(true)).abs().numpy()[at].mean(1)
                values = np.column_stack((values[:, 0], 1000 * values[:, 1], values[:, 4], 1000 * values[:, 5], 100 * values[:, 3], error))
                seeds.append(tv.per_object(values, owner, count))
                summary.append(dict(split=split, arm=name, seed=seed, **dict(zip(columns, np.nanmean(seeds[-1], 0)))))
            means[name] = np.nanmean(seeds, 0)
        for new, ref in [(a, "control") for a in ARMS if a != "control"] + [(a, "start") for a in ARMS]:
            d = means[new] - means[ref]
            low, high = np.quantile(np.nanmean(d[draws], 1), (.025, .975), axis=0)
            deltas += [dict(split=split, new=new, reference=ref, metric=c, delta=x, low=l, high=h)
                       for c, x, l, h in zip(columns, np.nanmean(d, 0), low, high)]
    study.write_csv(output / "by_seed.csv", summary)
    study.write_csv(output / "paired_deltas.csv", deltas)
    for split in ("validation", "test"):
        for name in names:
            r = [[s[c] for c in columns] for s in summary if (s["split"], s["arm"]) == (split, name)]
            print(f"{split[:4]} {name:11s}", " ".join(f"{c} {x:.3f} ({s:.3f})" for c, x, s in zip(columns, np.mean(r, 0), np.std(r, 0, ddof=1))))
    for d in deltas:
        print(f"{d['split'][:4]} {d['new']:11s}- {d['reference']:8s}{d['metric']:18s}{d['delta']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"
              f"{' *' if d['low'] > 0 or d['high'] < 0 else ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    ts.prepare()
    jobs = [(a, s, args.epochs, args.output) for a in ARMS for s in run.SEEDS if not (args.output / a / f"seed{s}.pt").is_file()]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            print("{} seed {} ({:.0f} s)".format(*future.result()), flush=True)
    torch.set_num_threads(8)
    report(args.output)


if __name__ == "__main__":
    main()
