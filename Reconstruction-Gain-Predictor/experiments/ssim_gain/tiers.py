"""Six SSIM-gain tiers, several boundary choices, scored on the fits of train_ssim.py. No training.

  dynamic   the project's usual rule: <= 0, then five equally common tiers of the positive training gains
  sixths    six equally common tiers of the training gains; the lowest one is "practically no gain"
  doubling  round numbers: up to .001, .002, .004, .008, .016 and above
  even      boundaries that make the least accurate tier as accurate as possible on I/J, over both models and all
            seeds; at least 10 % of the training gains per tier (exact search over a grid of training quantiles)

Boundaries come from the training split, for `even` also from I/J. K/L is only scored. A model's tier is the tier of
its predicted gain. The average gain and the single test views have their own quantiles.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import train_ssim as ts

import run
import train_views as tv
from experiments.fastgs_extended_data import study
from src.models.classifier import GainTiers
from src.utils.file_io import atomic_save

HERE = Path(__file__).resolve().parent
PSNR_RUN = HERE.parent / "per_view_gain/output/run"
PSNR_ARMS, psnr_histogram = tv.ARMS, tv.histogram  # before ts.prepare replaces them
MODELS = ("views_poses", "mean")
DOUBLING = (.001, .002, .004, .008, .016)
MIN_SHARE = .1


def level(x, cuts):
    """A gain on a boundary belongs to the lower tier, so that the lowest tier of `dynamic` is gain <= 0."""
    return np.searchsorted(np.asarray(cuts), x, side="left")


def even_cuts(training, pairs, size=120):
    """Cutoffs with the largest possible minimum recall. pairs: (true, predicted) gains per model and seed."""
    grid = np.unique(np.quantile(training, np.linspace(0, 1, size + 1)[1:-1]).round(5))
    share = np.concatenate(([0], np.searchsorted(np.sort(training), grid, side="right") / len(training), [1]))
    n, recall = len(grid) + 2, 0  # boundary 0 is -inf, boundary n-1 is +inf
    for true, predicted in pairs:
        table = np.zeros((n, n))
        np.add.at(table, (level(true, grid) + 1, level(predicted, grid) + 1), 1)
        table = table.cumsum(0).cumsum(1)  # [i, j]: true below boundary i and predicted below boundary j
        i, j = np.meshgrid(range(n), range(n), indexing="ij")
        inside = table[j, j] - table[i, j] - table[j, i] + table[i, i]
        recall = recall + inside / np.maximum(table[j, -1] - table[i, -1], 1) / len(pairs)
    allowed = share[None] - share[:, None] >= MIN_SHARE
    recall = np.where(allowed, recall, -1.)
    best, back = np.full(n, -1.), []
    best[0] = 2.
    for _ in range(6):
        value = np.minimum(best[:, None], recall)
        back.append(value.argmax(0))
        best = value.max(0)
    path = [n - 1]
    for b in reversed(back):
        path.append(b[path[-1]])
    assert path[-1] == 0
    return grid[np.array(path[-2:0:-1]) - 1], best[-1]


def predictions(folder, arms, make_histogram, names, rows, cache):
    """{(arm, seed, split): predicted gains}, kept in cache until a checkpoint changes."""
    stamp = [(folder / n / f"seed{s}.pt").stat().st_mtime_ns for n in names for s in run.SEEDS]
    if cache.is_file():
        saved = torch.load(cache, weights_only=True)
        if saved["stamp"] == stamp:
            return saved["predictions"]
    out = {}
    for name in names:
        loss = make_histogram(arms[name])
        model = tv.build(arms[name], len(loss.centers))
        for seed in run.SEEDS:
            state = torch.load(folder / name / f"seed{seed}.pt", weights_only=True)
            model.load_state_dict(state["model"])
            for split, r in rows.items():
                out[name, seed, split] = tv.predict(arms[name], model, loss, r)
    atomic_save(dict(stamp=stamp, predictions=out), cache)
    return out


def hits(true, predicted, cuts, owner, count):
    """[objects, 6] actions (or action views) per true tier, and how many of them are predicted right."""
    t, p = level(true, cuts), level(predicted, cuts)
    owner = np.broadcast_to(owner.reshape(-1, *[1] * (t.ndim - 1)), t.shape)
    total, right = np.zeros((count, 6)), np.zeros((count, 6))
    np.add.at(total, (owner, t), 1)
    np.add.at(right, (owner, t), p == t)
    return total, right, (np.abs(t - p) <= 1).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=HERE / "output/run")
    parser.add_argument("--output", type=Path, default=HERE / "output/tiers")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    psnr = ts.prepare()
    D = tv.D
    ssim = D["gains"]
    train = torch.tensor(D["ranked"]["train"])
    rows = {s: torch.tensor(D["ranked"][s]) for s in ("validation", "test")}
    owners = {s: np.unique([D["identity"][i].split("\x1f")[0] for i in r], return_inverse=True)[1] for s, r in rows.items()}
    ours = predictions(args.run, ts.ARMS, ts.histogram, tuple(ts.ARMS), rows, args.output / "predictions.pt")
    other = predictions(PSNR_RUN, PSNR_ARMS, psnr_histogram, MODELS, rows, args.output / "predictions-psnr.pt")

    # ranking of the ten candidates, by SSIM gain and by PSNR gain
    ranking, ranking_rows = {}, []
    sources = {**{f"{n} (SSIM)": (ours, n) for n in ts.ARMS}, **{f"{n} (PSNR)": (other, n) for n in MODELS}}
    for metric, gains in (("SSIM", ssim), ("PSNR", psnr)):
        D["gains"] = gains
        for split, r in rows.items():
            scene = owners[split][tv.slates(r)[:, 0]]
            for name, (pool, arm) in sources.items():
                values = np.mean([tv.per_object(tv.evaluate(pool[arm, s, split], r, np.zeros(5))[0], scene, scene.max() + 1)
                                  for s in run.SEEDS], 0)
                if metric == "PSNR":
                    values = values[:, :2]  # D["single"] holds SSIM
                ranking[metric, split, name] = values
                row = dict(zip(tv.METRICS, np.nanmean(values, 0)))
                ranking_rows.append(dict(ranked_by=metric, split=split, model=name,
                                         **{k: row.get(k, np.nan) for k in ("mean_spearman", "mean_regret_db",
                                                                            "view_spearman", "view_regret_db")}))
    D["gains"] = ssim
    study.write_csv(args.output / "ranking.csv", ranking_rows)
    print("Regret in the unit of the ranked metric (SSIM: x 1000)")
    for r in ranking_rows:
        k = 1000 if r["ranked_by"] == "SSIM" else 1
        print(f"{r['ranked_by']} {r['split'][:4]} {r['model']:20s} average {r['mean_spearman']:.3f} / {k * r['mean_regret_db']:.3f}"
              f"   single views {r['view_spearman']:.3f} / {k * r['view_regret_db']:.3f}")

    def interval(split, statistic, objects):
        draws = np.random.default_rng(77).integers(objects, size=(10000, objects))
        return np.quantile(statistic(draws), (.025, .975))

    deltas = []
    for metric, new, ref in (("SSIM", "views_poses (SSIM)", "mean (SSIM)"), ("SSIM", "mean (SSIM)", "mean_linear (SSIM)"),
                             ("SSIM", "mean (SSIM)", "mean (PSNR)"), ("SSIM", "views_poses (SSIM)", "views_poses (PSNR)"),
                             ("PSNR", "mean (SSIM)", "mean (PSNR)"), ("PSNR", "views_poses (SSIM)", "views_poses (PSNR)")):
        for split in rows:
            d = (ranking[metric, split, new] - ranking[metric, split, ref])[:, :2]
            low, high = zip(*[interval(split, lambda w, c=c: np.nanmean(c[w], 1), len(d)) for c in d.T])
            for k, name in enumerate(("spearman", "regret")):
                deltas.append(dict(tiers="-", target=f"average, ranked by {metric}", split=split, new=new, reference=ref,
                                   metric=name, delta=np.nanmean(d[:, k]), low=low[k], high=high[k]))

    # tiers
    table, chosen = [], []
    for target, truth, names in (("average", ssim[:, None], MODELS + ("mean_linear",)), ("single views", D["single"], MODELS[:1])):
        values = truth[train].numpy().ravel()
        tuned = [n for n in names if n in MODELS]
        point = lambda key: (ours[key].mean(1, keepdim=True) if target == "average" else ours[key]).numpy()
        pairs = [(truth[rows["validation"]].numpy().ravel(), point((n, s, "validation")).ravel()) for n in tuned for s in run.SEEDS]
        even, floor = even_cuts(values, pairs)
        variants = {"dynamic": GainTiers.fit(torch.tensor(values)).cutoffs.numpy(),
                    "sixths": np.quantile(values, np.arange(1, 6) / 6), "doubling": np.array(DOUBLING), "even": even}
        for variant, cuts in variants.items():
            chosen.append(dict(target=target, tiers=variant, **{f"cut{k + 1}": c for k, c in enumerate(cuts)},
                               **{f"train_share{k}": x for k, x in enumerate(np.bincount(level(values, cuts), minlength=6) / len(values))}))
            commonest = np.bincount(level(values, cuts), minlength=6).argmax()
            for split, r in rows.items():
                owner = owners[split]
                count, kept = owner.max() + 1, {}
                for name in names:
                    parts = [hits(truth[r].numpy(), point((name, s, split)), cuts, owner, count) for s in run.SEEDS]
                    total, right = parts[0][0], np.mean([p[1] for p in parts], 0)
                    kept[name] = total, right
                    recall = right.sum(0) / total.sum(0)
                    table.append(dict(target=target, tiers=variant, split=split, model=name, top1=right.sum() / total.sum(),
                                      top1_seed_sd=np.std([p[1].sum() / total.sum() for p in parts], ddof=1),
                                      within_one=np.mean([p[2] for p in parts]), mean_recall=recall.mean(),
                                      lowest=recall.min(), highest=recall.max(), commonest=(total.sum(0) / total.sum())[commonest],
                                      **{f"recall{k}": x for k, x in enumerate(recall)},
                                      **{f"n{k}": int(x) for k, x in enumerate(total.sum(0))}))
                if len(names) > 1:
                    (total, a), (_, b) = kept["views_poses"], kept["mean"]
                    top1 = lambda w, x: x[w].sum((1, 2)) / total[w].sum((1, 2))
                    macro = lambda w, x: (x[w].sum(1) / np.maximum(total[w].sum(1), 1)).mean(1)
                    for metric, f in (("top1", top1), ("mean_recall", macro)):
                        everyone = np.arange(count)[None]
                        low, high = interval(split, lambda w: f(w, a) - f(w, b), count)
                        deltas.append(dict(tiers=variant, target=target, split=split, new="views_poses (SSIM)", reference="mean (SSIM)",
                                           metric=metric, delta=float((f(everyone, a) - f(everyone, b))[0]), low=low, high=high))
        print(f"\n{target}: lowest recall reached by `even` on I/J {floor:.3f}")
    study.write_csv(args.output / "boundaries.csv", chosen)
    study.write_csv(args.output / "accuracy.csv", table)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    for c in chosen:
        print(f"{c['target']:13s}{c['tiers']:9s} cuts", " ".join(f"{c[f'cut{k}']:.5f}" for k in range(1, 6)),
              "  train share %", " ".join(f"{100 * c[f'train_share{k}']:.1f}" for k in range(6)))
    print(f"\n{'':44s} top-1   sd  +-1  mean  low high common | per tier")
    for r in table:
        print(f"{r['split'][:4]} {r['target']:13s}{r['tiers']:9s} {r['model']:14s}", " ".join(
            f"{100 * r[k]:5.1f}" for k in ("top1", "top1_seed_sd", "within_one", "mean_recall", "lowest", "highest", "commonest")),
            "|", " ".join(f"{100 * r[f'recall{k}']:5.1f}" for k in range(6)))
    print()
    for d in deltas:
        k = 1000 if d["metric"] == "regret" and "SSIM" in d["target"] else 1
        print(f"{d['split'][:4]} {d['target']:24s} {d['tiers']:9s}{d['new']:19s} - {d['reference']:19s} {d['metric']:12s}"
              f"{k * d['delta']:+.4f} [{k * d['low']:+.4f}, {k * d['high']:+.4f}]{' *' if d['low'] > 0 or d['high'] < 0 else ''}")


if __name__ == "__main__":
    main()
