"""Compare models with every baseline on the same candidates. Nothing is trained and no GPU is needed.

Candidates with a gain below 0 dB are dropped for every method, redundant views are not ranked (src/data/gain_rules.py).
Reads <OUTPUT>/<method>/scores.pt for every method that has been run, plus any model given as
--model name=scores.pt (format: data.py). Score files from before the rules are refused. Spearman and regret are averaged per object, then over objects and
runs. Differences are paired object bootstraps (10,000 draws).

  python -m baselines.evaluate                                      the baselines alone
  python -m baselines.evaluate --model mine=path/to/scores.pt       and the difference of a model to each of them

Writes summary.csv, by_context_size.csv and, with --model, paired_deltas.csv.
"""
import argparse
from pathlib import Path
import warnings

import numpy as np

from baselines.data import OUTPUT, SPLITS, load_benchmark, load_scores
from baselines.ranking import METRICS, bootstrap_delta, per_object_ranking, random_choice, slates, write_csv
from src.data.records import sample_key

BASELINES = ("farthest", "nearest_test_camera", "unseen_hull_pixels", "unseen_hull_surface", "fisherrf", "vin_nbv",
             "vin_nbv_old", "vin_nbv_rri", "pose", "pose_texture", "pose_hull", "lvsm", "pose_lvsm", "hl_reg_wide_da3",
             "per_view", "per_view_da3")  # and our other models, experiments/gain_rules
SIZES = {"2-3": (2, 3), "4-6": (4, 6), "8-15": (8, 15)}


def named_path(text):
    name, _, path = text.partition("=")
    if not name or not path or name in (*BASELINES, "random"):
        raise argparse.ArgumentTypeError("Expected name=scores.pt with a name that is not a baseline.")
    return name, Path(path)


def object_means(runs, objects):
    """[objects, metrics], averaged over the runs."""
    values = np.array([[run.get(o, (np.nan, np.nan)) for o in objects] for run in runs])
    with warnings.catch_warnings():  # an object has no Spearman if all its gains are tied
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=0)


def evaluate_split(split, samples, gains, files):
    """Rows of the summary, the paired differences and the split by context size."""
    keys = [sample_key(s) for s in samples]
    groups = slates(samples)
    scores = {name: load_scores(path, split, keys) for name, (path, _) in files.items()}
    views = np.array([len(s.context_poses) for s in samples])
    objects = sorted({s.scene_id for s in samples})

    def rank(name, selected):
        if name == "random":
            return [random_choice(samples, selected, gains)]
        return [per_object_ranking(samples, selected, run, gains) for run in scores[name]]

    names = [*files, "random"]
    means = {name: object_means(rank(name, groups), objects) for name in names}
    summary = [dict(split=split, method=name, runs=len(scores.get(name, [0])), objects=len(objects), actions=len(samples),
                    **dict(zip(METRICS, np.nanmean(means[name], axis=0).tolist()))) for name in names]
    draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
    deltas = []
    for model in [name for name, (_, is_model) in files.items() if is_model]:
        for reference in names:
            if reference != model:
                for k, metric in enumerate(METRICS):
                    delta, low, high = bootstrap_delta(means[reference][:, k], means[model][:, k], draws)
                    deltas.append(dict(split=split, model=model, reference=reference, metric=metric,
                                       delta=delta, low=low, high=high))
    sizes = []
    for label, (low, high) in SIZES.items():
        selected = [rows for rows in groups if low <= views[rows[0]] <= high]
        present = sorted({samples[rows[0]].scene_id for rows in selected})
        for name in names:
            values = np.nanmean(object_means(rank(name, selected), present), axis=0).tolist()
            sizes.append(dict(split=split, views=label, method=name, **dict(zip(METRICS, values))))
    return summary, deltas, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=named_path, action="append", default=[], metavar="NAME=SCORES")
    parser.add_argument("--output", type=Path, default=OUTPUT / "comparison")
    args = parser.parse_args()
    files = {name: (path, True) for name, path in args.model}
    files.update({name: (OUTPUT / name / "scores.pt", False) for name in BASELINES})
    for name in [n for n, (path, is_model) in files.items() if not is_model and not path.is_file()]:
        print(f"{name}: left out, {files.pop(name)[0]} does not exist")
    samples, indices, gains = load_benchmark()
    tables = [[], [], []]
    for split in SPLITS:
        rows = indices[split]
        for table, part in zip(tables, evaluate_split(split, [samples[i] for i in rows], gains[rows].numpy(), files)):
            table.extend(part)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("summary", "paired_deltas", "by_context_size"), tables):
        if table:
            write_csv(args.output / f"{name}.csv", table)
    summary, deltas, _ = tables
    for split in SPLITS:
        print(f"\n{split:24s} Spearman  regret (dB)")
        for r in sorted((r for r in summary if r["split"] == split), key=lambda r: r["selection_regret_db"]):
            print(f"{r['method']:24s} {r['within_context_spearman']:8.3f}  {r['selection_regret_db']:.3f}")
    for d in deltas:
        mark = "*" if d["low"] > 0 or d["high"] < 0 else ""
        print(f"{d['split'][:4]} {d['model']} - {d['reference']:20s} {d['metric']:24s} "
              f"{d['delta']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] {mark}")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
