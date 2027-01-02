"""Single-view accuracy of the per_view models: the gain on each of the 14 test views, views below 0 dB ignored.

  python experiments/gain_rules/view_metrics.py      after fit_models.py save; writes output/view_metrics.csv

mae_db: mean absolute error over the candidate-view pairs. spearman and regret_db: the candidates of a context ranked for
one test view at a time, among those whose gain on it is not below 0. Averaged per object. hl_reg_wide predicts one average,
which stands for every view.
"""
from collections import defaultdict

import fit_models as fm  # sets the import paths

import numpy as np
import torch

from baselines.data import OUTPUT as SCORES, load_scores
from baselines.ranking import _centered_ranks, write_csv
from src.data.gain_rules import mask_negative_views


def metrics(predicted, truth, context, scene):
    """[spearman, regret_db, mae_db] averaged over objects. truth is NaN where a view is ignored."""
    values, members = defaultdict(list), defaultdict(list)
    for i, c in enumerate(context):
        members[c].append(i)
    for rows in members.values():
        t, p = truth[rows], predicted[rows]
        known, rho, regret = ~np.isnan(t), [], []
        for v in range(t.shape[1]):
            y, s = t[known[:, v], v], p[known[:, v], v]
            if len(y) < 2:
                continue
            a, b = _centered_ranks(y), _centered_ranks(s)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            rho.append(a @ b / norm if norm else 0.)
            regret.append(y.max() - y[s.argmax()])
        values[scene[rows[0]]].append((np.mean(rho), np.mean(regret), np.abs(p - t)[known].mean()))
    return np.mean([np.mean(v, 0) for v in values.values()], 0)


def main():
    fm.load(fm.OUTPUT / "inputs.pt")
    saved = torch.load(fm.OUTPUT / "view-predictions.pt", weights_only=True)["predictions"]
    table = []
    for split in ("validation", "test"):
        rows = fm.D["candidates"][split]
        truth = mask_negative_views(fm.D["signed"][rows]).numpy()
        keys = [fm.D["identity"][i] for i in rows]
        scene = [k.split("\x1f")[0] for k in keys]
        average = load_scores(SCORES / "hl_reg_wide/scores.pt", split, keys)[0]
        for name, p in {**{n: v[split][0].numpy() for n, v in saved.items()},
                        "hl_reg_wide (average for every view)": np.repeat(average[:, None], truth.shape[1], 1)}.items():
            values = metrics(p, truth, fm.D["context_of"][rows].tolist(), scene)
            table.append(dict(split=split, model=name, **dict(zip(("spearman", "regret_db", "mae_db"), values.tolist()))))
            print(table[-1])
    write_csv(fm.OUTPUT / "view_metrics.csv", table)


if __name__ == "__main__":
    main()
