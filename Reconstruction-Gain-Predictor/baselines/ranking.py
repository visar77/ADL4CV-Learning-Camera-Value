"""Within-context ranking metrics and paired differences between methods."""
from collections import defaultdict
import csv

import numpy as np

from src.data.records import context_key

METRICS = ("within_context_spearman", "selection_regret_db")


def slates(samples):
    """Rows of each context with at least two candidates."""
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[context_key(sample)].append(i)
    return [rows for rows in groups.values() if len(rows) >= 2]


def _centered_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - (counts + 1) / 2)[inverse]
    return ranks - ranks.mean()


def _object_means(rows):
    return {scene: (np.nanmean([r[0] for r in v]) if any(np.isfinite(r[0]) for r in v) else np.nan,
                    np.mean([r[1] for r in v])) for scene, v in rows.items()}


def per_object_ranking(samples, groups, scores, gains):
    """{object: (Spearman, regret in dB)}, both averaged over the contexts of the object."""
    rows = defaultdict(list)
    for indices in groups:
        y, s = gains[indices], scores[indices]
        picked = y[np.isclose(s, s.max(), rtol=1e-7, atol=1e-9)].mean()
        a, b = _centered_ranks(y), _centered_ranks(s)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        rho = float(np.clip(a @ b / norm, -1, 1)) if norm else np.nan
        rows[samples[indices[0]].scene_id].append((rho, float(y.max() - picked)))
    return _object_means(rows)


def random_choice(samples, groups, gains):
    """The same for a uniformly random pick: expected Spearman 0 and the expected regret."""
    rows = defaultdict(list)
    for indices in groups:
        rows[samples[indices[0]].scene_id].append((0., float(gains[indices].max() - gains[indices].mean())))
    return _object_means(rows)


def bootstrap_delta(reference, new, draws):
    """Mean of new - reference over objects with a 95 % interval. draws: [repeats, objects] resampled rows."""
    difference = np.asarray(new) - np.asarray(reference)
    samples = np.nanmean(difference[draws], axis=1)
    return float(np.nanmean(difference)), *np.quantile(samples, [.025, .975]).tolist()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
