"""Oracle input for balanced_tiers.py --experiment candview: what the candidate image itself shows.

The predictor never sees the candidate image. This block gives it the DINOv3 encoding of that image
(candidate_dinov3.py, encoded like every context view), in four parts per action:

  pca         64  the candidate's foreground-mean token (layer 24), projected on the same 64 principal components
                  as the context views' DINOv3 block of the context-first head (fitted on the training views)
  foreground  16  foreground fraction of the candidate's 4x4 cells (how large the object appears)
  similarity   2  cosine of the candidate token with its most similar context view and the mean over the views
  novelty      3  per foreground cell of the candidate, the best cosine with any foreground cell of any context
                  view (4x4 grids, last layer); the mean, the minimum and the lower quartile over the cells

Everything is standardized on the training actions. Missing images raise. The candidate encodings of images that
are also context views elsewhere are checked against the cached context-view encodings.
"""
import json
from pathlib import Path

import numpy as np
import torch

import context_first as cf
import run
from da3_geometry import cv_tokens

PARTS = ("pca", "foreground", "similarity", "novelty")


def camera_of(samples):
    """'<object>\\x1f<camera>' of the image each action's candidate would capture."""
    added = {}
    keys = []
    for sample in samples:
        source = sample.source_results
        if source not in added:
            runs = json.loads((run.DATA / source).read_text())["reconstructions"]
            base = set(runs["base"]["train_lattice_indices"])
            added[source] = {name: set(r["train_lattice_indices"]) - base for name, r in runs.items() if name != "base"}
        new = added[source][sample.candidate_id]
        if len(new) != 1:
            raise ValueError(f"{sample.scene_id}/{sample.experiment_id}/{sample.candidate_id} adds {len(new)} cameras")
        keys.append(f"{sample.scene_id}\x1f{next(iter(new))}")
    return keys


def unit(x):
    return torch.nn.functional.normalize(x.float(), dim=-1)


def build(samples, rows, train_rows, tokens_path, candidates_path):
    """[len(samples), 85] standardized block (zero outside rows) and a dict of checks."""
    cache = torch.load(str(candidates_path), map_location="cpu", weights_only=True)
    index = {k: j for j, k in enumerate(cache["keys"])}
    keys = camera_of([samples[i] for i in rows])
    missing = [k for k in keys if k not in index]
    if missing:
        raise ValueError(f"{len(missing)} candidate images have no encoding, e.g. {missing[0]!r}")
    which = torch.tensor([index[k] for k in keys])
    token = unit(cache["tokens"][which, -1])                    # [n, 1024], layer 24
    cells = unit(cache["grid"][which].flatten(1, 2))            # [n, 16, 1024]
    cells_fg = cache["grid_foreground"][which].flatten(1)       # [n, 16]

    views = cv_tokens.load_view_contexts(tokens_path, samples, rows, names=("dinov3",), grid=True)
    context_of, offsets = views["context_of"], views["offsets"]
    view_tokens = views["dinov3"]["tokens"]                     # [sum V, 1024], layer 24, as in the head
    view_cells, view_fg = views["dinov3"]["grid"], views["dinov3"]["grid_foreground"]

    # The same PCA as context_first.view_inputs: training contexts' views, top 64 components.
    owner = torch.repeat_interleave(torch.arange(len(views["views"])), views["views"])
    training_contexts = torch.zeros(len(views["views"]), dtype=torch.bool)
    training_contexts[context_of[train_rows]] = True
    training = training_contexts[owner]
    x = view_tokens[training].double()
    center = x.mean(0)
    vectors = torch.linalg.eigh((x - center).T @ (x - center))[1][:, -cf.VIEW_PCA:].flip(1)
    pca = ((cache["tokens"][which, -1].double() - center) @ vectors).float()

    # Overlap check: a candidate image that is a context view elsewhere must have the cached encoding.
    image_of_view = {}
    for i in rows:
        c = int(context_of[i])
        for v, path in enumerate(samples[i].context_image_paths):
            image_of_view.setdefault(f"{samples[i].scene_id}\x1f{int(Path(path).stem)}", int(offsets[c]) + v)
    shared = [(j, image_of_view[k]) for j, k in enumerate(cache["keys"]) if k in image_of_view]
    agreement = float(torch.nn.functional.cosine_similarity(
        cache["tokens"][[a for a, _ in shared], -1].float(), view_tokens[[b for _, b in shared]].float()).min())
    if agreement < .98:
        raise ValueError(f"Candidate and cached context-view DINOv3 encodings disagree (min cosine {agreement:.3f})")

    similarity = torch.zeros(len(rows), 2)
    novelty = torch.zeros(len(rows), 3)
    for n, i in enumerate(rows):
        c = int(context_of[i])
        span = slice(int(offsets[c]), int(offsets[c + 1]))
        cos = unit(view_tokens[span]) @ token[n]
        similarity[n] = torch.stack((cos.max(), cos.mean()))
        mine = cells[n][cells_fg[n] > 0]
        theirs = view_cells[span].flatten(0, 1)[view_fg[span].flatten() > 0]
        if len(mine) and len(theirs):
            best = (mine @ unit(theirs).T).max(1).values
            novelty[n] = torch.stack((best.mean(), best.min(), best.quantile(.25)))
    block = torch.cat((pca, cells_fg, similarity, novelty), 1)
    position = {i: n for n, i in enumerate(rows)}
    train = torch.tensor([position[i] for i in train_rows])
    block = (block - block[train].mean(0)) / block[train].std(0, unbiased=False).clamp_min(1e-5)
    out = torch.zeros(len(samples), block.shape[1])
    out[torch.tensor(rows)] = block
    checks = dict(actions=len(rows), images=len(set(keys)), overlap_images=len(shared),
                  overlap_min_cosine=round(agreement, 5), dims=dict(zip(PARTS, (64, 16, 2, 3))),
                  mean_similarity_max=float(similarity[:, 0].mean()), mean_novelty=float(novelty[:, 0].mean()))
    return out, checks


def synthetic(samples, rows, *_):
    """Noise of the right shape, to check the training pipeline before the encodings exist."""
    out = torch.zeros(len(samples), 85)
    out[torch.tensor(rows)] = torch.randn(len(rows), 85, generator=torch.Generator().manual_seed(0))
    return out, dict(synthetic=True)
