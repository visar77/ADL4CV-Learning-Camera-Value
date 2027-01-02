"""Workstation step: the features of coverage.pt for the redundant views -> redundant-coverage.pt.

Hull and depth features come from redundant-tokens.pt, which ran the code of coverage.py on the redundant views. The
six texture statistics of the context are recomputed from the images and checked against coverage.pt. The two statistics
of the surface the candidate sees need DA3 depth, which was not kept. A redundant view repeats a context camera, so
they are approximated by the foreground average of that context image.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from baselines.coverage import FORMAT, PATCH, RESOLUTION, load_coverage
from baselines.data import DATA, load_labelled
from lvsm_features import feature_identity
from src.data.records import context_key
from src.features.texture import CONTEXT_COLUMNS, texture_maps
from src.models.backbones.images import load_colors
from src.utils.file_io import atomic_save, image_hashes


def texture(views, context):
    """[redundant views, 8] texture features of one context. views: context view that each redundant view repeats."""
    colors, masks = load_colors(context, RESOLUTION)
    statistics, energy = texture_maps(colors, masks, PATCH)
    side = RESOLUTION // PATCH
    share = masks.reshape(len(masks), side, PATCH, side, PATCH).sum((2, 4)).reshape(len(masks), -1)
    energy = energy.reshape(2, len(masks), -1)
    return np.stack([np.concatenate((statistics, energy[:, v] @ (share[v] / max(share[v].sum(), 1)))) for v in views])


def main():
    samples, _, candidates, _ = load_labelled()
    count = sum(map(len, candidates.values()))
    redundant = samples[count:]
    contexts, sibling = defaultdict(list), {}
    for j, s in enumerate(redundant):
        contexts[context_key(s)].append(j)
    for s in samples[:count]:
        sibling.setdefault(context_key(s), s)
    views, paths = [], []
    for rows in contexts.values():
        poses = np.array(redundant[rows[0]].context_poses)
        distance = np.array([np.abs(poses - np.array(redundant[j].candidate_pose)).max(1) for j in rows])
        if (distance.min(1) > 1e-5).any():
            raise ValueError("A redundant view repeats no context camera.")
        views.append(distance.argmin(1).tolist())
        paths.append(redundant[rows[0]].image_paths)
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(texture, views, paths, chunksize=16))
    block = torch.empty(len(redundant), parts[0].shape[1])
    for rows, part in zip(contexts.values(), parts):
        block[rows] = torch.from_numpy(part).float()
    known = load_coverage([sibling[k] for k in contexts])["texture"][:, :len(CONTEXT_COLUMNS)]
    off = (block[[rows[0] for rows in contexts.values()], :len(CONTEXT_COLUMNS)] - known).abs().max()
    print(f"{len(contexts)} contexts, largest difference of a context statistic from coverage.pt: {off:.1e}")
    if off > 1e-4:
        raise ValueError("The texture statistics do not reproduce coverage.pt.")
    tokens = torch.load(DATA / "redundant-tokens.pt", weights_only=True)
    place, hashes = {k: j for j, k in enumerate(tokens["keys"])}, image_hashes(redundant)
    keys = [feature_identity(s, hashes) for s in redundant]
    at = [place[k] for k in keys]
    atomic_save(dict(format=FORMAT, keys=keys, texture=block, hull=tokens["hull"][at].float(),
                     geometry=tokens["geometry"][at].float()), DATA / "redundant-coverage.pt")
    print(f"{DATA / 'redundant-coverage.pt'}: {len(keys)} redundant views")


if __name__ == "__main__":
    main()
