"""Cluster step: what the context views already cover of the surface each candidate would see -> coverage.pt.

Per action: 10 visual hull features (src/features/hull.py), 20 features of the context's DA3 depth projected into the
candidate (src/features/depth.py) and 8 image texture statistics (src/features/texture.py), two of them weighted by the
patches the candidate looks at. DA3 sees the context views only. No candidate image is used.
One shard per context, resumable: <output folder>/coverage-shards/<context identity>.pt

  python -m baselines.coverage --dataset all-psnr.jsonl --runtime <DA3 runtime> --output coverage.pt    (GPU)
  python -m baselines.coverage --from-tokens tokens-v3.pt      copy the same features out of a cache of src.features.tokens
"""
import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
import torch

from baselines.data import DATA
from src.features.depth import cameras, descriptor, surface_clouds
from src.features.hull import HULL_COLUMNS, ContextHull
from src.features.texture import TEXTURE_COLUMNS, texture_maps, visible_texture
from lvsm_features import context_identity, feature_identity
from src.data.splits import load_actions
from src.utils.file_io import atomic_save, image_hashes

FORMAT = "gain_coverage_v1"
WIDTHS = {"hull": len(HULL_COLUMNS), "geometry": 20, "texture": len(TEXTURE_COLUMNS)}
RESOLUTION, PATCH, STRIDE = 504, 14, 2
CELLS, TOLERANCE = 32, .02  # candidate grid of the patch weights; depth agreement between views


def patch_weights(clouds, poses, intrinsics, query_pose, query_intrinsics, side):
    """How much each context patch contributes to what the candidate sees.

    Each candidate cell keeps the frontmost point of every view that lies on the nearest surface, and splits a
    weight of one between them. The weights sum to one over the covered cells."""
    cell_ids, patch_ids, depths = [], [], []
    qfx, qfy, qcx, qcy = query_intrinsics
    for view, ((points, normals, _), pose, (fx, fy, cx, cy)) in enumerate(zip(clouds, poses, intrinsics)):
        relative = points - query_pose[:3, 3]
        camera = relative @ query_pose[:3, :3]
        front = (camera[:, 2] > 1e-6) & ((relative * normals).sum(1) < 0)
        x, y, z = camera[front].T
        u, v = qfx * x / z + qcx, qfy * y / z + qcy
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        cell = (v[inside] * CELLS).astype(int) * CELLS + (u[inside] * CELLS).astype(int)
        z = z[inside]
        order = np.lexsort((z, cell))
        unique, first = np.unique(cell[order], return_index=True)
        picked = order[first]
        sx, sy, sz = ((points[front][inside][picked] - pose[:3, 3]) @ pose[:3, :3]).T
        px = np.clip(np.floor((fx * sx / sz + cx) * side).astype(int), 0, side - 1)
        py = np.clip(np.floor((fy * sy / sz + cy) * side).astype(int), 0, side - 1)
        cell_ids.append(unique)
        patch_ids.append(view * side * side + py * side + px)
        depths.append(z[picked])
    cell, patch, depth = map(np.concatenate, (cell_ids, patch_ids, depths))
    nearest = np.full(CELLS * CELLS, np.inf, np.float32)
    np.minimum.at(nearest, cell, depth)
    keep = depth <= nearest[cell] * (1 + TOLERANCE)
    counts = np.bincount(cell[keep], minlength=CELLS * CELLS)
    weights = np.bincount(patch[keep], weights=1 / counts[cell[keep]], minlength=len(clouds) * side * side)
    return (weights / max(1, np.count_nonzero(counts))).astype(np.float32)


def context_features(out, candidates):
    """{key: {"hull", "geometry", "texture"}} for the candidates of one context, from one DA3 forward pass."""
    first = next(iter(candidates.values()))
    masks, poses, intrinsics = out["masks"], out["poses"], first.context_intrinsics
    views, size = masks.shape[:2]
    clouds = surface_clouds(out["depth"], out["confidence"], masks, poses, intrinsics, STRIDE)
    hull = ContextHull(masks.reshape(views, size // 4, 4, size // 4, 4).any((2, 4)), poses, intrinsics)
    texture, energy = texture_maps(out["colors"], masks, PATCH)
    rows = {}
    for key, sample in candidates.items():
        pose, k = cameras(sample.candidate_pose, sample.camera_convention)[0], sample.candidate_intrinsics
        weights = patch_weights(clouds, poses, intrinsics, pose, k, size // PATCH)
        rows[key] = dict(hull=torch.from_numpy(hull.features(pose, k)), geometry=descriptor(clouds, pose, k),
                         texture=torch.from_numpy(np.concatenate((texture, visible_texture(weights, energy)))))
    return rows


def extract(args):
    from src.models.backbones.da3 import WEIGHTS_SHA, Extractor
    from src.utils.file_io import file_sha256
    shards = args.output.parent / "coverage-shards"
    shards.mkdir(parents=True, exist_ok=True)
    samples = load_actions(args.dataset, args.views_root)
    hashes = image_hashes(samples)
    contexts = {}
    for sample in samples:
        contexts.setdefault(context_identity(sample, hashes), {})[feature_identity(sample, hashes)] = sample
    with (shards / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        missing = [c for c in contexts if not (shards / f"{c}.pt").is_file()]
        print(f"{len(contexts) - len(missing)} of {len(contexts)} contexts already cached", flush=True)
        if missing:
            if file_sha256(args.runtime / "model/model.safetensors") != WEIGHTS_SHA:
                raise ValueError("DA3 checksum mismatch. Run cluster/prepare.sh.")
            network, started = Extractor(args.runtime, args.device), time.monotonic()
            for number, c in enumerate(missing, 1):
                first = next(iter(contexts[c].values()))
                atomic_save(context_features(network.run(first, RESOLUTION), contexts[c]), shards / f"{c}.pt")
                if number % 100 == 0 or number == len(missing):
                    print(f"[{number}/{len(missing)}] {time.monotonic() - started:.0f}s", flush=True)
        rows = {}
        for c, candidates in contexts.items():
            shard = torch.load(shards / f"{c}.pt", weights_only=True)
            rows.update({key: shard[key] for key in candidates})
    return dict(keys=list(rows), **{name: torch.stack([row[name] for row in rows.values()]).float() for name in WIDTHS})


def from_tokens(path):
    cache = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if (tuple(cache["spec"]["hull_columns"]), tuple(cache["spec"]["texture_columns"])) != (HULL_COLUMNS, TEXTURE_COLUMNS):
        raise ValueError(f"{path} has other hull or texture features.")
    return dict(keys=list(cache["keys"]), **{name: cache[name].float().clone() for name in WIDTHS})


def load_coverage(samples, path=None):
    """{"hull", "geometry", "texture"} of the actions, matched by image contents and cameras."""
    path = path or DATA / "coverage.pt"
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if cache.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file.")
    place, hashes = {key: j for j, key in enumerate(cache["keys"])}, image_hashes(samples)
    rows = [place.get(feature_identity(s, hashes)) for s in samples]
    if None in rows:
        raise ValueError(f"{path} misses {rows.count(None)} actions (images or cameras differ).")
    return {name: cache[name][rows] for name in WIDTHS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DATA / "view14.jsonl")
    parser.add_argument("--views-root", type=Path, help="Rebase image paths to a staged views directory")
    parser.add_argument("--runtime", type=Path, help="DA3 runtime of geometry/cluster/prepare.sh")
    parser.add_argument("--from-tokens", type=Path, help="Copy from this tokens cache instead of running DA3")
    parser.add_argument("--output", type=Path, default=DATA / "coverage.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (args.runtime is None) == (args.from_tokens is None):
        parser.error("Give either --runtime or --from-tokens.")
    data = from_tokens(args.from_tokens) if args.from_tokens else extract(args)
    for name, width in WIDTHS.items():
        if data[name].shape != (len(data["keys"]), width) or not data[name].isfinite().all():
            raise ValueError(f"Invalid {name} features {tuple(data[name].shape)}.")
    atomic_save(dict(format=FORMAT, **data), args.output)
    print(f"{args.output}: {len(data['keys'])} actions")


if __name__ == "__main__":
    main()
