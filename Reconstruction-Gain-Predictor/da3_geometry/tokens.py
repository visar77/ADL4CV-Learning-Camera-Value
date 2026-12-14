"""Cache frozen DA3-LARGE-1.1 token readouts, geometry and visual-hull features per scored action.

One pose-conditioned DA3 forward per context. Per candidate camera it stores:
  visible   [layers, 1024]  unit-normalized patch tokens averaged over the candidate cells that
                            the context surfaces (DA3 depth + known cameras) project into
  geometry  [20]            the existing projected-depth descriptor (quadrant coverage/confidence)
  hull      [10]            silhouette visual-hull visibility features (hull.py)
  texture   [8]             foreground image texture of the context (6) and of the seen surfaces
                            projected into the candidate (2), from texture.py; optional in cv_tokens
and per context the foreground mean of the unit-normalized patch tokens [layers, 1024].
The candidate image is never read. The frozen G/H test cohorts are skipped.
"""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch

from lvsm_features import context_identity, feature_identity
from src.data.records import digest, sample_key
from src.data.splits import load_actions
from src.utils.file_io import atomic_save, file_sha256, image_hashes
from .backbone import Extractor, SOURCE_REV, WEIGHTS, WEIGHTS_SHA
from .extract import smoke_samples
from .geometry import COLUMNS, cameras, descriptor, surface_clouds
from .hull import HULL_COLUMNS, ContextHull
from .texture import TEXTURE_COLUMNS, texture_maps, visible_texture

FORMAT = "fastgs_da3_tokens_v1"
TEST_SWEEPS = ("fastgs-new100-g-20261208", "fastgs-new100-h-20261208")
LAYERS = (15, 23)
CHANNELS = 1024
PATCH = 14
PROJECTION_GRID = 32
DESCRIPTOR_GRID = 64
STRIDE = 2
DEPTH_TOLERANCE = .02


def frozen_objects(dataset, sweeps=TEST_SWEEPS):
    """Objects whose raw manifest image paths name an excluded sweep (read before any path rebasing)."""
    frozen = set()
    with open(dataset) as lines:
        for line in lines:
            record = json.loads(line)
            if any(sweep in path for sweep in sweeps for path in record["context_image_paths"]):
                frozen.add(record["scene_id"])
    return frozen


def projected_weights(clouds, source_poses, source_intrinsics, query_pose, query_intrinsics, side):
    """Patch weights: one frontmost sample per source and candidate cell, cells weighted equally."""
    cell_ids, patch_ids, depths = [], [], []
    qfx, qfy, qcx, qcy = query_intrinsics
    for view, ((points, normals, _), pose, (fx, fy, cx, cy)) in enumerate(
            zip(clouds, source_poses, source_intrinsics)):
        relative = points - query_pose[:3, 3]
        camera = relative @ query_pose[:3, :3]
        front = (camera[:, 2] > 1e-6) & ((relative * normals).sum(1) < 0)
        x, y, z = camera[front].T
        u, v = qfx * x / z + qcx, qfy * y / z + qcy
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        cell = (v[inside] * PROJECTION_GRID).astype(int) * PROJECTION_GRID + (u[inside] * PROJECTION_GRID).astype(int)
        z = z[inside]
        order = np.lexsort((z, cell))
        unique, first = np.unique(cell[order], return_index=True)
        picked = order[first]
        source = (points[front][inside][picked] - pose[:3, 3]) @ pose[:3, :3]
        sx, sy, sz = source.T
        px = np.clip(np.floor((fx * sx / sz + cx) * side).astype(int), 0, side - 1)
        py = np.clip(np.floor((fy * sy / sz + cy) * side).astype(int), 0, side - 1)
        cell_ids.append(unique)
        patch_ids.append(view * side * side + py * side + px)
        depths.append(z[picked])
    cell, patch, depth = map(np.concatenate, (cell_ids, patch_ids, depths))
    cells = PROJECTION_GRID * PROJECTION_GRID
    nearest = np.full(cells, np.inf, np.float32)
    np.minimum.at(nearest, cell, depth)
    keep = depth <= nearest[cell] * (1 + DEPTH_TOLERANCE)
    counts = np.bincount(cell[keep], minlength=cells)
    weights = np.bincount(patch[keep], weights=1 / counts[cell[keep]], minlength=len(clouds) * side * side)
    return torch.from_numpy((weights / max(1, np.count_nonzero(counts))).astype(np.float32))


def context_rows(network, candidates, resolution, device):
    """All cached values for one context: {fingerprint: row}, context tokens, timing."""
    first = next(iter(candidates.values()))
    if device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    out = network.run(first, resolution, LAYERS)
    if device == "cuda":
        torch.cuda.synchronize()
    forward = time.perf_counter() - started
    started = time.perf_counter()
    tokens = torch.nn.functional.normalize(out["tokens"], dim=-1)  # [L, V, h, w, C]
    layers, views, side, width, channels = tokens.shape
    if (layers, side, width, channels) != (len(LAYERS), resolution // PATCH, resolution // PATCH, CHANNELS):
        raise ValueError(f"Unexpected DA3 token shape {tuple(tokens.shape)}")
    masks = out["masks"]
    foreground = torch.from_numpy(masks.reshape(views, side, PATCH, side, PATCH).mean((2, 4)) > .5)
    if not foreground.any():
        foreground = torch.ones_like(foreground)
    context_tokens = tokens[:, foreground].mean(1)
    flat = tokens.reshape(layers, views * side * side, channels)
    poses, intrinsics = out["poses"], first.context_intrinsics
    clouds = surface_clouds(out["depth"], out["confidence"], masks, poses, intrinsics, STRIDE)
    texture_context, patch_energy = texture_maps(out["colors"], masks, PATCH)
    quarter = resolution // 4
    hull = ContextHull(masks.reshape(views, quarter, 4, quarter, 4).any((2, 4)), poses, intrinsics)
    rows = {}
    for key, sample in candidates.items():
        query = cameras(sample.candidate_pose, sample.camera_convention)[0]
        weights = projected_weights(clouds, poses, intrinsics, query, sample.candidate_intrinsics, side)
        rows[key] = dict(visible=(weights @ flat).half(),
                         geometry=descriptor(clouds, query, sample.candidate_intrinsics, DESCRIPTOR_GRID,
                                             DEPTH_TOLERANCE),
                         hull=torch.from_numpy(hull.features(query, sample.candidate_intrinsics)),
                         texture=torch.from_numpy(np.concatenate(
                             (texture_context, visible_texture(weights.numpy(), patch_energy)))))
    timing = dict(views=views, forward_seconds=forward, readout_seconds=time.perf_counter() - started,
                  candidates=len(rows))
    return rows, context_tokens.half(), timing


def check_shard(shard, keys):
    rows = shard["rows"]
    shapes = dict(visible=(len(LAYERS), CHANNELS), geometry=(len(COLUMNS),), hull=(len(HULL_COLUMNS),),
                  texture=(len(TEXTURE_COLUMNS),))
    if set(rows) != set(keys) or shard["context"].shape != (len(LAYERS), CHANNELS):
        raise ValueError("DA3 token shard has the wrong keys or context shape.")
    for row in rows.values():
        if any(row[name].shape != shape or not torch.isfinite(row[name].float()).all()
               for name, shape in shapes.items()):
            raise ValueError("DA3 token shard has an invalid row.")


def build(args):
    started = time.monotonic()
    frozen = frozen_objects(args.dataset)
    if not frozen:
        raise ValueError("No G/H objects matched the raw manifest; refusing to run without the test exclusion.")
    samples = [s for s in load_actions(args.dataset, args.views_root) if s.scene_id not in frozen]
    if args.smoke_objects:
        samples = smoke_samples(samples, args.smoke_objects)
    print(f"{len(samples)} development actions; {len(frozen)} G/H objects excluded. Hashing images.", flush=True)
    hashes = image_hashes(samples)
    groups, action_keys = defaultdict(dict), {}
    for s in samples:
        key = feature_identity(s, hashes)
        groups[context_identity(s, hashes)][key] = s
        action_keys[sample_key(s)] = key
    if file_sha256(args.runtime / "model/model.safetensors") != WEIGHTS_SHA:
        raise ValueError(f"{WEIGHTS} checksum mismatch. Run prepare.sh.")
    spec = dict(backbone=WEIGHTS, source_revision=SOURCE_REV, checkpoint_sha256=WEIGHTS_SHA,
                resolution=args.resolution, layers=list(LAYERS), projection_grid=PROJECTION_GRID,
                descriptor_grid=DESCRIPTOR_GRID, stride=STRIDE, depth_tolerance=DEPTH_TOLERANCE,
                geometry_columns=list(COLUMNS), hull_columns=list(HULL_COLUMNS),
                texture_columns=list(TEXTURE_COLUMNS),
                precision="cuda-bf16" if args.device == "cuda" else "cpu-fp32",
                implementation=digest([file_sha256(Path(__file__).with_name(name))
                                       for name in ("tokens.py", "hull.py", "texture.py", "geometry.py",
                                                    "backbone.py")]))
    identity = digest(spec)
    scope = "smoke" if args.smoke_objects else "full"
    selection = digest(sorted(action_keys.items()))
    artifact = args.output / "tokens.pt"
    if artifact.exists():
        existing = torch.load(artifact, map_location="cpu", weights_only=True)
        if (existing["identity"], existing["selection"], existing["scope"]) != (identity, selection, scope):
            raise ValueError(f"{artifact} belongs to another configuration. Choose another output directory.")
        print(f"Verified completed cache for {len(action_keys)} actions at {artifact}")
        return
    network, reused, timings = None, 0, []
    rows, contexts, context_of = {}, [], {}
    for i, (ctx, candidates) in enumerate(groups.items(), 1):
        path = args.output / "shards" / identity / f"{ctx}-{digest(sorted(candidates))}.pt"
        if path.is_file():
            shard = torch.load(path, map_location="cpu", weights_only=True)
            check_shard(shard, candidates)
            reused += 1
        else:
            if network is None:
                network = Extractor(args.runtime, args.device)
            first = next(iter(candidates.values()))
            shard_rows, context_tokens, timing = context_rows(network, candidates, args.resolution, args.device)
            shard = dict(rows=shard_rows, context=context_tokens, timing=timing)
            check_shard(shard, candidates)
            atomic_save(shard, path)
            print(f"[{i}/{len(groups)}] {first.scene_id} / {first.experiment_id}: {timing['views']} views, "
                  f"forward {timing['forward_seconds']:.3f}s, readout {timing['readout_seconds']:.2f}s "
                  f"for {timing['candidates']} candidates", flush=True)
        timings.append(shard["timing"])
        for key, row in shard["rows"].items():
            rows[key] = row
            context_of[key] = len(contexts)
        contexts.append(shard["context"])
    keys = sorted(rows)
    by_views = defaultdict(list)
    for t in timings:
        by_views[t["views"]].append(t["forward_seconds"])
    stats = dict(actions=len(action_keys), unique_features=len(keys), contexts=len(groups), reused_contexts=reused,
                 excluded_test_objects=len(frozen), seconds=round(time.monotonic() - started, 1),
                 forward_seconds_by_views={v: float(np.median(s)) for v, s in sorted(by_views.items())},
                 readout_seconds_per_candidate=float(sum(t["readout_seconds"] for t in timings)
                                                     / max(1, sum(t["candidates"] for t in timings))))
    atomic_save(dict(format=FORMAT, identity=identity, spec=spec, keys=keys,
                     visible=torch.stack([rows[k]["visible"] for k in keys]),
                     geometry=torch.stack([rows[k]["geometry"] for k in keys]),
                     hull=torch.stack([rows[k]["hull"] for k in keys]),
                     texture=torch.stack([rows[k]["texture"] for k in keys]),
                     context_index=torch.tensor([context_of[k] for k in keys]),
                     context_tokens=torch.stack(contexts), action_keys=action_keys,
                     excluded_sweeps=list(TEST_SWEEPS), selection=selection, scope=scope,
                     manifest_sha256=file_sha256(args.dataset), stats=stats), artifact)
    print(json.dumps(stats), flush=True)
    print(f"Portable cache: {artifact}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/fastgs-all/all-psnr.jsonl"))
    parser.add_argument("--views-root", type=Path, help="Rebase image paths to a staged views directory")
    parser.add_argument("--runtime", type=Path, required=True, help="Directory provisioned by prepare.sh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--smoke-objects", type=int, help="One small context per selected development object")
    args = parser.parse_args()
    if args.views_root is None and (args.dataset.parent / "views").is_dir():
        args.views_root = args.dataset.parent / "views"
    if args.resolution < 112 or args.resolution % (4 * PATCH):
        parser.error(f"Use a resolution of at least 112 divisible by {4 * PATCH}.")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA extraction needs a bf16-capable GPU. Use --device cpu for the smoke test.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".tokens.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)


if __name__ == "__main__":
    main()
