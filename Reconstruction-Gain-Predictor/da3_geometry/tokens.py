"""Cache frozen DA3-LARGE-1.1 token readouts, geometry and visual-hull features per scored action.

One pose-conditioned DA3 forward per context. Per candidate camera it stores:
  visible   [layers, 1024]  unit-normalized patch tokens averaged over the candidate cells that
                            the context surfaces (DA3 depth + known cameras) project into
  geometry  [20]            the existing projected-depth descriptor (quadrant coverage/confidence)
  hull      [10]            silhouette visual-hull visibility features (hull.py)
  texture   [8]             foreground image texture of the context (6) and of the seen surfaces
                            projected into the candidate (2), from texture.py; optional in cv_tokens
and per context the foreground mean of the unit-normalized patch tokens [layers, 1024].
With --extra dinov3,lvsm the same DA3 projection also reads out DINOv3 and LVSM-encoder patch
tokens (views.py): visible_<name> per action and context_tokens_<name> per context.
Each backbone has its own resumable shards; adding an extra later keeps finished DA3 shards.
The candidate image and the labels are never read, so every object is extracted by default
(train, validation and test cohorts alike); --exclude-sweeps can still skip sweeps.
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
from .views import EXTRAS, checkpoint_spec, foreground, load_extra

FORMAT = "fastgs_da3_tokens_v2"
LAYERS = (15, 23)
CHANNELS = 1024
EXTRA_SHAPES = {"dinov3": (2, 1024), "lvsm": (1, 768)}
PATCH = 14
PROJECTION_GRID = 32
DESCRIPTOR_GRID = 64
STRIDE = 2
DEPTH_TOLERANCE = .02


def frozen_objects(dataset, sweeps):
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


def synchronized(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def context_rows(network, extras, candidates, resolution, device, need):
    """Shards for the backbones in `need` ("da3" and/or extras) of one context: {name: shard}."""
    first = next(iter(candidates.values()))
    started = synchronized(device)
    out = network.run(first, resolution, LAYERS)
    forward = synchronized(device) - started
    started = time.perf_counter()
    tokens = torch.nn.functional.normalize(out["tokens"], dim=-1)  # [L, V, h, w, C]
    layers, views, side, width, channels = tokens.shape
    if (layers, side, width, channels) != (len(LAYERS), resolution // PATCH, resolution // PATCH, CHANNELS):
        raise ValueError(f"Unexpected DA3 token shape {tuple(tokens.shape)}")
    masks = out["masks"]
    poses, intrinsics = out["poses"], first.context_intrinsics
    clouds = surface_clouds(out["depth"], out["confidence"], masks, poses, intrinsics, STRIDE)
    queries = {key: cameras(sample.candidate_pose, sample.camera_convention)[0] for key, sample in candidates.items()}
    cache = {}

    def weights(key, grid):
        if (key, grid) not in cache:
            cache[key, grid] = projected_weights(clouds, poses, intrinsics, queries[key],
                                                 candidates[key].candidate_intrinsics, grid)
        return cache[key, grid]

    shared = time.perf_counter() - started
    shards = {}
    if "da3" in need:
        started = time.perf_counter()
        context_tokens = tokens[:, foreground(masks, side)].mean(1)
        flat = tokens.reshape(layers, views * side * side, channels)
        texture_context, patch_energy = texture_maps(out["colors"], masks, PATCH)
        quarter = resolution // 4
        hull = ContextHull(masks.reshape(views, quarter, 4, quarter, 4).any((2, 4)), poses, intrinsics)
        rows = {}
        for key, sample in candidates.items():
            w = weights(key, side)
            rows[key] = dict(visible=(w @ flat).half(),
                             geometry=descriptor(clouds, queries[key], sample.candidate_intrinsics, DESCRIPTOR_GRID,
                                                 DEPTH_TOLERANCE),
                             hull=torch.from_numpy(hull.features(queries[key], sample.candidate_intrinsics)),
                             texture=torch.from_numpy(np.concatenate(
                                 (texture_context, visible_texture(w.numpy(), patch_energy)))))
        shards["da3"] = dict(rows=rows, context=context_tokens.half(), timing=dict(
            views=views, forward_seconds=forward, candidates=len(rows),
            readout_seconds=shared + time.perf_counter() - started))
    for name in EXTRAS:
        if name not in need:
            continue
        started = synchronized(device)
        extra_tokens, extra_foreground = extras[name](first)
        extra_forward = synchronized(device) - started
        started = time.perf_counter()
        layers, _, grid, _, channels = extra_tokens.shape
        flat = extra_tokens.reshape(layers, views * grid * grid, channels)
        rows = {key: (weights(key, grid) @ flat).half() for key in candidates}
        shards[name] = dict(rows=rows, context=extra_tokens[:, extra_foreground].mean(1).half(), timing=dict(
            views=views, forward_seconds=extra_forward, candidates=len(rows),
            readout_seconds=time.perf_counter() - started))
    return shards


def check_shard(name, shard, keys):
    rows = shard["rows"]
    if name != "da3":
        shape = EXTRA_SHAPES[name]
        if set(rows) != set(keys) or shard["context"].shape != shape or any(
                row.shape != shape or not torch.isfinite(row.float()).all() for row in rows.values()):
            raise ValueError(f"{name} token shard is invalid.")
        return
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
    frozen = frozen_objects(args.dataset, args.exclude_sweeps) if args.exclude_sweeps else set()
    if args.exclude_sweeps and not frozen:
        raise ValueError("No objects of the excluded sweeps matched the raw manifest.")
    samples = [s for s in load_actions(args.dataset, args.views_root) if s.scene_id not in frozen]
    if args.smoke_objects:
        samples = smoke_samples(samples, args.smoke_objects)
    print(f"{len(samples)} actions; {len(frozen)} objects of excluded sweeps skipped. Hashing images.", flush=True)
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
    # Extra readouts depend on the DA3 projection, so their identities include the DA3 one.
    extra_specs = {name: dict(base=identity, **checkpoint_spec(name, args.runtime, args.lvsm_checkpoint),
                              implementation=file_sha256(Path(__file__).with_name("views.py")))
                   for name in args.extra}
    identities = {"da3": identity, **{name: digest(extra) for name, extra in extra_specs.items()}}
    full_identity = digest(identities)
    scope = "smoke" if args.smoke_objects else "full"
    selection = digest(sorted(action_keys.items()))
    artifact = args.output / "tokens.pt"
    if artifact.exists():
        existing = torch.load(artifact, map_location="cpu", weights_only=True)
        if (existing["identity"], existing["selection"], existing["scope"]) == (full_identity, selection, scope):
            print(f"Verified completed cache for {len(action_keys)} actions at {artifact}")
            return
        if (existing.get("identities", {}).get("da3"), existing["selection"], existing["scope"]) != (
                identity, selection, scope):
            raise ValueError(f"{artifact} belongs to another configuration. Choose another output directory.")
        print(f"{artifact} has other extra backbones; rebuilding it from the shards.", flush=True)
    network, extras, reused, timings = None, {}, defaultdict(int), defaultdict(list)
    rows, contexts, context_of = defaultdict(dict), defaultdict(list), {}
    for i, (ctx, candidates) in enumerate(groups.items(), 1):
        name_of = f"{ctx}-{digest(sorted(candidates))}.pt"
        paths = {name: args.output / "shards" / identities[name] / name_of for name in identities}
        need = [name for name, path in paths.items() if not path.is_file()]
        computed = {}
        if need:
            if network is None:
                network = Extractor(args.runtime, args.device)
            for name in need:
                if name != "da3" and name not in extras:
                    extras[name] = load_extra(name, args)
            computed = context_rows(network, extras, candidates, args.resolution, args.device, need)
            first = next(iter(candidates.values()))
            print(f"[{i}/{len(groups)}] {first.scene_id} / {first.experiment_id}: "
                  f"{computed[need[0]]['timing']['views']} views; " + ", ".join(
                      f"{name} forward {shard['timing']['forward_seconds']:.3f}s readout "
                      f"{shard['timing']['readout_seconds']:.2f}s" for name, shard in computed.items())
                  + f" for {len(candidates)} candidates", flush=True)
        for name, path in paths.items():
            if name in computed:
                shard = computed[name]
                check_shard(name, shard, candidates)
                atomic_save(shard, path)
            else:
                shard = torch.load(path, map_location="cpu", weights_only=True)
                check_shard(name, shard, candidates)
                reused[name] += 1
            timings[name].append(shard["timing"])
            rows[name].update(shard["rows"])
            contexts[name].append(shard["context"])
        for key in candidates:
            context_of[key] = i - 1
    keys = sorted(rows["da3"])
    stats = dict(actions=len(action_keys), unique_features=len(keys), contexts=len(groups),
                 reused_contexts=dict(reused), excluded_test_objects=len(frozen),
                 seconds=round(time.monotonic() - started, 1))
    for name, items in timings.items():
        by_views = defaultdict(list)
        for t in items:
            by_views[t["views"]].append(t["forward_seconds"])
        prefix = "" if name == "da3" else f"{name}_"
        stats[f"{prefix}forward_seconds_by_views"] = {v: float(np.median(s)) for v, s in sorted(by_views.items())}
        stats[f"{prefix}readout_seconds_per_candidate"] = float(
            sum(t["readout_seconds"] for t in items) / max(1, sum(t["candidates"] for t in items)))
    da3 = rows["da3"]
    bundle = dict(format=FORMAT, identity=full_identity, identities=identities, spec=spec, extra_specs=extra_specs,
                  extras=list(args.extra), keys=keys,
                  visible=torch.stack([da3[k]["visible"] for k in keys]),
                  geometry=torch.stack([da3[k]["geometry"] for k in keys]),
                  hull=torch.stack([da3[k]["hull"] for k in keys]),
                  texture=torch.stack([da3[k]["texture"] for k in keys]),
                  context_index=torch.tensor([context_of[k] for k in keys]),
                  context_tokens=torch.stack(contexts["da3"]), action_keys=action_keys,
                  excluded_sweeps=list(args.exclude_sweeps), selection=selection, scope=scope,
                  manifest_sha256=file_sha256(args.dataset), stats=stats)
    for name in args.extra:
        bundle[f"visible_{name}"] = torch.stack([rows[name][k] for k in keys])
        bundle[f"context_tokens_{name}"] = torch.stack(contexts[name])
    atomic_save(bundle, artifact)
    print(json.dumps(stats), flush=True)
    print(f"Portable cache: {artifact}")


def extra_list(text):
    names = tuple(dict.fromkeys(n for n in text.split(",") if n))
    if any(n not in EXTRAS for n in names):
        raise argparse.ArgumentTypeError(f"Choose extras from {', '.join(EXTRAS)}.")
    return tuple(n for n in EXTRAS if n in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/fastgs-all/all-psnr.jsonl"))
    parser.add_argument("--views-root", type=Path, help="Rebase image paths to a staged views directory")
    parser.add_argument("--runtime", type=Path, required=True, help="Directory provisioned by prepare.sh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--extra", type=extra_list, default=(), help="Comma list of extra backbones: dinov3,lvsm")
    parser.add_argument("--lvsm-checkpoint", type=Path, help="LVSM weights (needed with --extra lvsm)")
    parser.add_argument("--exclude-sweeps", nargs="*", default=(), help="Sweep names whose objects are skipped")
    parser.add_argument("--smoke-objects", type=int, help="One small context per selected development object")
    args = parser.parse_args()
    if args.views_root is None and (args.dataset.parent / "views").is_dir():
        args.views_root = args.dataset.parent / "views"
    if args.resolution < 112 or args.resolution % (4 * PATCH):
        parser.error(f"Use a resolution of at least 112 divisible by {4 * PATCH}.")
    if "lvsm" in args.extra and (args.lvsm_checkpoint is None or not args.lvsm_checkpoint.is_file()):
        parser.error("--extra lvsm needs --lvsm-checkpoint pointing at the LVSM weights.")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA extraction needs a bf16-capable GPU. Use --device cpu for the smoke test.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".tokens.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)


if __name__ == "__main__":
    main()
