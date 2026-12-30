"""Cache frozen DA3-LARGE-1.1 token readouts, geometry and visual-hull features per scored action.

One pose-conditioned DA3 forward per context. Per candidate camera it stores:
  visible   [layers, 1024]  unit-normalized patch tokens averaged over the candidate cells that
                            the context surfaces (DA3 depth + known cameras) project into
  geometry  [20]            the existing projected-depth descriptor (quadrant coverage/confidence)
  hull      [10]            silhouette visual-hull visibility features (hull.py)
  texture   [8]             foreground image texture of the context (6) and of the seen surfaces
                            projected into the candidate (2), from texture.py; optional in loading.py
and per context the foreground mean of the unit-normalized patch tokens [layers, 1024].
Per context view v (v3, same order as the sample's context poses), for the same candidate:
  view_visible [V, layers, 1024]  the view's own share of the readout: its weighted patch-token
                                  mean (zero if it contributes no cell)
  view_share   [V]                its part of the readout weight (sums to 1 over views)
  view_cells   [V]                fraction of the 32x32 candidate grid where it has a kept point
These are ragged in the bundle: rows view_offsets[i]:view_offsets[i + 1] belong to action i.
Per context view, independent of any candidate (so views can be related before the candidate):
  context_view_tokens          [V, layers, 1024]  the view's foreground-mean unit token (all patches
                                                  of the view if it has no foreground)
  context_view_grid            [V, 4, 4, 1024]    last-layer unit tokens foreground-pooled to 4x4
  context_view_grid_foreground [V, 4, 4]          foreground fraction of each grid cell
ragged by context: rows context_view_offsets[j]:context_view_offsets[j + 1] belong to context j
(the context_index of an action). Extras store the same as context_view_*_<name>.
With --extra dinov3,lvsm the same DA3 projection also reads out DINOv3 and LVSM-encoder patch
tokens (src/models/backbones): visible_<name> per action, view_visible_<name> per action and view, and
context_tokens_<name> per context.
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
from src.models.backbones.da3 import Extractor, SOURCE_REV, WEIGHTS, WEIGHTS_SHA
from src.models.backbones.dinov3 import (DINO_LAYERS, DINO_REPO, DINO_RESOLUTION, DINO_REV, DinoV3,
                                          dino_checksum)
from src.models.backbones.images import foreground
from src.models.backbones.lvsm import LVSM_RESOLUTION, LVSMImageTokens
from .depth import COLUMNS, cameras, descriptor, surface_clouds
from .extract import smoke_samples
from .hull import HULL_COLUMNS, ContextHull
from .texture import TEXTURE_COLUMNS, texture_maps, visible_texture

# Cache versions, part of the identity of every shard and of tokens.pt. NOTHING CHECKS THEM AGAINST THE CODE: if a
# change alters any stored value, replace the version by a new string, or old and new features get mixed silently.
# See "Cache versions" in docs/feature_extraction.md for the files each one covers. Moves, renames and comments
# keep them. The two values are the source checksums used until 2026-12-30, so existing caches stay valid.
DA3_VERSION = "a811256b0a2ba4025a34f1cbbc672e7a62e6f7e6591323af2b44efb276372a2b"
EXTRAS_VERSION = "20551d20e11b8aa1aab88511a67558a2bcbc964bc1fe57bb73704b58c914504c"
EXTRAS = ("dinov3", "lvsm")
FORMAT = "fastgs_da3_tokens_v3"  # v2 plus the per-view readouts; readers accept both
COMPATIBLE_FORMATS = ("fastgs_da3_tokens_v2", FORMAT)
LAYERS = (15, 23)
CHANNELS = 1024
EXTRA_SHAPES = {"dinov3": (2, 1024), "lvsm": (1, 768)}
PATCH = 14
PROJECTION_GRID = 32
DESCRIPTOR_GRID = 64
STRIDE = 2
DEPTH_TOLERANCE = .02
VIEW_GRID = 4


def checkpoint_spec(name, runtime=None, lvsm_checkpoint=None):
    if name == "dinov3":
        return dict(repository=DINO_REPO, revision=DINO_REV, checkpoint_sha256=dino_checksum(runtime), layers=list(DINO_LAYERS),
                    resolution=DINO_RESOLUTION)
    return dict(checkpoint_sha256=file_sha256(lvsm_checkpoint), layer="encoder-last-image-tokens",
                resolution=LVSM_RESOLUTION)


def load_extra(name, args):
    if name == "dinov3":
        return DinoV3(args.runtime, args.device)
    return LVSMImageTokens(args.lvsm_checkpoint, args.device)


def frozen_objects(dataset, sweeps):
    """Objects whose raw manifest image paths name an excluded sweep (read before any path rebasing)."""
    frozen = set()
    with open(dataset) as lines:
        for line in lines:
            record = json.loads(line)
            if any(sweep in path for sweep in sweeps for path in record["context_image_paths"]):
                frozen.add(record["scene_id"])
    return frozen


def projected_weights(clouds, source_poses, source_intrinsics, query_pose, query_intrinsics, side,
                      view_cells=False):
    """Patch weights: one frontmost sample per source and candidate cell, cells weighted equally.

    With view_cells, also the fraction of candidate cells in which each source keeps a point."""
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
    weights = torch.from_numpy((weights / max(1, np.count_nonzero(counts))).astype(np.float32))
    if not view_cells:
        return weights
    # Each source keeps at most one point per cell, so kept points per source count its cells.
    fraction = np.bincount(patch[keep] // (side * side), minlength=len(clouds)) / cells
    return weights, torch.from_numpy(fraction.astype(np.float32))


def per_view_readout(weights, tokens):
    """weights [V * P], tokens [layers, V, P, C] -> per-view weighted token means [V, layers, C], shares [V]."""
    layers, views, patches, channels = tokens.shape
    w = weights.view(views, patches)
    share = w.sum(1)
    readout = torch.einsum("vp,lvpc->vlc", w, tokens) / share.clamp_min(1e-12)[:, None, None]
    return readout, share


def per_view_context(tokens, foreground_cells, grid=VIEW_GRID):
    """Candidate-independent encodings of each context view.

    tokens [layers, V, s, s, C], foreground_cells [V, s, s] bool -> foreground-mean token [V, layers, C],
    last-layer tokens foreground-pooled to [V, grid, grid, C] and the cells' foreground fraction [V, grid, grid].
    A view without foreground patches uses all of its patches (its fraction stays zero); empty cells are zero."""
    layers, views, side, _, channels = tokens.shape
    if side % grid:
        raise ValueError(f"Token grid {side} is not divisible by {grid}.")
    fraction = foreground_cells.to(tokens.dtype)
    weight = torch.where((fraction.flatten(1).sum(1) == 0)[:, None, None], torch.ones_like(fraction), fraction)
    mean = torch.einsum("vhw,lvhwc->vlc", weight, tokens) / weight.flatten(1).sum(1)[:, None, None]
    k = side // grid
    cells = weight.reshape(views, grid, k, grid, k)
    pooled = torch.einsum("vakbe,vakbec->vabc", cells, tokens[-1].reshape(views, grid, k, grid, k, channels))
    count = cells.sum((2, 4))
    pooled = pooled / count.clamp_min(1)[..., None]
    return mean, pooled, fraction.reshape(views, grid, k, grid, k).mean((2, 4))


def patch_foreground(masks, side):
    """[V, side, side] bool: patches more than half object, without views.foreground's all-patches fallback."""
    views, size = masks.shape[:2]
    patch = size // side
    return torch.from_numpy(masks.reshape(views, side, patch, side, patch).mean((2, 4)) > .5)


def view_context_shard(tokens, foreground_cells):
    mean, pooled, fraction = per_view_context(tokens, foreground_cells)
    return dict(tokens=mean.half(), grid=pooled.half(), grid_foreground=fraction.float())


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
    cache, cells = {}, {}

    def weights(key, grid):
        if (key, grid) not in cache:
            cache[key, grid], cells[key] = projected_weights(clouds, poses, intrinsics, queries[key],
                                                             candidates[key].candidate_intrinsics, grid,
                                                             view_cells=True)
        return cache[key, grid]

    shared = time.perf_counter() - started
    shards = {}
    if "da3" in need:
        started = time.perf_counter()
        context_tokens = tokens[:, foreground(masks, side)].mean(1)
        flat = tokens.reshape(layers, views * side * side, channels)
        per_view = tokens.reshape(layers, views, side * side, channels)
        texture_context, patch_energy = texture_maps(out["colors"], masks, PATCH)
        quarter = resolution // 4
        hull = ContextHull(masks.reshape(views, quarter, 4, quarter, 4).any((2, 4)), poses, intrinsics)
        rows = {}
        for key, sample in candidates.items():
            w = weights(key, side)
            view_visible, view_share = per_view_readout(w, per_view)
            rows[key] = dict(visible=(w @ flat).half(), view_visible=view_visible.half(), view_share=view_share,
                             view_cells=cells[key],
                             geometry=descriptor(clouds, queries[key], sample.candidate_intrinsics, DESCRIPTOR_GRID,
                                                 DEPTH_TOLERANCE),
                             hull=torch.from_numpy(hull.features(queries[key], sample.candidate_intrinsics)),
                             texture=torch.from_numpy(np.concatenate(
                                 (texture_context, visible_texture(w.numpy(), patch_energy)))))
        shards["da3"] = dict(rows=rows, context=context_tokens.half(),
                             view_context=view_context_shard(tokens, patch_foreground(masks, side)), timing=dict(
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
        per_view = extra_tokens.reshape(layers, views, grid * grid, channels)
        rows = {key: (weights(key, grid) @ flat).half() for key in candidates}
        view_rows = {key: per_view_readout(weights(key, grid), per_view)[0].half() for key in candidates}
        shards[name] = dict(rows=rows, views=view_rows, context=extra_tokens[:, extra_foreground].mean(1).half(),
                            view_context=view_context_shard(extra_tokens, extra_foreground), timing=dict(
            views=views, forward_seconds=extra_forward, candidates=len(rows),
            readout_seconds=time.perf_counter() - started))
    return shards


def check_view_context(name, shard, candidates):
    views = len(next(iter(candidates.values())).context_poses)
    layers, channels = EXTRA_SHAPES.get(name, (len(LAYERS), CHANNELS))
    context = shard["view_context"]
    expected = dict(tokens=(views, layers, channels), grid=(views, VIEW_GRID, VIEW_GRID, channels),
                    grid_foreground=(views, VIEW_GRID, VIEW_GRID))
    if any(context[key].shape != shape or not torch.isfinite(context[key].float()).all()
           for key, shape in expected.items()):
        raise ValueError(f"{name} token shard has an invalid per-view context encoding.")


def check_shard(name, shard, candidates):
    check_view_context(name, shard, candidates)
    rows = shard["rows"]
    if name != "da3":
        shape = EXTRA_SHAPES[name]
        if set(rows) != set(candidates) or set(shard["views"]) != set(candidates) or shard["context"].shape != shape or any(
                row.shape != shape or not torch.isfinite(row.float()).all() for row in rows.values()) or any(
                view.shape != (len(candidates[key].context_poses), *shape) or not torch.isfinite(view.float()).all()
                for key, view in shard["views"].items()):
            raise ValueError(f"{name} token shard is invalid.")
        return
    shapes = dict(visible=(len(LAYERS), CHANNELS), geometry=(len(COLUMNS),), hull=(len(HULL_COLUMNS),),
                  texture=(len(TEXTURE_COLUMNS),))
    if set(rows) != set(candidates) or shard["context"].shape != (len(LAYERS), CHANNELS):
        raise ValueError("DA3 token shard has the wrong keys or context shape.")
    for key, row in rows.items():
        views = len(candidates[key].context_poses)
        expected = dict(shapes, view_visible=(views, len(LAYERS), CHANNELS), view_share=(views,), view_cells=(views,))
        if any(row[name].shape != shape or not torch.isfinite(row[name].float()).all()
               for name, shape in expected.items()):
            raise ValueError("DA3 token shard has an invalid row.")
        if row["view_share"].sum() > 1 + 1e-4 or (row["view_cells"] > 1).any():
            raise ValueError("DA3 token shard has per-view shares or cell fractions above one.")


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
        raise ValueError(f"{WEIGHTS} checksum mismatch. Run cluster/prepare.sh.")
    spec = dict(backbone=WEIGHTS, source_revision=SOURCE_REV, checkpoint_sha256=WEIGHTS_SHA,
                resolution=args.resolution, layers=list(LAYERS), projection_grid=PROJECTION_GRID,
                descriptor_grid=DESCRIPTOR_GRID, stride=STRIDE, depth_tolerance=DEPTH_TOLERANCE,
                geometry_columns=list(COLUMNS), hull_columns=list(HULL_COLUMNS),
                texture_columns=list(TEXTURE_COLUMNS),
                precision="cuda-bf16" if args.device == "cuda" else "cpu-fp32",
                implementation=DA3_VERSION)
    identity = digest(spec)
    # Extra readouts depend on the DA3 projection, so their identities include the DA3 one.
    extra_specs = {name: dict(base=identity, **checkpoint_spec(name, args.runtime, args.lvsm_checkpoint),
                              implementation=EXTRAS_VERSION)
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
    rows, view_rows, contexts, context_of = defaultdict(dict), defaultdict(dict), defaultdict(list), {}
    view_contexts = defaultdict(list)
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
            view_rows[name].update(shard.get("views", {}))
            contexts[name].append(shard["context"])
            view_contexts[name].append(shard["view_context"])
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
                  view_offsets=torch.tensor([0, *np.cumsum([len(da3[k]["view_share"]) for k in keys])]),
                  view_visible=torch.cat([da3[k]["view_visible"] for k in keys]),
                  view_share=torch.cat([da3[k]["view_share"] for k in keys]),
                  view_cells=torch.cat([da3[k]["view_cells"] for k in keys]),
                  excluded_sweeps=list(args.exclude_sweeps), selection=selection, scope=scope,
                  manifest_sha256=file_sha256(args.dataset), stats=stats)
    bundle["context_view_offsets"] = torch.tensor([0, *np.cumsum([len(c["tokens"]) for c in view_contexts["da3"]])])
    for name in ("da3", *args.extra):
        suffix = "" if name == "da3" else f"_{name}"
        for field in ("tokens", "grid", "grid_foreground"):
            bundle[f"context_view_{field}{suffix}"] = torch.cat([c[field] for c in view_contexts[name]])
    for name in args.extra:
        bundle[f"visible_{name}"] = torch.stack([rows[name][k] for k in keys])
        bundle[f"context_tokens_{name}"] = torch.stack(contexts[name])
        bundle[f"view_visible_{name}"] = torch.cat([view_rows[name][k] for k in keys])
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
