"""Build a portable DA3 descriptor cache with resumable, per-context shards."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import time

import torch

from lvsm_features import context_identity, feature_identity
from src.data.records import digest, sample_key
from src.data.splits import load_actions
from src.utils.file_io import atomic_save, file_sha256, image_hashes
from src.models.backbones.da3 import Extractor, SOURCE_REV, WEIGHTS, WEIGHTS_SHA
from .depth import COLUMNS, cameras, descriptor

# Cache version, never checked against the code. Change it when depth.py or backbones/da3.py compute something else;
# see "Cache versions" in docs/feature_extraction.md. The value is the source checksum used until 2026-12-30.
VERSION = "7cb12a1390e7da203f38cd666a215728d2db6b28b063b42175de9c00b70c07ba"


def smoke_samples(samples, count):
    """Choose one of the smallest contexts per object to bound the CPU test."""
    contexts = defaultdict(list)
    for s in samples:
        contexts[(len(s.context_poses), s.scene_id, s.experiment_id)].append(s)
    chosen, seen = [], set()
    for (_, scene, _), group in sorted(contexts.items()):
        if scene not in seen:
            chosen.extend(group)
            seen.add(scene)
            if len(seen) == count:
                break
    return chosen


def check_rows(rows, keys):
    if set(rows) != set(keys) or any(row.shape != (len(COLUMNS),) or row.dtype != torch.float32
                                    or not torch.isfinite(row).all() for row in rows.values()):
        raise ValueError("Invalid DA3 shard keys, dimensions or values.")


def build(args):
    started = time.monotonic()
    samples = load_actions(args.dataset, args.views_root)
    if args.smoke_objects:
        samples = smoke_samples(samples, args.smoke_objects)
    manifest_sha = file_sha256(args.dataset)
    print(f"Hashing context images for {len(samples)} actions", flush=True)
    hashes = image_hashes(samples)
    groups = defaultdict(dict)
    keys = {}
    for s in samples:
        key = feature_identity(s, hashes)
        groups[context_identity(s, hashes)][key] = s
        keys[sample_key(s)] = key
    weights = args.runtime / "model/model.safetensors"
    if file_sha256(weights) != WEIGHTS_SHA:
        raise ValueError("DA3 weight checksum mismatch. Run cluster/prepare.sh.")
    spec = dict(backbone=WEIGHTS, source_revision=SOURCE_REV, checkpoint_sha256=WEIGHTS_SHA,
                resolution=args.resolution, grid=args.grid, stride=args.stride, depth_tolerance=.02,
                columns=COLUMNS, precision="cuda-bf16" if args.device == "cuda" else "cpu-fp32",
                implementation=VERSION)
    identity = digest(spec)
    artifact = args.output / "features.pt"
    scope = "smoke" if args.smoke_objects else "full"
    selection = digest(keys)
    if artifact.exists():
        existing = torch.load(artifact, map_location="cpu", weights_only=True)
        if (existing.get("identity"), existing.get("manifest_sha256"), existing.get("selection"),
            existing.get("scope")) != (identity, manifest_sha, selection, scope):
            raise ValueError(f"{artifact} belongs to a different configuration or dataset. Choose another output directory.")
        check_rows(existing["features"], keys.values())
        print(f"Verified completed cache for {len(keys)} actions at {artifact}")
        return
    network = None
    features = {}
    reused = 0
    for i, (ctx, candidates) in enumerate(groups.items(), 1):
        shard = args.output / "shards" / identity / f"{ctx}-{digest(sorted(candidates))}.pt"
        if shard.is_file():
            rows = torch.load(shard, map_location="cpu", weights_only=True)
            check_rows(rows, candidates)
            reused += 1
        else:
            if network is None:
                network = Extractor(args.runtime, args.device)
            first = next(iter(candidates.values()))
            print(f"[{i}/{len(groups)}] {first.scene_id} / {first.experiment_id} ({len(first.image_paths)} views)",
                  flush=True)
            cloud = network.context(first, args.resolution, args.stride)
            rows = {}
            for key, s in candidates.items():
                query = cameras(s.candidate_pose, s.camera_convention)[0]
                rows[key] = descriptor(cloud, query, s.candidate_intrinsics, args.grid, spec["depth_tolerance"])
            check_rows(rows, candidates)
            atomic_save(rows, shard)
        features.update(rows)
    check_rows(features, keys.values())
    stats = dict(actions=len(keys), unique_features=len(features), contexts=len(groups),
                 reused_contexts=reused, seconds=round(time.monotonic() - started, 2))
    atomic_save(dict(format="fastgs_da3_geometry_v1", identity=identity, spec=spec, features=features,
                     action_keys=keys, selection=selection, scope=scope, manifest_sha256=manifest_sha,
                     stats=stats), artifact)
    print(json.dumps(stats), flush=True)
    print(f"Portable cache: {artifact}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Defaults to data/fastgs-all/all-psnr.jsonl")
    parser.add_argument("--views-root", type=Path, help="Rebase image paths to a staged views directory")
    parser.add_argument("--runtime", type=Path, required=True, help="Directory provisioned by prepare.sh")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--stride", type=int, default=4, help="Source depth sampling stride")
    parser.add_argument("--grid", type=int, default=64, help="Square candidate z-buffer size")
    parser.add_argument("--smoke-objects", type=int, help="One small context per selected object")
    args = parser.parse_args()
    if args.dataset is None:
        args.dataset = Path("data/fastgs-all/all-psnr.jsonl")
        if args.views_root is None:
            args.views_root = args.dataset.parent / "views"
    if args.resolution < 56 or args.resolution % 14 or not 1 <= args.stride < args.resolution // 2:
        parser.error("Use a resolution >=56 divisible by 14 and a positive stride smaller than half the resolution.")
    if args.grid < 2 or args.grid % 2 or (args.smoke_objects is not None and args.smoke_objects < 1):
        parser.error("Grid size must be positive and even, and smoke object count positive.")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA extraction needs a bf16-capable GPU. Use --device cpu for the smoke test.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)


if __name__ == "__main__":
    main()
