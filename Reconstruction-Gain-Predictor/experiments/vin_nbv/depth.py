"""Cluster step 1: DA3 depth of every context, fused into the point cloud that VIN-NBV projects.

VIN-NBV back-projects RGB-D captures. Our contexts have no depth sensor, so the depth is DA3's, conditioned on the
known cameras and scaled by them (da3_geometry/backbone.py), as for our own model. The candidate is never an input.
One shard per context, resumable: <output>/shards/<context identity>.pt
"""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import cloud
from da3_geometry.geometry import surface_clouds
from da3_geometry.hull import bounding_radius
from src.utils.file_io import atomic_save

RESOLUTION = 504


def context_cloud(out, intrinsics, device):
    """The packed cloud from one Extractor.run() result."""
    intrinsics = np.asarray(intrinsics, np.float32)
    radius = float(bounding_radius(out["poses"], intrinsics))
    clouds = surface_clouds(out["depth"], out["confidence"], out["masks"], out["poses"], intrinsics, 1)
    points, normals = (torch.from_numpy(np.concatenate([c[k] for c in clouds])).float().to(device) for k in (0, 1))
    points, normals, dropped = cloud.fuse(points, normals, radius)
    if not len(points):
        raise ValueError("The context has no surface points.")
    count = cloud.visibility(points, *(torch.from_numpy(np.asarray(out[k])).to(device) for k in ("depth", "masks", "poses")),
                             torch.from_numpy(intrinsics), radius)
    return dict(cloud.pack(points, normals, count), radius=radius, dropped=float(dropped))


def spec():
    from da3_geometry.backbone import SOURCE_REV, WEIGHTS_SHA
    return dict(source=SOURCE_REV, weights=WEIGHTS_SHA, resolution=RESOLUTION, voxels=cloud.VOXELS,
                extent=cloud.EXTENT, tolerance=cloud.TOLERANCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--inputs", type=Path, required=True, help="vin-inputs.pt of inputs.py")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from da3_geometry.backbone import Extractor, WEIGHTS_SHA
    from lvsm_features import context_identity
    from src.data.splits import load_actions
    from src.utils.file_io import file_sha256, image_hashes

    shards = args.output / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    wanted = torch.load(args.inputs, weights_only=True)["contexts"]
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "spec.json"
        if path.is_file() and json.loads(path.read_text()) != spec():
            raise ValueError(f"{args.output} holds clouds of another configuration.")
        path.write_text(json.dumps(spec(), indent=1) + "\n")
        missing = [c for c in wanted if not (shards / f"{c}.pt").is_file()]
        print(f"{len(wanted) - len(missing)} of {len(wanted)} clouds already cached", flush=True)
        if not missing:
            return
        if file_sha256(args.runtime / "model/model.safetensors") != WEIGHTS_SHA:
            raise ValueError("DA3 checksum mismatch. Run prepare.sh.")
        samples = load_actions(args.dataset, args.views_root)
        hashes = image_hashes(samples)
        found = {context_identity(s, hashes): s for s in samples}
        absent = [c for c in missing if c not in found]
        if absent:
            raise ValueError(f"The manifest misses {len(absent)} contexts (images or cameras differ).")
        network, started, sizes, dropped = Extractor(args.runtime, args.device), time.monotonic(), [], []
        for i, c in enumerate(missing, 1):
            shard = context_cloud(network.run(found[c], RESOLUTION), found[c].context_intrinsics, args.device)
            atomic_save(shard, shards / f"{c}.pt")
            sizes.append(len(shard["points"]))
            dropped.append(shard["dropped"])
            if i % 100 == 0 or i == len(missing):
                print(f"[{i}/{len(missing)}] {time.monotonic() - started:.0f}s, points median {np.median(sizes):.0f} "
                      f"max {max(sizes)}, outliers mean {np.mean(dropped):.2%} max {max(dropped):.2%}", flush=True)


if __name__ == "__main__":
    main()
