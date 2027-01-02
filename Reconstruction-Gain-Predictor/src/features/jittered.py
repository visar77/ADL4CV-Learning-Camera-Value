"""Cluster step: all frozen features on the true cameras and, for training objects, on jittered cameras.

For every camera variant of a context (src/data/camera_variants.py) the networks run again with the moved cameras: DA3, the
LVSM encoder, the visual hull, the depth projection, the texture readout and the point cloud of VIN-NBV. DINOv3 sees
no camera, so it runs once per context. No label is read. One file per context, resumable:
  <output>/shards/<context>.pt    features of all variants
  <output>/clouds/<context>.pt    point clouds of all variants

  python -m src.features.jittered --runtime <DA3 runtime> --lvsm-checkpoint <weights> --output <folder> [--part 0/4]

With --decode the LVSM decoder also runs for every candidate; only the lvsm and pose_lvsm baselines need its vector.
--workers processes share the GPU, because much of the work is on the CPU. With --part i/n a process takes every n-th context first and then helps with the rest, so several jobs can share one folder.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from baselines.data import DATA, load_labelled
from baselines.vin_nbv.depth import context_cloud, spec as cloud_spec
from lvsm_features import context_identity
from src.data.batches import collate_gain_samples, device_batch
from src.data.camera_variants import CANDIDATE_CAP, CONTEXT_CAP, VARIANTS, CameraVariants
from src.data.fibonacci_jitter import FibonacciJitter
from src.data.records import sample_key
from src.data.splits import load_actions
from src.features import tokens
from src.models.backbones.dinov3 import DINO_LAYERS, DinoV3, dino_checksum
from src.models.backbones.images import foreground, load_colors
from src.models.backbones.lvsm import LVSM_PATCH_SIZE, LVSM_RESOLUTION, LVSMFeatureBackbone
from src.utils.file_io import atomic_save, file_sha256, image_hashes
from src.utils.geometry import to_opencv

VERSION = "jittered-v1"  # change it with any change of a stored value; docs/feature_extraction.md, "Cache versions"
RESOLUTION = 504
DECODE_BATCH = 4


class LastRun:
    """A DA3 extractor that keeps its last output, so that the point cloud needs no second pass."""

    def __init__(self, network):
        self.network = network

    def run(self, *args):
        self.out = self.network.run(*args)
        return self.out


@torch.inference_mode()
def lvsm_features(backbone, images, masks, samples, device, decode=True):
    """Mean foreground token of each context view [V, 768] and, with decode, the vector of each candidate [C, 768]."""
    batch = device_batch(images | poses_of(samples), device)
    encoder, side, views = backbone.encoder, LVSM_RESOLUTION // LVSM_PATCH_SIZE, len(samples[0].context_poses)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        encoded, frame, scale = encoder._encode(batch["images"].float() / 255., batch["context_poses"], batch["mask"],
                                                batch["context_intrinsics"], padded=False)
        context = dict(latents=encoded[:, :encoder.latent_tokens], frame=frame, scale=scale)
        vectors = [backbone.decode_candidates(context, p[None], k[None])[0].float().cpu() for p, k in
                   zip(batch["candidate_pose"].split(DECODE_BATCH), batch["candidate_intrinsics"].split(DECODE_BATCH))] if decode else []
    grid = torch.nn.functional.normalize(encoded[:, encoder.latent_tokens:].float().reshape(1, views, side, side, -1), dim=-1).cpu()
    return tokens.per_view_context(grid, foreground(masks, side))[0][:, -1], torch.cat(vectors) if decode else None


def poses_of(samples):
    """Cameras of one context and its candidates, as collate_cameras lays them out."""
    first = samples[0]
    convert = lambda poses: to_opencv(torch.tensor(poses, dtype=torch.float32).reshape(-1, 4, 4), first.camera_convention)
    return dict(context_poses=convert(first.context_poses).flatten(1)[None], mask=torch.ones(1, len(first.context_poses), dtype=torch.bool),
                context_intrinsics=torch.tensor(first.context_intrinsics, dtype=torch.float32)[None],
                candidate_pose=convert([s.candidate_pose for s in samples]).flatten(1),
                candidate_intrinsics=torch.tensor([s.candidate_intrinsics for s in samples], dtype=torch.float32))


def variant_features(networks, images, masks, samples, device, decode=True):
    """All pose-dependent features of one camera variant, and its point cloud."""
    keys = [str(i) for i in range(len(samples))]
    shard = tokens.context_rows(networks["da3"], {}, dict(zip(keys, samples)), RESOLUTION, device, ("da3",))["da3"]
    tokens.check_shard("da3", shard, dict(zip(keys, samples)))
    cloud = context_cloud(networks["da3"].out, samples[0].context_intrinsics, device)
    view_tokens, vectors = lvsm_features(networks["lvsm"], images, masks, samples, device, decode)
    cameras = poses_of(samples)
    row = dict(context_poses=cameras["context_poses"][0].reshape(-1, 4, 4), candidate_poses=cameras["candidate_pose"].reshape(-1, 4, 4),
               **{f: torch.stack([shard["rows"][k][f] for k in keys]) for f in ("visible", "geometry", "hull", "texture")},
               context=shard["context"][-1], da3_views=shard["view_context"]["tokens"][:, -1], lvsm_views=view_tokens.half())
    if decode:
        row["lvsm"] = vectors.half()
    if any(not torch.isfinite(v.float()).all() for v in row.values()):
        raise ValueError(f"Nonfinite features for {samples[0].scene_id} / {samples[0].experiment_id}")
    return row, cloud


def grouped(samples, hashes):
    """{context identity: its samples}, including candidates below 0 dB, since features do not depend on labels."""
    groups = defaultdict(list)
    for s in samples:
        groups[context_identity(s, hashes)].append(s)
    return groups


def lattice_directions(samples):
    """Backward axes of the 100 lattice cameras, read next to the images of one object."""
    return FibonacciJitter._lattice_poses(samples[0].image_paths[0].parents[3], samples[0].scene_id)[:, :3, 2]


def specification(args):
    return dict(version=VERSION, da3=tokens.DA3_VERSION, extras=tokens.EXTRAS_VERSION, lvsm=file_sha256(args.lvsm_checkpoint),
                dinov3=dino_checksum(args.runtime), cloud=cloud_spec(), resolution=RESOLUTION, variants=args.variants,
                candidate_cap=args.candidate_cap, context_cap=args.context_cap, decode=args.decode, device=args.device)


def retrying(compute, attempts=8):
    """Several processes share the GPU memory. If it runs out for a moment, wait for the others and try again."""
    for attempt in range(attempts):
        try:
            return compute()
        except torch.cuda.OutOfMemoryError:
            if attempt == attempts - 1:
                raise
            print("Out of GPU memory, retrying", flush=True)
        torch.cuda.empty_cache()  # outside the handler, which still holds the failed tensors
        time.sleep(5 * (attempt + 1))


def run_workers(count):
    """Start this command count times, each with its own share. Returns how many failed; the others take over their work."""
    command = [sys.executable, "-u", "-m", "src.features.jittered", *sys.argv[1:], "--workers", "1"]
    processes = [subprocess.Popen([*command, "--part", f"{i}/{count}"]) for i in range(count)]
    return sum(p.wait() != 0 for p in processes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--lvsm-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=VARIANTS, help="Jittered copies of every training context")
    parser.add_argument("--candidate-cap", type=float, default=CANDIDATE_CAP, help="Lattice radii")
    parser.add_argument("--context-cap", type=float, default=CONTEXT_CAP, help="Lattice radii")
    parser.add_argument("--decode", action="store_true", help="Also store the LVSM vector of every candidate")
    parser.add_argument("--workers", type=int, default=1, help="Processes that share the GPU")
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Only this many small contexts (smoke test)")
    args = parser.parse_args()
    part, parts = map(int, args.part.split("/"))
    for name in ("shards", "clouds"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    spec, path = json.dumps(specification(args), indent=1, sort_keys=True), args.output / "spec.json"
    if not path.is_file():
        temporary = path.with_name(f"spec.{os.getpid()}.part")
        temporary.write_text(spec)
        temporary.replace(path)
    if path.read_text() != spec:
        raise SystemExit(f"{args.output} holds features of another configuration. Choose another folder.")
    if args.workers > 1:
        failed = run_workers(args.workers)
        print(f"{args.workers - failed} of {args.workers} processes finished", flush=True)
        return sys.exit(failed == args.workers)  # one that finishes has made sure that nothing is missing

    split = json.loads((DATA / "split.json").read_text())
    held_out = {*split["validation_sweeps"], *split["test_sweeps"]}
    candidates = load_actions(DATA / "view14.jsonl")
    labelled, *_ = load_labelled()
    samples = candidates + [s for s in labelled if s.label_kind == "redundancy_control"]
    print(f"{len(samples)} samples, hashing images", flush=True)
    groups = grouped(samples, image_hashes(samples))
    cameras = CameraVariants(lattice_directions(samples), args.candidate_cap, args.context_cap)
    order = sorted(groups)
    if args.limit:
        order = sorted(order, key=lambda c: (len(groups[c][0].context_poses), c))[:args.limit]
    shard = lambda c: args.output / "shards" / f"{c}.pt"
    mine = [c for i, c in enumerate(order) if i % parts == part]
    others = [c for i, c in enumerate(order) if i % parts != part]
    random.Random(part).shuffle(others)  # so that jobs which help with the same rest rarely pick the same context
    networks, started, done = None, time.monotonic(), 0
    for c in mine + others:
        if shard(c).is_file():
            continue
        if networks is None:
            from src.models.backbones.da3 import WEIGHTS_SHA, Extractor
            if file_sha256(args.runtime / "model/model.safetensors") != WEIGHTS_SHA:
                raise ValueError("DA3 checksum mismatch. Run cluster/prepare.sh.")
            networks = dict(da3=LastRun(Extractor(args.runtime, args.device)), dinov3=DinoV3(args.runtime, args.device),
                            lvsm=LVSMFeatureBackbone(args.lvsm_checkpoint, LVSM_RESOLUTION).to(args.device))
        group = sorted(groups[c], key=sample_key)
        training = split["sweep_by_object"][group[0].scene_id] not in held_out
        images = {"images": collate_gain_samples(group[:1], LVSM_RESOLUTION)["images"]}
        masks = load_colors(group[0].image_paths, LVSM_RESOLUTION)[1]
        grid, mask = retrying(lambda: networks["dinov3"](group[0], DINO_LAYERS))
        rows, clouds = zip(*(retrying(lambda: variant_features(networks, images, masks, cameras.apply(c, group, v), args.device, args.decode))
                             for v in range(1 + args.variants * training)))
        if args.device == "cuda":
            torch.cuda.empty_cache()  # leave room for the other processes
        atomic_save(list(clouds), args.output / "clouds" / f"{c}.pt")
        atomic_save(dict(keys=[sample_key(s) for s in group], dinov3_views=tokens.per_view_context(grid, mask)[0][:, -1].half(),
                         variants=list(rows)), shard(c))  # last, so a finished shard always has its clouds
        done += 1
        if done % 20 == 0 or done == 1:
            left = sum(not shard(x).is_file() for x in order)
            print(f"{done} contexts here, {left} of {len(order)} left, {(time.monotonic() - started) / done:.1f} s each", flush=True)
    print(f"Done: {len(order)} contexts in {args.output}", flush=True)


if __name__ == "__main__":
    main()
