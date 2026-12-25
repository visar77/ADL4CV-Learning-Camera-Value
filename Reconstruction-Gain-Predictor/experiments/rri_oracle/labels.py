"""Cluster step: relative reconstruction improvement (RRI) of every action, from the original 3-D models.

RRI = (CD(base) - CD(base + candidate)) / CD(base), VIN-NBV's target. The captures are ideal RGB-D images: exact depth
of the object's triangles in the corpus cameras. The true surface is what the 100 corpus cameras see together, since
no capture can improve hidden interiors. Every object's depth outline is checked against its rendered images.
Two versions are saved. chamfer: surface that a camera sees has distance zero, the limit of infinitely dense captures.
chamfer_sampled: plain point-to-point distances, in which the pixel spacing also counts.
With --clouds, the exact depth of every context is also fused into the point cloud that VIN-NBV projects
(vin_nbv/depth.py), as in the paper's own experiments.
Resumable: one file per object under <output>/objects, merged into <output>/rri-labels.pt.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE), str(HERE.parent / "vin_nbv")]

import numpy as np
from PIL import Image
import torch

import cloud
import depth as vin_depth
import geometry
from src.utils.file_io import atomic_save

CHECKED = 10          # corpus images per object whose outline is compared
MINIMUM_IOU = .95     # reported, not enforced here; oracle.py leaves such objects out
FORMAT = "rri_v1"


def file_name(scene):
    return sha256(scene.encode()).hexdigest()[:24] + ".pt"


def job_for(folder, objects_root, output):
    metadata = json.loads((folder / "metadata.json").read_text())
    blend, glb = folder / "rendered_scene.blend", None
    if not blend.is_file():
        options = [objects_root / f"{folder.name}.glb"]
        if metadata.get("glb_path"):
            options.insert(0, (folder / metadata["glb_path"]).resolve())
        glb = next((p for p in options if p.is_file()), None)
        if glb is None:
            raise FileNotFoundError(f"{folder}: neither rendered_scene.blend nor the GLB exists")
    return dict(blend=str(blend) if glb is None else None, glb=str(glb) if glb else None,
                normalization=metadata.get("scene_normalization"), output=str(output))


def export(blender, jobs, folder):
    path = folder / "jobs.json"
    path.write_text(json.dumps(jobs))
    log = subprocess.run([blender, "--background", "--factory-startup", "--threads", "4", "--python",
                          str(HERE / "export_blender.py"), "--", str(path)], capture_output=True, text=True)
    return log.stdout[-2000:] + log.stderr[-2000:]


def cameras(folder):
    payload = json.loads((folder / "global_transforms/transforms_train.json").read_text())
    frames = {int(Path(f["file_path"]).stem): f["transform_matrix"] for f in payload["frames"]}
    if set(frames) != set(range(len(frames))):
        raise ValueError(f"{folder}: the training cameras are not contiguous")
    poses = torch.tensor([frames[i] for i in range(len(frames))], dtype=torch.float32)
    poses[:, :3, 1:3] *= -1  # Blender to OpenCV
    return poses, .5 / math.tan(payload["camera_angle_x"] / 2)


def alpha(folder, camera):
    with Image.open(folder / "images/train" / f"{camera:03d}.png") as image:
        return np.asarray(image.convert("RGBA"))[..., 3] >= 128


def cloud_spec():
    return dict(source="exact mesh depth", voxels=cloud.VOXELS, extent=cloud.EXTENT, tolerance=cloud.TOLERANCE)


def exact_cloud(depths, poses, focal, device):
    """VIN-NBV's input cloud of one context, from exact instead of estimated depth."""
    depths = torch.stack(depths)
    seen = torch.isfinite(depths)
    out = dict(depth=depths.masked_fill(~seen, 0).cpu().numpy(), masks=seen.cpu().numpy(), poses=poses.cpu().numpy(),
               confidence=np.ones(tuple(depths.shape), np.float32))
    return vin_depth.context_cloud(out, [(focal, focal, .5, .5)] * len(poses), device)


def label(folder, triangles, actions, device, contexts=None):
    """The labels of one object, and with contexts {identity: base cameras} their exact-depth clouds."""
    poses, focal = cameras(folder)
    poses, triangles = poses.to(device), torch.from_numpy(triangles).to(device)
    side = len(alpha(folder, 0))
    points, depths, overlap = [], [], []
    checked = set(np.linspace(0, len(poses) - 1, min(CHECKED, len(poses))).astype(int).tolist())
    for camera, pose in enumerate(poses):
        depth = geometry.depth_map(triangles, pose, focal, side)
        depths.append(depth)
        points.append(geometry.back_project(depth, pose, focal))
        if camera in checked:
            truth = torch.from_numpy(alpha(folder, camera)).to(device)
            seen = torch.isfinite(depth)
            overlap.append(float((seen & truth).sum() / (seen | truth).sum().clamp_min(1)))
    reference = geometry.reference_surface(points)
    used = sorted({c for _, base, candidate in actions for c in (*base, candidate)})
    distances = {c: geometry.nearest(reference, points[c]) for c in used}
    exact = {c: d.masked_fill(geometry.observed(reference, depths[c], poses[c], focal), 0) for c, d in distances.items()}
    pairs = [(base, candidate) for _, base, candidate in actions]
    clouds = {k: exact_cloud([depths[c] for c in base], poses[list(base)], focal, device) for k, base in (contexts or {}).items()}
    return clouds, dict(format=FORMAT, rows=torch.tensor([a[0] for a in actions]), chamfer=geometry.improvements(exact, pairs),
                chamfer_sampled=geometry.improvements(distances, pairs),
                iou=torch.tensor(overlap), triangles=len(triangles), reference=len(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="Folder with the sweep run folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blender", required=True)
    parser.add_argument("--sweeps", nargs="+", default=["all"])
    parser.add_argument("--clouds", type=Path, help="Also write exact-depth clouds for VIN-NBV here")
    parser.add_argument("--vin-inputs", type=Path, help="vin-inputs.pt, needed with --clouds")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8, help="Objects per Blender process")
    parser.add_argument("--limit", type=int, help="Only the first N objects")
    parser.add_argument("--check", action="store_true", help="Only test that every input file exists")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    data = json.loads(args.inputs.read_text())
    wanted = sorted(o for o, e in data["objects"].items() if args.sweeps == ["all"] or e["sweep"] in args.sweeps)[:args.limit]
    if not wanted:
        raise SystemExit("No objects in these sweeps.")
    done, contexts = args.output / "objects", {o: {} for o in wanted}
    if args.clouds:
        vin = torch.load(args.vin_inputs, weights_only=True)
        if vin["identity"] != data["identity"]:
            raise ValueError("vin-inputs.pt and rri-inputs.json belong to different actions.")
        for o in wanted:
            for row, base, _ in data["objects"][o]["actions"]:
                contexts[o][vin["contexts"][vin["context_of"][row]]] = base
    shard = lambda k: args.clouds / "shards" / f"{k}.pt"
    finished = lambda o: (done / file_name(o)).is_file() and all(shard(k).is_file() for k in contexts[o])
    run_folder = {o: args.scratch / {"fastgs-100": "fastgs-100-objects"}.get(s := data["objects"][o]["sweep"], s) for o in wanted}
    folder = {o: run_folder[o] / "views" / o for o in wanted}
    plan, missing = {}, []
    for o in wanted:
        try:
            if not finished(o):
                plan[o] = job_for(folder[o], run_folder[o] / "objects", "")
                cameras(folder[o]), alpha(folder[o], 0)
        except (OSError, ValueError, KeyError) as error:
            missing.append(o)
            plan.pop(o, None)
            print(f"MISSING {o}: {error}", flush=True)
    print(f"{len(wanted)} objects: {len(wanted) - len(plan) - len(missing)} done, {len(plan)} to do "
          f"({sum(p['blend'] is None for p in plan.values())} from the GLB), {len(missing)} with missing files", flush=True)
    if args.check:
        raise SystemExit(bool(missing))
    done.mkdir(parents=True, exist_ok=True)
    if args.clouds:
        (args.clouds / "shards").mkdir(parents=True, exist_ok=True)
        path = args.clouds / "spec.json"
        if path.is_file() and json.loads(path.read_text()) != cloud_spec():
            raise ValueError(f"{args.clouds} holds clouds of another configuration.")
        path.write_text(json.dumps(cloud_spec(), indent=1) + "\n")
    failed, started, count = list(missing), time.monotonic(), 0
    names = list(plan)
    batches = [names[i:i + args.batch] for i in range(0, len(names), args.batch)]
    with tempfile.TemporaryDirectory(dir=args.output) as temporary, ThreadPoolExecutor(args.processes) as pool:
        waiting = deque()

        def submit(k):
            work = Path(temporary) / str(k)
            work.mkdir()
            jobs = [dict(plan[o], output=str(work / f"{i}.npy")) for i, o in enumerate(batches[k])]
            waiting.append((batches[k], jobs, pool.submit(export, args.blender, jobs, work)))
        for k in range(min(args.processes, len(batches))):
            submit(k)
        following = args.processes
        while waiting:
            group, jobs, future = waiting.popleft()
            log = future.result()
            if following < len(batches):
                submit(following)
                following += 1
            for o, job in zip(group, jobs):
                path = Path(job["output"])
                try:
                    if not path.is_file():
                        error = Path(job["output"] + ".error")
                        raise RuntimeError(error.read_text()[-600:] if error.is_file() else f"Blender stopped early: {log[-600:]}")
                    clouds, result = label(folder[o], np.load(path), data["objects"][o]["actions"], args.device, contexts[o])
                    for k, value in clouds.items():
                        atomic_save(value, shard(k))
                    atomic_save(dict(result, scene=o), done / file_name(o))
                    count += 1
                    base, new = result["chamfer"].T
                    print(f"[{count}/{len(plan)}] {time.monotonic() - started:.0f}s {o}: {result['triangles']} triangles, "
                          f"outline IoU min {result['iou'].min():.3f}, RRI mean {float(((base - new) / base.clamp_min(1e-12)).mean()):.3f}", flush=True)
                except Exception as error:
                    failed.append(o)
                    print(f"FAILED {o}: {type(error).__name__}: {error}", flush=True)
                path.unlink(missing_ok=True)
    chamfer, sampled = (torch.full((data["actions"], 2), torch.nan, dtype=torch.float64) for _ in range(2))
    usable = torch.zeros(data["actions"], dtype=torch.bool)  # labelled, and the outline matches the images
    iou, saved = {}, 0
    for o in wanted:
        path = done / file_name(o)
        if path.is_file():
            part = torch.load(path, weights_only=True)
            chamfer[part["rows"]] = part["chamfer"]
            sampled[part["rows"]] = part["chamfer_sampled"]
            iou[o] = part["iou"].tolist()
            usable[part["rows"]] = min(iou[o]) >= MINIMUM_IOU
            saved += 1
    atomic_save(dict(format=FORMAT, identity=data["identity"], chamfer=chamfer, chamfer_sampled=sampled, usable=usable, iou=iou, sweeps=list(args.sweeps)),
                args.output / "rri-labels.pt")
    low = sum(min(v) < MINIMUM_IOU for v in iou.values())
    print(f"{saved}/{len(wanted)} objects in {args.output / 'rri-labels.pt'}; {low} with an outline IoU below {MINIMUM_IOU}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
