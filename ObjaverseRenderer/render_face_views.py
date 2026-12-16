"""Render the six cube-face supplementary test views for a run's existing corpus.

Each object's saved ``rendered_scene.blend`` is reopened, so lights, materials,
normalization and Cycles settings are the corpus's own. Without it, the scene
is rebuilt from the GLB with the light energies recorded in metadata.json.
Every object also re-renders stored corner test view 000. Its pixels must
match the stored PNG (``--min-parity-psnr``), otherwise the object is marked
failed and gets no face views. Existing corpus files are never modified.
"""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import face_views
from face_views import (
    FACE_MANIFEST, FACE_RECEIPT, FACE_RECEIPT_VERSION, FACE_SPLIT, MIN_PARITY_PSNR, PARITY_VIEW,
    face_manifest, faces_complete, file_sha256, matrix_difference, planned_cameras, write_json_atomic,
)
from sampling import FACE_VIEW_LABELS


ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "face_views_blender.py"
STAGING = f".{FACE_SPLIT}.staging"


def image_psnr(a, b):
    """PSNR over all RGBA channels of two 8-bit PNGs, plus the largest pixel difference."""
    import numpy as np
    from PIL import Image

    first = np.asarray(Image.open(a).convert("RGBA"), dtype=np.float64)
    second = np.asarray(Image.open(b).convert("RGBA"), dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError(f"Image sizes differ: {first.shape} vs {second.shape}")
    mse = float(np.mean((first - second) ** 2))
    psnr = math.inf if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
    return psnr, int(np.max(np.abs(first - second)))


def image_size(path):
    from PIL import Image

    with Image.open(path) as image:
        return list(image.size)


def plan_job(object_dir, objects_root, device):
    """Describe one object's render job, or raise ValueError if it can't be rendered faithfully."""
    test_manifest = json.loads((object_dir / "global_transforms/transforms_test.json").read_text(encoding="utf-8"))
    metadata_path = object_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    plan = planned_cameras(test_manifest)
    parity_image = object_dir / f"{test_manifest['frames'][PARITY_VIEW]['file_path']}.png"
    if not parity_image.is_file():
        raise ValueError(f"Missing stored test image {parity_image}")

    blend = object_dir / "rendered_scene.blend"
    glb = None
    if not blend.is_file():
        candidates = [objects_root / f"{object_dir.name}.glb"]
        if metadata.get("glb_path"):
            candidates.insert(0, (object_dir / metadata["glb_path"]).resolve())
        glb = next((path for path in candidates if path.is_file()), None)
        if glb is None:
            raise ValueError("Neither rendered_scene.blend nor the source GLB is available")
        if not metadata.get("light_energies"):
            raise ValueError("metadata.json records no light energies for a GLB rebuild")
    if device == "recorded":
        device = metadata.get("render_device", "gpu")
    if device not in ("cpu", "gpu"):
        raise ValueError(f"Unknown render device {device!r}")
    angle = test_manifest["camera_angle_x"]
    return {
        "object_dir": str(object_dir),
        "source": "blend" if glb is None else "glb",
        "blend_path": str(blend) if glb is None else None,
        "glb_path": str(glb) if glb is not None else None,
        "normalization": metadata.get("scene_normalization"),
        "light_energies": metadata.get("light_energies"),
        "camera_angle_x": angle,
        "camera_distance_scale": plan["distance"] * math.sin(angle / 2.0),
        "image_size": image_size(parity_image),
        "device": device,
        "parity_image": str(parity_image),
        "center": plan["center"],
        "distance": plan["distance"],
        "cameras": {
            "parity": plan["parity"],
            **{f"{index:03d}": matrix for index, matrix in enumerate(plan["faces"])},
        },
        "output_dir": str(object_dir / "images" / STAGING),
    }


def finalize(job, min_parity_psnr):
    """Validate one job's staged renders and commit them, or record why not."""
    object_dir = Path(job["object_dir"])
    staging = Path(job["output_dir"])
    receipt = {
        "version": FACE_RECEIPT_VERSION,
        "directions": list(FACE_VIEW_LABELS),
        "source": job["source"],
        "device": job["device"],
        "center": job["center"],
        "distance": job["distance"],
    }
    try:
        if (staging / "error.txt").is_file():
            raise RuntimeError("Blender failed: " + (staging / "error.txt").read_text(encoding="utf-8")[-2000:])
        frames_path = staging / "frames.json"
        if not frames_path.is_file():
            raise RuntimeError("Blender exited without writing this object's renders")
        rendered = json.loads(frames_path.read_text(encoding="utf-8"))
        receipt.update(blender_version=rendered.get("blender_version"),
                       cycles_device=rendered.get("cycles_device"), cycles_seed=rendered.get("cycles_seed"))
        matrices = rendered["matrices"]
        drift = max(matrix_difference(matrices[name], matrix) for name, matrix in job["cameras"].items())
        if drift > face_views.MATRIX_TOLERANCE * max(1.0, job["distance"]):
            raise RuntimeError(f"Blender camera differs from the planned matrix by {drift:.3g}")
        psnr, max_difference = image_psnr(staging / "parity.png", job["parity_image"])
        receipt["parity"] = {
            "view": f"{PARITY_VIEW:03d}",
            "psnr_rgba": psnr if math.isfinite(psnr) else None,
            "identical": max_difference == 0,
            "max_abs_difference": max_difference,
            "minimum_psnr": min_parity_psnr,
        }
        if psnr < min_parity_psnr:
            raise RuntimeError(f"Parity re-render of test view {PARITY_VIEW:03d} reached only {psnr:.2f} dB")
        names = [f"{index:03d}" for index in range(len(FACE_VIEW_LABELS))]
        for name in names:
            if not (staging / f"{name}.png").is_file():
                raise RuntimeError(f"Missing render {name}.png")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        receipt.update(status="failed", error=str(error))
        write_json_atomic(object_dir / FACE_RECEIPT, receipt)
        shutil.rmtree(staging, ignore_errors=True)
        return False

    target = object_dir / "images" / FACE_SPLIT
    commit = Path(tempfile.mkdtemp(prefix=f".{FACE_SPLIT}.", dir=object_dir / "images"))
    for name in names:
        os.replace(staging / f"{name}.png", commit / f"{name}.png")
    if target.exists():
        shutil.rmtree(target)
    os.replace(commit, target)
    shutil.rmtree(staging, ignore_errors=True)
    manifest = face_manifest(json.loads(
        (object_dir / "global_transforms/transforms_test.json").read_text(encoding="utf-8")
    )["camera_angle_x"], [matrices[name] for name in names])
    write_json_atomic(object_dir / FACE_MANIFEST, manifest)
    receipt.update(status="complete", manifest_sha256=file_sha256(object_dir / FACE_MANIFEST),
                   face_sha256=face_views.face_fingerprint(object_dir))
    # The receipt is the completion marker, so it is written last.
    write_json_atomic(object_dir / FACE_RECEIPT, receipt)
    return True


def run_blender(blender, jobs, threads, scratch):
    jobs_path = Path(scratch) / "jobs.json"
    jobs_path.write_text(json.dumps(jobs), encoding="utf-8")
    command = [blender, "--background", "--factory-startup", "--python-exit-code", "1"]
    if threads:
        command += ["--threads", str(threads)]
    command += ["--python", str(WORKER), "--", "--jobs", str(jobs_path)]
    print("Running:", " ".join(command), flush=True)
    # Per-object failures are written as error.txt; a crash leaves later objects without frames.json.
    return subprocess.run(command).returncode


def pending_objects(views_root, redo, object_ids=None):
    for directory in sorted(views_root.iterdir()):
        if not directory.is_dir() or (object_ids and directory.name not in object_ids):
            continue
        if not (directory / "global_transforms/transforms_test.json").is_file():
            continue
        if redo or not faces_complete(directory.resolve()):
            yield directory


def main(argv=None, blender_runner=run_blender):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--views-root", type=Path, help="Default: <run-root>/views")
    parser.add_argument("--objects-root", type=Path, help="GLBs for scenes without a .blend. Default: <run-root>/objects")
    parser.add_argument("--blender", default=shutil.which("blender"))
    parser.add_argument("--device", choices=("recorded", "cpu", "gpu"), default="recorded",
                        help="Cycles device. Default: the corpus's recorded render device.")
    parser.add_argument("--threads", type=int, help="CPU render threads (Blender --threads).")
    parser.add_argument("--batch-size", type=int, default=20, help="Objects per Blender process.")
    parser.add_argument("--min-parity-psnr", type=float, default=MIN_PARITY_PSNR)
    parser.add_argument("--object-id", action="append", help="Limit to these objects (repeatable).")
    parser.add_argument("--limit", type=int, help="Render at most this many objects.")
    parser.add_argument("--redo", action="store_true", help="Re-render objects that already have face views.")
    parser.add_argument("--no-lock", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.blender:
        parser.error("Blender not found; put it on PATH or pass --blender.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run_root = args.run_root.expanduser().resolve()
    views_root = (args.views_root or run_root / "views").expanduser().resolve()
    objects_root = (args.objects_root or run_root / "objects").expanduser().resolve()

    from sync_reconstruction import exclusive_lock, run_lock

    rendered = failed = locked = 0
    with run_lock(run_root) if not args.no_lock else ExitStack():
        pending = list(pending_objects(views_root, args.redo, set(args.object_id or ())))
        if args.limit is not None:
            pending = pending[:args.limit]
        print(f"{views_root}: {len(pending)} objects need face views", flush=True)
        for start in range(0, len(pending), args.batch_size):
            with ExitStack() as locks, tempfile.TemporaryDirectory() as scratch:
                jobs = []
                for directory in pending[start:start + args.batch_size]:
                    directory = directory.resolve()
                    try:
                        # Views may be shared with other run roots through links.
                        locks.enter_context(exclusive_lock(directory / ".face_views.lock"))
                    except RuntimeError as error:
                        print(f"Skipping {directory.name}: {error}", flush=True)
                        locked += 1
                        continue
                    try:
                        job = plan_job(directory, objects_root, args.device)
                    except (OSError, ValueError, KeyError) as error:
                        print(f"Cannot plan {directory.name}: {error}", flush=True)
                        write_json_atomic(directory / FACE_RECEIPT, {
                            "version": FACE_RECEIPT_VERSION, "status": "failed", "error": str(error),
                        })
                        failed += 1
                        continue
                    shutil.rmtree(job["output_dir"], ignore_errors=True)
                    jobs.append(job)
                if not jobs:
                    continue
                code = blender_runner(args.blender, jobs, args.threads, scratch)
                if code:
                    print(f"Blender exited with status {code}", flush=True)
                for job in jobs:
                    ok = finalize(job, args.min_parity_psnr)
                    rendered += ok
                    failed += not ok
                    receipt = json.loads((Path(job["object_dir"]) / FACE_RECEIPT).read_text(encoding="utf-8"))
                    parity = receipt.get("parity", {})
                    print(f"{Path(job['object_dir']).name}: {receipt['status']} "
                          f"(source {job['source']}, parity {parity.get('psnr_rgba')} dB, "
                          f"max diff {parity.get('max_abs_difference')})"
                          + (f": {receipt['error'][:300]}" if not ok else ""), flush=True)
    print(f"Face views: {rendered} rendered, {failed} failed, {locked} locked elsewhere.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
