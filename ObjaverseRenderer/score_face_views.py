"""Score a run's existing FastGS checkpoints on the six cube-face test views.

Run render_face_views.py first. For every complete reconstruction in
``<run-root>/results/*/*/results.json`` this renders the face cameras from the
saved PLY with the pipelined evaluator's renderer and PSNR/SSIM code. It adds
three fields per reconstruction name and leaves the eight-view ``metrics`` alone:

    face_metrics[name]            = {"averages": {...}, "per_view": {"00000": ...}}
    face_metrics_provenance[name] = {"iteration", "checkpoint_sha256", "face_data_sha256", "scorer"}
    metrics_14view[name]          = {"averages": {...}, "view_counts": {"corner": 8, "face": 6}}

The 14-view averages are recomputed from both stored per-view sets on every run.

Per-view keys follow the face manifest order (+x, -x, +y, -y, +z, -z).
Redundant candidates copy the base scores, as for the eight corner views.
Scores whose provenance still matches are reused, so reruns resume.
"""

import argparse
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import sys
import time

from face_views import (
    FACE_MANIFEST, FACE_SCORER, face_fingerprint, faces_complete, file_sha256, update_combined, write_json_atomic,
)


ROOT = Path(__file__).resolve().parent
FIELDS = ("face_metrics", "face_metrics_provenance")


class FaceRenderer:
    """Render face cameras from a checkpoint exactly as fastgs_worker.HeldOutRenderer renders test views."""

    def __init__(self, fastgs_dir):
        self.fastgs_dir = fastgs_dir
        self.key = None
        self.cameras = None
        self.references = None

    def __call__(self, model_dir, dataset_dir, checkpoint):
        import torch
        from fastgs_worker import model_parameters, quantize_image
        from gaussian_renderer import render_fastgs
        from scene.dataset_readers import readCamerasFromTransforms
        from scene.gaussian_model import GaussianModel
        from utils.camera_utils import cameraList_from_camInfos

        dataset, pipeline = model_parameters(model_dir, dataset_dir)
        key = (str(dataset_dir), dataset.white_background, dataset.resolution, dataset.data_device)
        with torch.no_grad():
            if self.key != key:
                infos = readCamerasFromTransforms(str(dataset_dir), FACE_MANIFEST, dataset.white_background)
                self.cameras = cameraList_from_camInfos(infos, 1.0, dataset)
                self.references = [quantize_image(camera.original_image) for camera in self.cameras]
                self.key = key
            gaussians = GaussianModel(dataset.sh_degree, optimizer_type="default")
            gaussians.load_ply(str(checkpoint))
            background = torch.full((3,), float(dataset.white_background), device="cuda", dtype=torch.float32)
            # FastGS/render.py and the pipelined evaluator use a multiplier of 0.5.
            predictions = [
                quantize_image(render_fastgs(camera, gaussians, pipeline, background, 0.5)["render"])
                for camera in self.cameras
            ]
        return predictions, self.references


def checkpoint_for(record, object_id, experiment_id, name, reconstructions_root):
    """Prefer the run root's layout; fall back to the recorded absolute path."""
    iteration = record.get("iterations")
    if iteration is None:
        return None
    relative = Path("point_cloud") / f"iteration_{iteration}" / "point_cloud.ply"
    candidates = [reconstructions_root / object_id / experiment_id / name / relative]
    if record.get("checkpoint_path"):
        candidates.append(Path(record["checkpoint_path"]))
    if record.get("reconstruction_path"):
        candidates.append(Path(record["reconstruction_path"]) / relative)
    return next((path for path in candidates if path.is_file()), None)


def copy_redundant(result):
    metrics, provenance = (result.setdefault(field, {}) for field in FIELDS)
    for name, record in result.get("reconstructions", {}).items():
        if not (name.startswith("redundancy-") or record.get("status") == "redundant"):
            continue
        if "base" in metrics:
            metrics[name] = copy.deepcopy(metrics["base"])
            provenance[name] = copy.deepcopy(provenance.get("base"))
        else:
            metrics.pop(name, None)
            provenance.pop(name, None)


def score_result(result, dataset_dir, reconstructions_root, render, scorer, redo=False):
    """Add face scores to one result dict. Returns (scored, reused, missing) counts."""
    face_hash = face_fingerprint(dataset_dir)
    metrics, provenance = (result.setdefault(field, {}) for field in FIELDS)
    counts = [0, 0, 0]
    for name, record in result.get("reconstructions", {}).items():
        if name.startswith("redundancy-") or record.get("status") == "redundant":
            continue
        if record.get("status") not in (None, "complete"):
            metrics.pop(name, None)
            provenance.pop(name, None)
            continue
        checkpoint = checkpoint_for(record, result["object_id"], result["experiment_id"], name, reconstructions_root)
        if checkpoint is None:
            print(f"Missing checkpoint: {result['object_id']}/{result['experiment_id']}/{name}", flush=True)
            counts[2] += 1
            continue
        expected = {
            "iteration": record["iterations"],
            "checkpoint_sha256": file_sha256(checkpoint),
            "face_data_sha256": face_hash,
            "scorer": FACE_SCORER,
        }
        if not redo and provenance.get(name) == expected and name in metrics:
            counts[1] += 1
            continue
        predictions, references = render(checkpoint.parents[2], dataset_dir, checkpoint)
        metrics[name] = scorer.score(predictions, references)
        provenance[name] = expected
        counts[0] += 1
    copy_redundant(result)
    update_combined(result)
    return counts


def main(argv=None, render=None, scorer=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--views-root", type=Path, help="Default: <run-root>/views")
    parser.add_argument("--results-root", type=Path, help="Default: <run-root>/results")
    parser.add_argument("--reconstructions-root", type=Path, help="Default: <run-root>/reconstructions")
    parser.add_argument("--fastgs-dir", type=Path, default=ROOT.parent / "FastGS")
    parser.add_argument("--object-id", action="append", help="Limit to these objects (repeatable).")
    parser.add_argument("--redo", action="store_true", help="Rescore even when provenance matches.")
    parser.add_argument("--no-lock", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    run_root = args.run_root.expanduser().resolve()
    views_root = (args.views_root or run_root / "views").expanduser().resolve()
    results_root = (args.results_root or run_root / "results").expanduser().resolve()
    reconstructions_root = (args.reconstructions_root or run_root / "reconstructions").expanduser().resolve()
    fastgs_dir = args.fastgs_dir.expanduser().resolve()

    if render is None:
        # FastGS modules resolve relative to their checkout, like the persistent worker.
        sys.path[:0] = [str(fastgs_dir), str(ROOT)]
        os.chdir(fastgs_dir)
        render = FaceRenderer(fastgs_dir)
    if scorer is None:
        from fastgs_pipeline import CpuScorer

        scorer = CpuScorer(fastgs_dir)

    from sync_reconstruction import run_lock

    totals = [0, 0, 0]
    without_views = set()
    started = time.monotonic()
    with run_lock(run_root) if not args.no_lock else ExitStack():
        paths = sorted(results_root.glob("*/*/results.json"))
        if args.object_id:
            paths = [path for path in paths if path.parent.parent.name in args.object_id]
        for number, path in enumerate(paths, 1):
            result = json.loads(path.read_text(encoding="utf-8"))
            object_id = result["object_id"]
            dataset_dir = (views_root / object_id).resolve()
            if not faces_complete(dataset_dir):
                without_views.add(object_id)
                continue
            counts = score_result(result, dataset_dir, reconstructions_root, render, scorer, args.redo)
            write_json_atomic(path, result)
            totals = [a + b for a, b in zip(totals, counts)]
            print(f"[{number}/{len(paths)}] {object_id}/{result['experiment_id']}: "
                  f"{counts[0]} scored, {counts[1]} reused, {counts[2]} missing checkpoints "
                  f"({time.monotonic() - started:.0f}s)", flush=True)
    print(f"Face scores: {totals[0]} scored, {totals[1]} reused, {totals[2]} missing checkpoints; "
          f"{len(without_views)} objects without face views.", flush=True)
    if without_views:
        print("Objects without face views: " + ", ".join(sorted(without_views)), flush=True)
    return 1 if totals[2] or without_views else 0


if __name__ == "__main__":
    sys.exit(main())
