"""Reconstruct every remaining lattice pose for a random subset of a sweep's objects.

Like orchestrator.py, but instead of the experiments' few candidate strategies
(blindspot, random, next, redundancy), each experiment gets one candidate for
every lattice pose that is not in its base context: base + that pose, trained
from the experiment's base reconstruction and scored like any other candidate.

Objects are drawn at random (fixed seed) from a source sweep, and each keeps the
3 experiments the sweep assigned to it, with the same base views. All outputs go
to --output-root (views/, reconstructions/, results/, logs/); the source run is
only read. Rerun the same command to resume: finished candidates are skipped.

Every reconstruction is scored on all 14 test views as soon as it is trained:
results.json gets metrics_14view (mean of 8 corner + 6 face views), and the
face renders are saved as 00008.png-00013.png after the 8 corner renders. The
face ground truth is rendered with Blender before an object's training starts.
GLBs that are not in the source run are downloaded to <output-root>/objects.
Set FASTGS_PIPELINED=1 to keep one FastGS worker and score on the CPU meanwhile.

Local run (views copied from a Hub pull):
  python ObjaverseRenderer/sphere_inference_orchestrator.py \\
      --output-root ~/adl4cv/sphere-inference-local \\
      --views-from ~/adl4cv/fastgs-new100-l-20261212/current/views \\
      --count 1 --limit-candidates 3

Cluster job (from the repository root on the login node):
  python ObjaverseRenderer/sphere_inference_orchestrator.py --submit \\
      --output-root /scratch/vc15/$USER/sphere-inference-new100-l \\
      --views-from /scratch/vc15/$USER/fastgs-new100-l-20261212/views
"""

import argparse
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
DEFAULT_SWEEP = "fastgs-new100-l-20261212"
SELECTION_SEED = 78
EXPERIMENT_SEED = 77  # The seed prepare_reconstruction.sh used for experiment assignments.


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path, required=True, help="New folder for all outputs")
    parser.add_argument("--sweep", default=DEFAULT_SWEEP, help="Source sweep in sweeps/ (default: %(default)s)")
    parser.add_argument("--count", type=int, default=10, help="Objects to draw (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=SELECTION_SEED, help="Object selection seed")
    parser.add_argument("--views-from", type=Path,
                        help="Folder with rendered views per object (a Hub pull's views/ or the source run's "
                             "views/); copied into the output root. Objects without views there are rendered.")
    parser.add_argument("--objects-root", type=Path,
                        help="GLBs for objects that must be rendered (default: the source run's objects/)")
    parser.add_argument("--limit-candidates", type=int,
                        help="Per experiment, train at most this many pending poses (for a quick test)")
    parser.add_argument("--corner-views-only", action="store_true",
                        help="Skip the six cube-face views: no Blender or GLBs, but also no metrics_14view")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Print the selection and candidate counts only")
    job = parser.add_argument_group("cluster job")
    job.add_argument("--submit", action="store_true", help="Submit this run as a Slurm job instead of running it")
    job.add_argument("--time", default="06:00:00", help="Job time limit (default: %(default)s)")
    job.add_argument("--partition", default="rtx_5090")
    return parser


def select_objects(all_objects, count, seed):
    # Shuffle the sorted list, so a smaller --count is a prefix of a larger one.
    shuffled = sorted(all_objects)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:count])


def copy_views(source, destination, object_ids):
    for object_id in object_ids:
        target = destination / object_id
        origin = source / object_id
        if target.exists() or not (origin / "global_transforms" / "transforms_train.json").is_file():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination, prefix=".copy-") as pending:
            staged = Path(pending) / object_id
            # Plain copies: pulled files are read-only, and training writes into this folder.
            # Skip only the per-training manifests at the top, never global_transforms/.
            transient = {"transforms_train.json", "transforms_test.json", ".face_views.lock"}
            shutil.copytree(origin, staged, copy_function=shutil.copyfile,
                            ignore=lambda folder, names: transient & set(names) if Path(folder) == origin else set())
            staged.replace(target)
        print(f"Copied views of {object_id} from {origin}", flush=True)


def locate_glbs(orchestrator, object_ids, objects_root, download_root):
    """Return a folder holding every selected GLB, downloading them if objects_root lacks any."""
    if all((objects_root / f"{object_id}.glb").is_file() for object_id in object_ids):
        return objects_root
    from download_gbuffer_objaverse import GLB_BASE_URL, download_file
    from gaussian_initialization import sha256

    assets = {asset["object_id"]: asset
              for asset in orchestrator.load_json(orchestrator.CONFIG["objects_manifest"])["objects"]}
    for object_id in object_ids:
        path = download_root / f"{object_id}.glb"
        if download_file(GLB_BASE_URL + quote(f"glbs/{assets[object_id]['mapped_path']}", safe="/"), path):
            print(f"Downloaded {path}", flush=True)
        if sha256(path) != assets[object_id]["sha256"]:
            raise SystemExit(f"GLB does not match the object manifest: {path}")
    return download_root


def install_14view_scoring(orchestrator, output_root):
    """Render each object's face views before its training and score them with every reconstruction."""
    import fastgs_pipeline
    import score_face_views
    from evaluate_metrics import render_directory
    from face_views import FACE_VIEW_LABELS, faces_complete

    fastgs_dir = Path(orchestrator.TRAINING_CONFIG["fastgs_dir"])
    # FastGS modules resolve relative to their checkout, as in score_face_views.py.
    sys.path[:0] = [str(fastgs_dir), str(ROOT)]
    os.chdir(fastgs_dir)
    renderer = score_face_views.FaceRenderer(fastgs_dir)
    scorer = fastgs_pipeline.CpuScorer(fastgs_dir)
    corner_count = 8

    def face_pngs(record):
        folder = render_directory(Path(record["reconstruction_path"]), "test", record["iterations"])
        return [folder / f"{corner_count + index:05d}.png" for index in range(len(FACE_VIEW_LABELS))]

    def score_faces(path, result, name):
        record = result["reconstructions"][name]
        if record.get("evaluation_status") != "complete" or name not in result.get("metrics", {}):
            return
        pngs = face_pngs(record)

        def render(model_dir, dataset_dir, checkpoint):
            from PIL import Image

            predictions, references = renderer(model_dir, dataset_dir, checkpoint)
            for png, image, truth in zip(pngs, predictions, references, strict=True):
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image.transpose(1, 2, 0)).save(png)
                # Only the serial evaluator writes a gt folder; complete it with the face views.
                gt = png.parent.with_name("gt")
                if gt.is_dir():
                    Image.fromarray(truth.transpose(1, 2, 0)).save(gt / png.name)
            return predictions, references

        for field in score_face_views.FIELDS:
            result.setdefault(field, {})
        view = {**result, "reconstructions": {name: record}}
        score_face_views.score_result(
            view, orchestrator.CONFIG["views_root"] / result["object_id"],
            orchestrator.CONFIG["reconstructions_root"], render, scorer,
            redo=not all(png.is_file() for png in pngs),
        )
        if name not in view.get("metrics_14view", {}):
            raise RuntimeError(f"No 14-view score for {result['object_id']}/{result['experiment_id']}/{name}")
        result["metrics_14view"] = view["metrics_14view"]
        orchestrator.save_json(path, result)
        print(f"{result['experiment_id']} / {name}: 14-view PSNR "
              f"{result['metrics_14view'][name]['averages']['PSNR']:.3f}", flush=True)

    ensure_views = orchestrator.ensure_views

    def ensure_all_views(object_id, *args, **kwargs):
        views = ensure_views(object_id, *args, **kwargs)
        if not faces_complete(views[0]):
            subprocess.run([
                sys.executable, str(ROOT / "render_face_views.py"), "--run-root", str(output_root), "--no-lock",
                "--objects-root", str(orchestrator.CONFIG["objects_root"]), "--object-id", object_id,
            ], check=True)
        return views

    orchestrator.ensure_views = ensure_all_views

    # Serial mode.
    evaluate = orchestrator.evaluate_reconstruction_with_retries

    def evaluate_all_views(path, result, name, args):
        # The serial evaluator scores every PNG in the folder, so it must see only the corner views.
        for png in face_pngs(result["reconstructions"][name]):
            png.unlink(missing_ok=True)
        evaluate(path, result, name, args)
        score_faces(path, result, name)

    orchestrator.evaluate_reconstruction_with_retries = evaluate_all_views

    # Pipelined mode: scores finish in finish_score, or in submit_score when they are reused.
    pipeline = fastgs_pipeline.FastGSPipeline
    submit_score, finish_score = pipeline.submit_score, pipeline.finish_score

    def submit_all_views(self, path, result, name, retry):
        submit_score(self, path, result, name, retry)
        score_faces(path, result, name)

    def finish_all_views(self):
        _, path, result, name, _ = self.pending[0]
        finish_score(self)
        score_faces(path, result, name)

    pipeline.submit_score, pipeline.finish_score = submit_all_views, finish_all_views


def is_complete(record, metrics):
    return (record.get("status") == "complete" and record.get("evaluation_status") == "complete"
            and "averages" in metrics)


def make_planner(orchestrator, limit, assignments, metrics_field="metrics_14view"):
    original = orchestrator.plan_candidates

    def plan_all_poses(object_id, object_dir, global_train, experiments):
        plans = {}
        lattice_size = len(global_train["frames"])
        # Same base views as the sweep; only the candidate list differs.
        for experiment_id, (base, _) in original(object_id, object_dir, global_train, experiments).items():
            if experiment_id not in assignments[object_id]:
                continue
            result_path = orchestrator.CONFIG["results_root"] / object_id / experiment_id / "results.json"
            previous = orchestrator.load_json(result_path) if result_path.is_file() else {}
            records = previous.get("reconstructions", {})
            metrics = previous.get(metrics_field, {})
            jobs, done = [], 0
            for pose in range(lattice_size):
                if pose in base:
                    continue
                candidate_id = f"pose-{pose:03d}"
                if is_complete(records.get(candidate_id, {}), metrics.get(candidate_id, {})):
                    done += 1
                    continue
                jobs.append({"id": candidate_id, "strategy": "pose", "train_indices": [*base, pose],
                             "status": "pending"})
            if limit is not None:
                jobs = jobs[:limit]
            print(f"{object_id} / {experiment_id}: base {len(base)} views, {lattice_size - len(base)} poses, "
                  f"{done} done, {len(jobs)} to run now", flush=True)
            plans[experiment_id] = base, jobs
        return plans

    return plan_all_poses


def prepare_run(orchestrator, args, output_root, source_root):
    config = orchestrator.CONFIG
    assets = orchestrator.load_json(config["objects_manifest"])["objects"]
    all_objects = sorted(asset["object_id"] for asset in assets)
    experiment_ids = [item["id"] for item in orchestrator.load_experiments()]
    objects = select_objects(all_objects, args.count, args.seed)
    assignments = orchestrator.sample_experiments_by_object(
        all_objects, experiment_ids, config["experiments_per_object"], EXPERIMENT_SEED
    )
    manifest = {
        "kind": "sphere_inference",
        "source_sweep": args.sweep,
        "source_run_root": str(source_root),
        "selection_seed": args.seed,
        "objects": objects,
        "experiments": experiment_ids,
        "experiments_by_object": {name: assignments[name] for name in objects},
        "candidates": "every lattice pose outside the base context",
        "normalize_scene": True,
        "bounding_box_init": True,
    }
    manifest_path = output_root / "run_manifest.json"
    if manifest_path.is_file():
        saved = orchestrator.load_json(manifest_path)
        # source_run_root is only informative, and earlier runs recorded the output root there.
        if any(saved.get(key) != value for key, value in manifest.items() if key != "source_run_root"):
            raise SystemExit(f"{output_root} holds a different selection or source. Use another --output-root.")
    elif not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        orchestrator.save_json(manifest_path, manifest)
    return manifest


def submit(args, argv):
    output_root = args.output_root.expanduser().resolve()
    logs = output_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    forwarded = [item for item in argv if item != "--submit"]
    command = shlex.join([str(Path(__file__).resolve()), *forwarded])
    script = f"""#!/usr/bin/env bash
#SBATCH --job-name=sphere-inference
#SBATCH --partition={args.partition}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=59G
#SBATCH --time={args.time}
#SBATCH --output={logs}/%x_%j.out
#SBATCH --error={logs}/%x_%j.err
# CUDA conda hooks read optional variables, so do not use set -u.
set -eo pipefail
scratch_root="${{FASTGS_SCRATCH_ROOT:-/scratch/vc15/${{USER:?}}}}"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adl4cv-learning
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export PATH="$HOME/software/blender-4.5.16-linux-x64:$PATH"
export TORCH_HOME="${{TORCH_HOME:-$scratch_root/.cache/torch}}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="$scratch_root/fastgs-batch-tmp/$SLURM_JOB_ID"
export CUDA_CACHE_PATH="$scratch_root/.cache/nv/ComputeCache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
trap 'rm -rf "$TMPDIR"' EXIT
echo "Sphere inference: job $SLURM_JOB_ID on ${{SLURMD_NODENAME:-unknown}}"
python -B -u {command}
"""
    job = subprocess.run(["sbatch", "--parsable", "--export=ALL"], input=script, text=True,
                         capture_output=True, check=True).stdout.strip().partition(";")[0]
    print(f"Submitted job {job}; logs in {logs}. Resubmit the same command to resume after a timeout.")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.count < 1 or (args.limit_candidates is not None and args.limit_candidates < 0):
        parser.error("--count must be positive and --limit-candidates non-negative")
    if args.submit:
        submit(args, argv)
        return 0
    if not (args.corner_views_only or args.dry_run or shutil.which("blender")):
        parser.error("Blender is not on PATH; it renders the cube-face views (or pass --corner-views-only)")

    # The source sweep supplies the object list, experiments and training settings.
    os.environ["FASTGS_SWEEP"] = args.sweep
    sys.path.insert(0, str(ROOT))
    import orchestrator
    from sync_reconstruction import run_lock

    output_root = args.output_root.expanduser().resolve()
    source_root = orchestrator.CONFIG["run_root"]
    if output_root == source_root or source_root in output_root.parents:
        parser.error("--output-root must be outside the source run")
    objects_root = (args.objects_root or source_root / "objects").expanduser().resolve()
    # Redirect every output of the reused orchestrator to the new root.
    orchestrator.CONFIG.update(
        run_root=output_root, objects_root=objects_root, views_root=output_root / "views",
        reconstructions_root=output_root / "reconstructions", results_root=output_root / "results",
        base_cloud_ply=None,
    )

    manifest = prepare_run(orchestrator, args, output_root, source_root)
    print(f"Source sweep: {args.sweep}\nOutput: {output_root}\nObjects ({len(manifest['objects'])}):")
    for name in manifest["objects"]:
        print(f"  {name}: {', '.join(manifest['experiments_by_object'][name])}")
    if args.dry_run:
        return 0

    with run_lock(output_root):
        if not args.corner_views_only:
            objects_root = locate_glbs(orchestrator, manifest["objects"], objects_root, output_root / "objects")
            orchestrator.CONFIG["objects_root"] = objects_root
        if args.views_from is not None:
            copy_views(args.views_from.expanduser().resolve(), orchestrator.CONFIG["views_root"], manifest["objects"])
        orchestrator.plan_candidates = make_planner(
            orchestrator, args.limit_candidates, manifest["experiments_by_object"],
            "metrics" if args.corner_views_only else "metrics_14view",
        )
        if not args.corner_views_only:
            install_14view_scoring(orchestrator, output_root)
        orchestrator.main(["--use-candidate-base", "--skip-failed-object", "--retries", str(args.retries)],
                          object_ids=manifest["objects"])
    skip_path = output_root / "skipped_objects.json"
    skipped = orchestrator.load_json(skip_path) if skip_path.is_file() else {}
    if skipped:
        print(f"Skipped after failures (see the log; delete their entries in {skip_path} to retry): "
              + ", ".join(sorted(skipped)), flush=True)
        return 1
    print("Sphere inference finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
