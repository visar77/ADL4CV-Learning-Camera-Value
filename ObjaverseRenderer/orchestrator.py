"""Render datasets and train selected FastGS reconstructions."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

from blender_worker import check_output_frame
from bounding_box_initialization import restore_bounding_box_points
from evaluate_metrics import copy_redundancy_metrics
from object_skips import ObjectSkips
from sampling import (
    candidate_configurations,
    fibonacci_lattice,
    select_candidate_indices,
    select_indices,
)
from training_fastgs import CONFIG as TRAINING_CONFIG


ROOT = Path(__file__).resolve().parent
SWEEP = os.environ.get("FASTGS_SWEEP")
if SWEEP and not re.fullmatch(r"[a-z0-9][a-z0-9-]*", SWEEP):
    raise SystemExit("FASTGS_SWEEP must be a sweep name using lowercase letters, digits, and hyphens.")
CONFIG_PATH = ROOT / "sweeps" / f"{SWEEP}.json" if SWEEP else ROOT / "orchestrator_config.json"
RUN_FOLDERS = ("objects", "views", "reconstructions", "results")
TRAINER = ROOT / "training_fastgs.py"
RENDERER = ROOT / "renderer.py"
EVALUATOR = ROOT / "evaluate_metrics.py"
PYTHON = TRAINING_CONFIG["python"]


def resolve_config_path(path, relative_to=ROOT):
    return (relative_to / Path(os.path.expandvars(path)).expanduser()).resolve()


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Orchestrator config must be a JSON object: {CONFIG_PATH}")
    # FASTGS_RUN_ROOT moves a run without editing its config, for example for a local test.
    config["run_root"] = resolve_config_path(os.environ.get("FASTGS_RUN_ROOT") or config.get("run_root", "."))
    for folder in RUN_FOLDERS:
        key = f"{folder}_root"
        config[key] = resolve_config_path(config[key], config["run_root"])
    config["experiments_dir"] = resolve_config_path(config["experiments_dir"])
    if "objects_manifest" in config:
        config["objects_manifest"] = resolve_config_path(config["objects_manifest"])
    if "experiments_per_object" in config:
        count = config["experiments_per_object"]
        if type(count) is not int or count < 1:
            raise ValueError("experiments_per_object must be a positive integer")
    if "lattice_size" in config and (type(config["lattice_size"]) is not int or config["lattice_size"] < 1):
        raise ValueError("lattice_size must be a positive integer")
    if config.get("base_cloud_ply") is not None:
        config["base_cloud_ply"] = resolve_config_path(config["base_cloud_ply"])
    return config


CONFIG = load_config()


def config_snapshot():
    # The resolved data paths include run_root. Store them in the format used
    # by existing run manifests, so the VC18 run can be moved without redoing it.
    snapshot = {key: value for key, value in CONFIG.items() if key != "run_root"}
    for key, value in snapshot.items():
        if isinstance(value, Path):
            if key in ("experiments_dir", "base_cloud_ply", "objects_manifest") and value.is_relative_to(ROOT):
                value = value.relative_to(ROOT)
            snapshot[key] = str(value)
    return snapshot


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-id", "--object_id")
    parser.add_argument("--experiment-id", "--experiment_id")
    parser.add_argument("--candidate-id", "--candidate_id")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--rerender", action="store_true")
    parser.add_argument(
        "--no-normalize-scene",
        dest="normalize_scene",
        action="store_false",
        default=None,
        help="Render in source GLB coordinates for an unprepared legacy corpus.",
    )
    parser.add_argument(
        "--use-candidate-base",
        "--use_candidate_base",
        nargs="?",
        const="base-3k",
        choices=("base-3k",),
        help="Train/use the shared 3k base for candidate reconstructions.",
    )
    parser.add_argument(
        "--do-not-evaluate",
        action="store_true",
        help="Skip automatic evaluation after reconstructions.",
    )
    parser.add_argument("--redo", action="store_true", help="Redo metric evaluation.")
    on_error = parser.add_mutually_exclusive_group()
    on_error.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to other reconstructions after all retries for a job fail.",
    )
    on_error.add_argument(
        "--skip-failed-object",
        action="store_true",
        help="Move to the next object when a reconstruction or evaluation exhausts its retries.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Number of retries after the initial attempt for FastGS/evaluation failures.",
    )
    return parser


def load_experiments(requested_id=None):
    experiments = {}
    for path in sorted(CONFIG["experiments_dir"].glob("*.json")):
        with path.open(encoding="utf-8") as file:
            experiment = json.load(file)
        if not isinstance(experiment, dict) or not isinstance(
            experiment.get("train"), dict
        ):
            raise ValueError(f"Invalid experiment definition: {path}")
        identifier = experiment.setdefault("id", path.stem)
        if (
            not isinstance(identifier, str)
            or not identifier
            or identifier in (".", "..")
            or Path(identifier).name != identifier
        ):
            raise ValueError(f"Invalid experiment ID in {path}: {identifier!r}")
        if identifier in experiments:
            raise ValueError(f"Duplicate experiment ID: {identifier}")
        experiments[identifier] = experiment

    if requested_id is not None:
        if requested_id not in experiments:
            raise ValueError(f"Unknown experiment ID: {requested_id}")
        return [experiments[requested_id]]
    if not experiments:
        raise FileNotFoundError(f"No experiments found in {CONFIG['experiments_dir']}")
    return list(experiments.values())


def discover_objects(requested_id=None):
    if requested_id is not None:
        if not requested_id or Path(requested_id).name != requested_id:
            raise ValueError("Object ID must be a single directory name")
        return [requested_id]
    return sorted(path.stem for path in CONFIG["objects_root"].glob("*.glb"))


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def prepared_render_modes(run_root):
    manifest_path = run_root / "run_manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        return manifest.get("normalize_scene", False), manifest.get("bounding_box_init", False)
    return None, None


def sample_experiments_by_object(objects, experiment_ids, count, seed):
    if not 1 <= count <= len(experiment_ids):
        raise ValueError(f"Cannot choose {count} experiments from {len(experiment_ids)} definitions")
    assignments = {}
    for object_id in objects:
        selected = set(random.Random(f"{seed}:{object_id}").sample(experiment_ids, count))
        assignments[object_id] = [experiment_id for experiment_id in experiment_ids if experiment_id in selected]
    return assignments


def check_experiment_assignments(manifest):
    assignments = manifest.get("experiments_by_object")
    count = CONFIG.get("experiments_per_object")
    if assignments is None and count is None:
        return {}
    if not isinstance(assignments, dict) or assignments.keys() != set(manifest["objects"]):
        raise ValueError("Prepared experiment assignments must cover every prepared object")
    experiments = set(manifest["experiments"])
    for object_id, selected in assignments.items():
        if (
            not isinstance(selected, list)
            or not selected
            or (count is not None and len(selected) != count)
            or any(not isinstance(item, str) or item not in experiments for item in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError(f"Invalid prepared experiment assignment for {object_id}")
    return assignments


def check_prepared_run(extra_objects=()):
    manifest = load_json(CONFIG["run_root"] / "run_manifest.json")
    for filename, expected in manifest["configs"].items():
        path = Path(filename)
        current = config_snapshot() if path.resolve() == CONFIG_PATH else load_json(path)
        if current != expected:
            raise SystemExit(f"Configuration changed since preparation: {filename}")
    extras = set(extra_objects).difference(manifest["objects"])
    if [name for name in discover_objects() if name not in extras] != manifest["objects"]:
        raise SystemExit("Object selection changed since preparation.")
    if [item["id"] for item in load_experiments()] != manifest["experiments"]:
        raise SystemExit("Experiment selection changed since preparation.")
    check_experiment_assignments(manifest)
    return manifest


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def ensure_views(object_id, rerender, normalize_scene=None, bounding_box_init=None, *, cpu_threads=None):
    object_dir = CONFIG["views_root"] / object_id
    # Without a prepared run, require the renderer's default: normalized views with the tight-bounds seed.
    if normalize_scene is None:
        normalize_scene, bounding_box_init = True, True
    check_output_frame(object_dir, normalize_scene, bounding_box_init)
    global_dir = object_dir / "global_transforms"
    train_manifest = global_dir / "transforms_train.json"
    test_manifest = global_dir / "transforms_test.json"
    ready = train_manifest.is_file() and test_manifest.is_file()
    if cpu_threads is not None:
        from sync_reconstruction import collect_views

        if ready and not rerender:
            collect_views(object_dir)
        elif not rerender and (CONFIG["reconstructions_root"] / object_id).exists():
            raise RuntimeError(f"Restore the views for existing reconstructions of {object_id} before resuming.")
    if rerender or not ready:
        glb_path = CONFIG["objects_root"] / f"{object_id}.glb"
        if not glb_path.is_file():
            raise FileNotFoundError(f"GLB not found for {object_id}: {glb_path}")
        command = [
            sys.executable,
            str(RENDERER),
            "--glb-path",
            str(glb_path),
            "--object-id",
            object_id,
            "--output-root",
            str(CONFIG["views_root"]),
        ]
        if normalize_scene is False:
            command.append("--no-normalize-scene")
        elif bounding_box_init is False:
            command.append("--no-bounding-box-init")
        if CONFIG.get("lattice_size") is not None:
            command.extend(["--lattice-size", str(CONFIG["lattice_size"])])
        if cpu_threads is not None:
            command.extend(["--cpu-threads", str(cpu_threads)])
        subprocess.run(command, check=True)
        if cpu_threads is not None:
            collect_views(object_dir)
    if not (train_manifest.is_file() and test_manifest.is_file()):
        raise FileNotFoundError(f"Rendered train/test manifests not found: {global_dir}")
    global_train = load_json(train_manifest)
    expected = CONFIG.get("lattice_size")
    if expected is not None and len(global_train["frames"]) != expected:
        raise ValueError(f"{object_dir} has {len(global_train['frames'])} lattice views, but the config asks for {expected}")
    return object_dir, global_train


@contextmanager
def training_manifests(object_dir, global_train, global_test, indices):
    paths = [object_dir / f"transforms_{split}.json" for split in ("train", "test")]
    previous = {path: path.read_bytes() if path.is_file() else None for path in paths}
    try:
        train = {
            "camera_angle_x": global_train["camera_angle_x"],
            "frames": [dict(global_train["frames"][index]) for index in indices],
        }
        paths[0].write_text(json.dumps(train, indent=2), encoding="utf-8")
        paths[1].write_text(json.dumps(global_test, indent=2), encoding="utf-8")
        yield
    finally:
        for path, content in previous.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)


def checkpoint_path(model_dir, iterations):
    return model_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"


def discard_metrics(result, name):
    names = {name}
    if name == "base":
        names.update(key for key, record in result["reconstructions"].items()
                     if record.get("status") == "redundant")
    for field in ("metrics", "metrics_iterations", "metrics_provenance",
                  "face_metrics", "face_metrics_provenance", "metrics_14view"):
        entries = result.get(field, {})
        for key in names:
            entries.pop(key, None)
    if not result.get("metrics"):
        result.pop("metrics_iteration", None)


def safely_remove_output(path):
    if path.is_symlink():
        raise ValueError(f"Refusing to remove symlink output: {path}")
    path = path.resolve()
    root = CONFIG["reconstructions_root"].resolve()
    if path == root or root not in path.parents:
        raise ValueError(f"Refusing to remove output outside reconstruction root: {path}")
    if path.exists():
        shutil.rmtree(path)


def run_training(object_dir, model_dir, indices, iterations, init_ply, retrain, *, pipeline=None):
    expected = checkpoint_path(model_dir, iterations)
    if expected.is_file() and not retrain:
        return expected
    if init_ply is None:
        restore_bounding_box_points(object_dir)

    if model_dir.exists():
        safely_remove_output(model_dir)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = TemporaryDirectory(prefix=f".{model_dir.name}-", dir=model_dir.parent) if pipeline else nullcontext()
    with staging as directory:
        output = Path(directory) / model_dir.name if directory else model_dir
        output.mkdir()
        arguments = [
            "--source-path", str(object_dir),
            "--model-path", str(output),
            "--iterations", str(iterations),
            "--fastgs-dir", str(TRAINING_CONFIG["fastgs_dir"]),
        ]
        if init_ply is not None:
            arguments.extend(["--init-ply", str(init_ply)])
        with training_manifests(
            object_dir,
            load_json(object_dir / "global_transforms/transforms_train.json"),
            load_json(object_dir / "global_transforms/transforms_test.json"),
            indices,
        ):
            if pipeline is None:
                subprocess.run([PYTHON, str(TRAINER), *arguments], check=True)
            else:
                from fastgs_pipeline import FASTGS_ENV
                from training_fastgs import main as train_fastgs

                train_fastgs(
                    arguments,
                    run_adapter=partial(pipeline.worker.request, "adapt"),
                    subprocess_env=FASTGS_ENV,
                )
        if not checkpoint_path(output, iterations).is_file():
            raise RuntimeError(f"FastGS did not write the expected checkpoint: {expected}")
        if output != model_dir:
            # Keep cfg_args portable after the complete model directory is published.
            config = output / "cfg_args"
            config.write_text(config.read_text().replace(repr(str(output)), repr(str(model_dir))))
            output.replace(model_dir)
    return expected


def run_with_retries(operation, retries, description):
    for attempt in range(retries + 1):
        try:
            return operation()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            if attempt == retries:
                raise
            print(
                f"{error.__class__.__name__} during {description} "
                f"(attempt {attempt + 1}/{retries + 1}): {error}; retrying"
            )


def make_candidate_jobs(experiment, lattice, base_indices, trajectory_elevation):
    train = experiment["train"]
    seed = int(train.get("seed", 0))
    configurations = candidate_configurations(experiment.get("candidates"))
    jobs = []
    seen = set()
    for strategy, count in configurations:
        indices = select_candidate_indices(
            strategy,
            count,
            lattice,
            base_indices,
            seed=seed,
            train_strategy=train["strategy"],
            trajectory_elevation_deg=trajectory_elevation,
        )
        for action, candidate_index in enumerate(indices, start=1):
            candidate_id = f"{strategy}-{action}"
            if candidate_id in seen:
                raise ValueError(
                    f"Candidate IDs are ambiguous in {experiment['id']}: {candidate_id}"
                )
            seen.add(candidate_id)
            candidate_train_indices = (
                list(base_indices)
                if strategy == "redundancy"
                else [*base_indices, candidate_index]
            )
            jobs.append(
                {
                    "id": candidate_id,
                    "strategy": strategy,
                    "train_indices": candidate_train_indices,
                    "status": "redundant" if strategy == "redundancy" else "pending",
                }
            )
    return jobs


def plan_candidates(object_id, object_dir, global_train, experiments):
    metadata_path = object_dir / "metadata.json"
    metadata = load_json(metadata_path) if metadata_path.is_file() else {}
    lattice_size = int(metadata.get("lattice_size", len(global_train["frames"])))
    if lattice_size != len(global_train["frames"]):
        raise ValueError(
            f"Lattice metadata ({lattice_size}) does not match rendered train frames "
            f"({len(global_train['frames'])}) for {object_id}"
        )
    lattice = fibonacci_lattice(lattice_size)
    trajectory_elevation = float(metadata.get("trajectory_elevation_deg", 20.0))
    plans = {}
    random_jobs = []
    used = set()
    for experiment in experiments:
        train = experiment["train"]
        seed = int(train.get("seed", 0))
        rng = random.Random(seed)
        base = select_indices(
            train["strategy"], int(train["count"]), lattice, seed=seed,
            trajectory_elevation_deg=trajectory_elevation,
        )
        jobs = make_candidate_jobs(experiment, lattice, base, trajectory_elevation)
        plans[experiment["id"]] = base, jobs
        for job in jobs:
            if job["strategy"] == "random":
                random_jobs.append((job, rng))
            elif job["strategy"] != "redundancy":
                used.add(job["train_indices"][-1])

    # Reserve all distinct original draws before filling the collisions.
    collisions = []
    for job, rng in random_jobs:
        camera = job["train_indices"][-1]
        if camera in used:
            collisions.append((job, rng))
        used.add(camera)

    for job, rng in collisions:
        excluded = used.union(job["train_indices"][:-1])
        available = [camera for camera in range(lattice_size) if camera not in excluded]
        if not available:
            raise ValueError("No unused camera remains for a random candidate in this suite.")
        camera = rng.choice(available)
        used.add(camera)
        job["train_indices"][-1] = camera
        job["model_name"] = f"{job['id']}-camera-{camera}"
    return plans


def run_experiment(object_id, object_dir, experiment_id, base_indices, candidates, args, *, pipeline=None):
    base_dir = CONFIG["reconstructions_root"] / object_id / experiment_id
    result_path = CONFIG["results_root"] / object_id / experiment_id / "results.json"
    train = run_training if pipeline is None else partial(run_training, pipeline=pipeline)

    def evaluate(name):
        if args.do_not_evaluate:
            return
        if pipeline is None:
            evaluate_reconstruction_with_retries(result_path, result, name, args)
        else:
            pipeline.submit_score(result_path, result, name, run_with_retries)

    if args.candidate_id is not None:
        candidate_ids = {candidate["id"] for candidate in candidates}
        if args.candidate_id not in candidate_ids:
            raise ValueError(
                f"Unknown candidate ID {args.candidate_id!r} in {object_id}/{experiment_id}; "
                f"available: {', '.join(sorted(candidate_ids))}"
            )
        candidates = [
            item for item in candidates if item["id"] == args.candidate_id
        ]

    base_iterations = int(TRAINING_CONFIG["base_iterations"])
    base_model_dir = base_dir / "base"
    base_ply = checkpoint_path(base_model_dir, base_iterations)
    uses_internal_base = (
        args.use_candidate_base is not None and CONFIG["base_cloud_ply"] is None
    )
    run_base = (
        args.candidate_id is None
        or any(candidate["status"] == "redundant" for candidate in candidates)
        or (uses_internal_base and not base_ply.is_file())
    )
    result = {
        "object_id": object_id,
        "experiment_id": experiment_id,
        "dataset_path": str(object_dir),
        "reconstructions": {},
    }
    if result_path.is_file():
        previous = load_json(result_path)
        if (
            previous.get("object_id") == object_id
            and previous.get("experiment_id") == experiment_id
        ):
            result["reconstructions"].update(previous.get("reconstructions", {}))
            for field in ("metrics", "metrics_iteration", "metrics_iterations", "metrics_provenance",
                          "face_metrics", "face_metrics_provenance", "metrics_14view"):
                if field in previous:
                    result[field] = previous[field]
            if {"averages", "per_view"} <= result.get("metrics", {}).keys():
                result["metrics"] = {"base": result["metrics"]}
    if run_base:
        retrain_base = args.retrain and args.candidate_id is None
        if retrain_base or not base_ply.is_file():
            discard_metrics(result, "base")
        base_record = {
            "status": "running",
            "iterations": base_iterations,
            "reconstruction_path": str(base_model_dir),
            "train_lattice_indices": base_indices,
        }
        result["reconstructions"]["base"] = base_record
        save_json(result_path, result)
        try:
            checkpoint = run_with_retries(
                lambda: train(
                    object_dir,
                    base_model_dir,
                    base_indices,
                    base_iterations,
                    None,
                    retrain_base,
                ),
                args.retries,
                "base reconstruction",
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            base_record.update(status="failed", error=str(error))
            if args.use_candidate_base is not None and uses_internal_base:
                result.update(
                    status="skipped",
                    skip_reason=(
                        "Candidate-base experiment skipped because the base "
                        f"reconstruction failed: {error}"
                    ),
                )
                save_json(result_path, result)
                if args.skip_failed_object:
                    raise
                print(
                    f"Skipping experiment {object_id}/{experiment_id}: "
                    f"candidate base reconstruction failed: {error}"
                )
                return
            save_json(result_path, result)
            if not args.continue_on_error:
                raise
            print(f"Continuing after base reconstruction failed: {error}")
        else:
            base_record.update(
                status="complete",
                checkpoint_path=str(checkpoint),
            )
            base_record.pop("error", None)
            save_json(result_path, result)
            evaluate("base")
    if "base" not in result["reconstructions"] and (
        run_base or (uses_internal_base and base_ply.is_file())
    ):
        result["reconstructions"]["base"] = {
            "status": "complete",
            "iterations": base_iterations,
            "reconstruction_path": str(base_model_dir),
            "checkpoint_path": str(base_ply),
            "train_lattice_indices": base_indices,
        }
        save_json(result_path, result)
        if not run_base and uses_internal_base:
            evaluate("base")
    elif not run_base and uses_internal_base and base_ply.is_file():
        base_record = result["reconstructions"]["base"]
        base_record.update(
            status="complete",
            iterations=base_iterations,
            reconstruction_path=str(base_model_dir),
            checkpoint_path=str(base_ply),
            train_lattice_indices=base_indices,
        )
        base_record.pop("error", None)
        save_json(result_path, result)
        evaluate("base")

    candidate_base_ply = None
    candidate_iterations = int(TRAINING_CONFIG["candidate_iterations"])
    if args.use_candidate_base:
        candidate_iterations = int(TRAINING_CONFIG["candidate_base_iterations"])
        if CONFIG["base_cloud_ply"] is not None:
            candidate_base_ply = CONFIG["base_cloud_ply"]
            if not candidate_base_ply.is_file():
                raise FileNotFoundError(
                    f"Configured base cloud not found: {candidate_base_ply}"
                )
        else:
            if not base_ply.is_file():
                if args.continue_on_error and result["reconstructions"].get(
                    "base", {}
                ).get("status") == "failed":
                    candidate_base_ply = None
                else:
                    raise RuntimeError(f"Base reconstruction is missing its PLY: {base_ply}")
            else:
                candidate_base_ply = base_ply

    save_json(result_path, result)

    for candidate in candidates:
        if pipeline is not None:
            pipeline.poll_scores()
            if object_id in pipeline.failed_objects:
                break
        candidate_id = candidate["id"]
        if candidate["status"] == "redundant":
            result["reconstructions"][candidate_id] = {
                "status": "redundant",
                "iterations": base_iterations,
                "reconstruction_path": str(base_model_dir),
                "train_lattice_indices": candidate["train_indices"],
            }
            if pipeline is not None:
                pipeline.copy_redundancy(result)
            elif "metrics" in result:
                copy_redundancy_metrics(result, result["metrics"], result["reconstructions"])
            save_json(result_path, result)
            continue

        model_dir = base_dir / candidate_id
        if model_dir == base_model_dir:
            raise ValueError(f"Candidate ID conflicts with reserved path: {candidate_id}")
        if args.retrain or not checkpoint_path(model_dir, candidate_iterations).is_file():
            discard_metrics(result, candidate_id)
        record = {
            "status": "running",
            "iterations": candidate_iterations,
            "reconstruction_path": str(model_dir),
            "train_lattice_indices": candidate["train_indices"],
        }
        result["reconstructions"][candidate_id] = record
        save_json(result_path, result)
        if args.use_candidate_base and uses_internal_base and candidate_base_ply is None:
            error = "Candidate base reconstruction failed; its PLY is unavailable."
            record.update(status="failed", error=error)
            save_json(result_path, result)
            continue
        try:
            checkpoint = run_with_retries(
                lambda: train(
                    object_dir,
                    model_dir,
                    candidate["train_indices"],
                    candidate_iterations,
                    candidate_base_ply,
                    args.retrain,
                ),
                args.retries,
                f"{candidate_id} reconstruction",
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            record.update(status="failed", error=str(error))
            save_json(result_path, result)
            if not args.continue_on_error:
                raise
            print(f"Continuing after {candidate_id} reconstruction failed: {error}")
            continue
        record.update(status="complete", checkpoint_path=str(checkpoint))
        record.pop("error", None)
        save_json(result_path, result)
        evaluate(candidate_id)


def evaluate_one(result_path, result, reconstruction_id, redo):
    command = [
        PYTHON,
        str(EVALUATOR),
        "--results-root",
        str(CONFIG["results_root"]),
        "--fastgs-dir",
        str(TRAINING_CONFIG["fastgs_dir"]),
        "--python",
        PYTHON,
        "--object-id",
        result["object_id"],
        "--experiment-id",
        result["experiment_id"],
        "--reconstruction-id",
        reconstruction_id,
    ]
    if redo:
        command.append("--redo")
    subprocess.run(command, check=True)
    updated = load_json(result_path)
    metrics = updated.get("metrics", {}).get(reconstruction_id)
    if not (
        isinstance(metrics, dict)
        and "averages" in metrics
        and "per_view" in metrics
    ):
        raise RuntimeError(
            f"Metric evaluation did not complete for {result['object_id']}/"
            f"{result['experiment_id']}/{reconstruction_id}"
        )
    result.clear()
    result.update(updated)


def evaluate_reconstruction_with_retries(result_path, result, name, args):
    record = result["reconstructions"][name]
    record["evaluation_status"] = "running"
    record.pop("evaluation_error", None)
    save_json(result_path, result)
    try:
        run_with_retries(
            lambda: evaluate_one(result_path, result, name, args.redo),
            args.retries,
            f"{name} metric evaluation",
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        record = result["reconstructions"][name]
        record.update(evaluation_status="failed", evaluation_error=str(error))
        save_json(result_path, result)
        if not args.continue_on_error:
            raise
        print(f"Continuing after {name} metric evaluation failed: {error}")
    else:
        record = result["reconstructions"][name]
        record["evaluation_status"] = "complete"
        record.pop("evaluation_error", None)
        save_json(result_path, result)


def main(argv=None, *, object_ids=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.retries < 0:
        parser.error("--retries must be non-negative")
    normalize_scene, bounding_box_init = prepared_render_modes(CONFIG["run_root"])
    if normalize_scene is None:
        normalize_scene = args.normalize_scene
    elif normalize_scene and args.normalize_scene is False:
        parser.error("This prepared run uses normalized scenes. Use a separate run root.")
    if object_ids is None:
        object_ids = discover_objects(args.object_id)
    if not object_ids:
        raise FileNotFoundError(f"No GLBs found in {CONFIG['objects_root']}")
    experiments = load_experiments()
    experiment_ids = [experiment["id"] for experiment in experiments]
    if args.experiment_id is not None and args.experiment_id not in experiment_ids:
        raise ValueError(f"Unknown experiment ID: {args.experiment_id}")
    assignments = {}
    manifest_path = CONFIG["run_root"] / "run_manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        if "objects" in manifest:
            assignments = check_experiment_assignments(manifest)
    if assignments:
        unprepared = set(object_ids) - assignments.keys()
        if unprepared:
            raise ValueError(f"Objects outside the prepared sweep: {', '.join(sorted(unprepared))}")
        if args.experiment_id is not None:
            object_ids = [object_id for object_id in object_ids if args.experiment_id in assignments[object_id]]
            if not object_ids:
                raise ValueError(f"No selected object was assigned experiment {args.experiment_id}")
    skips = ObjectSkips(CONFIG["run_root"], args, load_json, save_json)

    object_ids = [object_id for object_id in object_ids if not skips.should_skip(object_id)]
    if os.environ.get("FASTGS_PIPELINED") == "1":
        from fastgs_pipeline import FastGSPipeline

        if not assignments or not args.use_candidate_base:
            parser.error("FASTGS_PIPELINED requires a prepared sweep with --use-candidate-base.")
        print("FastGS pipeline: CPU view prefetch, CUDA reconstruction, CPU scoring.", flush=True)
        with FastGSPipeline(PYTHON, TRAINING_CONFIG["fastgs_dir"], EVALUATOR, save_json, skips, args) as pipeline:
            run_objects(args, object_ids, experiments, assignments=assignments,
                        modes=(normalize_scene, bounding_box_init), skips=skips, pipeline=pipeline)
        return {
            "view_queue_wait_seconds": pipeline.view_wait_seconds,
            "score_queue_and_drain_wait_seconds": pipeline.score_wait_seconds,
        }
    else:
        run_objects(args, object_ids, experiments, assignments=assignments,
                    modes=(normalize_scene, bounding_box_init), skips=skips)


def run_objects(args, object_ids, experiments, *, assignments, modes, skips, pipeline=None):
    from fastgs_pipeline import CPU_RENDER_THREADS, ScoreFailure

    experiment_ids = [experiment["id"] for experiment in experiments]
    normalize_scene, bounding_box_init = modes
    render = partial(
        ensure_views, rerender=args.rerender, normalize_scene=normalize_scene, bounding_box_init=bounding_box_init
    )
    if pipeline is None:
        views = ((object_id, partial(render, object_id)) for object_id in object_ids)
    else:
        views = pipeline.prefetch_views(object_ids, partial(render, cpu_threads=CPU_RENDER_THREADS))
    for object_id, get_views in views:
        if pipeline is not None:
            pipeline.poll_scores()
        selected_ids = [args.experiment_id] if args.experiment_id else assignments.get(object_id, experiment_ids)
        try:
            started = time.monotonic()
            object_dir, global_train = get_views()
            if pipeline is not None:
                waited = time.monotonic() - started
                pipeline.view_wait_seconds += waited
                print(f"View queue wait for {object_id}: {waited:.3f}s", flush=True)
                pipeline.start_object(object_dir, global_train)
            # Keep candidate camera assignments identical to the full suite.
            plans = plan_candidates(object_id, object_dir, global_train, experiments)
        except Exception as error:
            if not (args.continue_on_error or args.skip_failed_object):
                raise
            skips.record(object_id, None, error)
            print(f"Skipping object {object_id}: failed to prepare views or cameras", file=sys.stderr)
            traceback.print_exc()
            continue
        for experiment_id in selected_ids:
            if pipeline is not None:
                pipeline.poll_scores()
                if object_id in pipeline.failed_objects:
                    break
            base, candidates = plans[experiment_id]
            print(f"Running {object_id} / {experiment_id}", flush=True)
            try:
                if pipeline is None:
                    run_experiment(object_id, object_dir, experiment_id, base, candidates, args)
                else:
                    run_experiment(object_id, object_dir, experiment_id, base, candidates, args, pipeline=pipeline)
            except ScoreFailure:
                raise
            except Exception as error:
                if not (args.continue_on_error or args.skip_failed_object):
                    raise
                if args.skip_failed_object:
                    skips.record(object_id, experiment_id, error)
                    print(
                        f"Skipping remaining work for {object_id} after failure in {experiment_id}",
                        file=sys.stderr,
                    )
                else:
                    print(f"Skipping failed context {object_id} / {experiment_id}", file=sys.stderr)
                traceback.print_exc()
                if args.skip_failed_object:
                    break

if __name__ == "__main__":
    main()
