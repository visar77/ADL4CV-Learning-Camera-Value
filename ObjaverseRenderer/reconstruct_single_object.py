"""Run a single-object FastGS pilot using isolated output directories."""

import argparse
from pathlib import Path

import orchestrator
from sync_reconstruction import run_lock


def pilot_config(root):
    return {
        "run_root": root,
        "views_root": root / "views",
        "results_root": root / "results",
        "reconstructions_root": root / "reconstructions",
        "base_cloud_ply": None,
    }


def prepare_pilot(root, objects_root, object_id, experiment_id):
    if not object_id or object_id in (".", "..") or Path(object_id).name != object_id or "\\" in object_id:
        raise ValueError("--object-id must be a GLB filename stem")
    if not (objects_root / f"{object_id}.glb").is_file():
        raise FileNotFoundError(f"GLB not found for {object_id}: {objects_root}")
    if experiment_id is not None:
        orchestrator.load_experiments(experiment_id)
    manifest = {
        "object_id": object_id,
        "experiment_id": experiment_id,
        "objects_root": str(objects_root),
        "normalize_scene": True,
        "bounding_box_init": True,
    }
    path = root / "run_manifest.json"
    with run_lock(root):
        if path.is_file():
            if orchestrator.load_json(path) != manifest:
                raise ValueError(f"Pilot {root.name} already has a different object or experiment. Use another dataset ID.")
        else:
            orchestrator.save_json(path, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args(argv)
    root = args.run_root.resolve()
    with run_lock(root):
        manifest = orchestrator.load_json(root / "run_manifest.json")
        orchestrator.CONFIG.update(pilot_config(root), objects_root=Path(manifest["objects_root"]))
        object_id = manifest["object_id"]
        command = ["--object-id", object_id, "--use-candidate-base"]
        if manifest["experiment_id"] is not None:
            command.extend(["--experiment-id", manifest["experiment_id"]])
        print(f"Single-object pilot for {object_id} in {root}", flush=True)
        orchestrator.main(command)


if __name__ == "__main__":
    main()
