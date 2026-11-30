"""Prepare the pipeline demo's initial point cloud."""

from bounding_box_initialization import write_bounding_box_points


def prepare_points(object_dir, metadata, run_root):
    path = object_dir / "points3d.ply"
    if path.exists():
        return
    if (run_root / "reconstructions").exists() or (run_root / "results").exists():
        raise FileNotFoundError("Cannot replace the initialization of an existing demo run")
    write_bounding_box_points(path, metadata["center"], metadata["bounding_radius"])
