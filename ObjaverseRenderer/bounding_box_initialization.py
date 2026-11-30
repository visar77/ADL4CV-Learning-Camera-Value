"""Create and restore the deterministic bounding-radius seed cloud."""

import json
from pathlib import Path


BOUNDING_BOX_INITIALIZATION = {
    "method": "bounding_radius_cube_v1",
    "seed": 77,
    "count": 100_000,
    "extent_scale": 1.5,
}


def write_bounding_box_points(path, center, radius):
    """Write the demo's deterministic seed cube as a FastGS input PLY."""
    import numpy as np

    path = Path(path)
    if path.exists():
        return
    settings = BOUNDING_BOX_INITIALIZATION
    count = settings["count"]
    extent = settings["extent_scale"] * radius
    xyz = np.random.default_rng(settings["seed"]).uniform(
        -extent, extent, size=(count, 3)
    ) + np.asarray(center)
    coordinates = ("x", "y", "z")
    normals = ("nx", "ny", "nz")
    colors = ("red", "green", "blue")
    float_fields = coordinates + normals
    vertices = np.zeros(count, dtype=[
        *((name, "<f4") for name in float_fields),
        *((name, "u1") for name in colors),
    ])
    for name, values in zip(coordinates, xyz.T):
        vertices[name] = values
    for name in colors:
        vertices[name] = 128

    # Blender bundles NumPy. Writing the PLY here avoids requiring plyfile in
    # Blender's separate Python environment.
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {count}",
        *(f"property float {name}" for name in float_fields),
        *(f"property uchar {name}" for name in colors),
        "end_header",
    ]
    temporary = path.with_suffix(".ply.tmp")
    with temporary.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(stream)
    temporary.replace(path)


def restore_bounding_box_points(object_dir):
    """Regenerate a missing declared seed before scratch training."""
    path = object_dir / "points3d.ply"
    metadata_path = object_dir / "metadata.json"
    if path.exists() or not metadata_path.is_file():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    settings = metadata.get("point_cloud_initialization")
    if settings is None:
        return
    if any(settings.get(key) != value for key, value in BOUNDING_BOX_INITIALIZATION.items()):
        raise ValueError(f"Unknown point-cloud initialization in {metadata_path}")
    write_bounding_box_points(path, settings["center"], settings["bounding_radius"])
