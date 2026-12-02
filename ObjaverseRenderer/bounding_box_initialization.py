"""Create and restore the deterministic seed cloud inside each object's tight normalized bounds."""

import json
from pathlib import Path


BOUNDING_BOX_INITIALIZATION = {
    "method": "tight_normalized_bounds_v1",
    "seed": 77,
    "count": 50_000,
}
SH_C0 = 0.28209479177387814


def normalized_bounds(minimum, maximum, normalization):
    """Map world-space bounds into the frame of the rendered views."""
    import numpy as np

    minimum = np.asarray(minimum, dtype=np.float64)
    maximum = np.asarray(maximum, dtype=np.float64)
    if normalization is None:
        return minimum, maximum
    # Matches normalize_model: x -> (x - source_center) * scale.
    center = np.asarray(normalization["source_center"], dtype=np.float64)
    scale = float(normalization["scale"])
    return (minimum - center) * scale, (maximum - center) * scale


def write_bounding_box_points(path, minimum, maximum, count=None, seed=None):
    """Write a FastGS-style random seed cloud uniformly inside an axis-aligned box as a PLY."""
    import numpy as np

    path = Path(path)
    if path.exists():
        return
    settings = BOUNDING_BOX_INITIALIZATION
    count = settings["count"] if count is None else count
    generator = np.random.default_rng(settings["seed"] if seed is None else seed)
    minimum = np.asarray(minimum, dtype=np.float64)
    maximum = np.asarray(maximum, dtype=np.float64)
    xyz = minimum + generator.random((count, 3)) * (maximum - minimum)
    # Same color model as FastGS's default random initialization.
    rgb = (generator.random((count, 3)) / 255.0 * SH_C0 + 0.5) * 255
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
    for channel, name in enumerate(colors):
        vertices[name] = rgb[:, channel]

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
    write_bounding_box_points(path, settings["min"], settings["max"])


def measure_glb_bounds_main():
    """Blender entry point: write the tight world-space bounds of a GLB as JSON.

    Run with: blender --background --python bounding_box_initialization.py -- GLB OUTPUT_JSON
    """
    import os
    import sys

    module_dir = os.path.dirname(os.path.abspath(__file__))
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    import bpy
    from blender_worker import tight_world_bounds

    glb_path, output_path = sys.argv[sys.argv.index("--") + 1:][:2]
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    minimum, maximum = tight_world_bounds()
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump({"min": minimum.tolist(), "max": maximum.tolist()}, file)


if __name__ == "__main__":
    measure_glb_bounds_main()
