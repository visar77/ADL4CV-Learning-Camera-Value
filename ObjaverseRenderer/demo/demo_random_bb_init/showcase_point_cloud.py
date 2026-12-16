"""Show the bounding-box seed cloud with an object and its held-out test views.

Run from ObjaverseRenderer/ in the FastGS environment:

    python demo/demo_random_bb_init/showcase_point_cloud.py --object "Crate"

The seed is written by the same function the pipeline uses, in the coordinate
frame of the object's views. Outputs are in runs/<object-id>/: points3d.ply,
one render per test view in renders/, turntable.gif (a 360-degree view framed
tightly around the seed box, same orbit as demo_pipeline/render_gif.py), and
showcase.blend.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from demo.demo_pipeline.render_gif import FRAMES, HEIGHT, WIDTH, save_gif_from_files  # noqa: E402

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "runs"
POINT_RADIUS_SCALE = 0.004
TURNTABLE_POINT_RADIUS_SCALE = 0.012
TURNTABLE_BACKGROUND = 0.02
TURNTABLE_FRAMING_MARGIN = 1.15


def make_camera(scene, name, horizontal_fov, bounding_radius):
    import bpy

    camera_data = bpy.data.cameras.new(name)
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = 36.0
    camera_data.lens = camera_data.sensor_width / (2.0 * math.tan(horizontal_fov / 2.0))
    camera_data.clip_start = max(bounding_radius * 0.001, 1e-7)
    camera_data.clip_end = bounding_radius * 100.0
    camera = bpy.data.objects.new(name, camera_data)
    scene.collection.objects.link(camera)
    return camera


def render_showcase(object_dir, output_dir, turntable_dir):
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector

    from blender_worker import configure_render, import_model, normalize_model
    from bounding_box_initialization import write_bounding_box_points
    from blender_worker import tight_world_bounds

    metadata = json.loads((object_dir / "metadata.json").read_text(encoding="utf-8"))
    worker = json.loads((object_dir / "_worker_config.json").read_text(encoding="utf-8"))
    global_dir = object_dir / "global_transforms"
    train = json.loads((global_dir / "transforms_train.json").read_text(encoding="utf-8"))
    test = json.loads((global_dir / "transforms_test.json").read_text(encoding="utf-8"))

    # Mirror blender_worker: the seed uses the frame the views were rendered in.
    scene = bpy.context.scene
    center, bounding_radius = import_model(str((object_dir / metadata["glb_path"]).resolve()))
    if metadata.get("scene_normalization"):
        normalize_model(scene, center, bounding_radius)
        center, bounding_radius = Vector((0.0, 0.0, 0.0)), 1.0
    seed_minimum, seed_maximum = tight_world_bounds()

    seed_path = output_dir / "points3d.ply"
    seed_path.unlink(missing_ok=True)
    write_bounding_box_points(seed_path, seed_minimum, seed_maximum)
    xyz, rgb = read_points(seed_path, np)

    cloud_material = bpy.data.materials.new("Seed point color")
    cloud_material.use_nodes = True
    nodes = cloud_material.node_tree.nodes
    nodes.clear()
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "Color"
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    cloud_material.node_tree.links.new(attribute.outputs["Color"], emission.inputs["Color"])
    cloud_material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])

    cloud = bpy.data.pointclouds.new("Bounding-box seed")
    cloud.resize(len(xyz))
    cloud.points.foreach_set("co", xyz.astype(np.float32).ravel())
    radius_attribute = cloud.attributes.new("radius", "FLOAT", "POINT")
    radius_attribute.data.foreach_set("value", np.full(len(xyz), bounding_radius * POINT_RADIUS_SCALE, np.float32))
    color_attribute = cloud.attributes.new("Color", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1).astype(np.float32)
    color_attribute.data.foreach_set("color", rgba.ravel())
    cloud.materials.append(cloud_material)
    cloud_object = bpy.data.objects.new("Bounding-box seed", cloud)
    scene.collection.objects.link(cloud_object)

    # The box marks the tight bounds the seed was sampled from. A Wireframe modifier keeps
    # only its edges, so the box is visible in renders without hiding the points.
    box_center = (seed_minimum + seed_maximum) / 2.0
    box_size = seed_maximum - seed_minimum
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(box_center))
    seed_box = bpy.context.object
    seed_box.name = "Seed extent"
    seed_box.scale = tuple(box_size)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    edge_material = bpy.data.materials.new("Seed extent edges")
    edge_material.use_nodes = True
    edge_nodes = edge_material.node_tree.nodes
    edge_nodes.clear()
    edge_emission = edge_nodes.new("ShaderNodeEmission")
    edge_emission.inputs["Color"].default_value = (1.0, 0.35, 0.05, 1.0)
    edge_output = edge_nodes.new("ShaderNodeOutputMaterial")
    edge_material.node_tree.links.new(edge_emission.outputs[0], edge_output.inputs["Surface"])
    seed_box.data.materials.append(edge_material)
    wireframe = seed_box.modifiers.new("Seed extent wireframe", "WIREFRAME")
    wireframe.thickness = bounding_radius * 0.03
    wireframe.use_replace = True

    horizontal_fov = train["camera_angle_x"]
    cameras = []
    for index, frame in enumerate(test["frames"]):
        camera = make_camera(scene, f"Test {index:03d}", horizontal_fov, bounding_radius)
        camera.matrix_world = Matrix(frame["transform_matrix"])
        cameras.append(camera)

    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), 0.0, math.radians(30))

    configure_render(scene, worker)
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (1, 1, 1, 1)
    background.inputs["Strength"].default_value = 0.8

    renders = output_dir / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    for index, camera in enumerate(cameras):
        scene.camera = camera
        scene.render.filepath = str(renders / f"test_{index:03d}.png")
        bpy.ops.render.render(write_still=True)

    # From afar the seed points are sub-pixel and hard to see on the light background,
    # so the turntable uses larger points on a dark background.
    radius_attribute.data.foreach_set(
        "value", np.full(len(xyz), bounding_radius * TURNTABLE_POINT_RADIUS_SCALE, np.float32)
    )
    background.inputs["Color"].default_value = (TURNTABLE_BACKGROUND,) * 3 + (1,)

    # Same camera path as demo_pipeline/render_gif.py, so the GIFs look alike.
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    turntable_camera = make_camera(scene, "Turntable", horizontal_fov, bounding_radius)
    scene.camera = turntable_camera
    turntable_dir.mkdir(parents=True, exist_ok=True)
    seed_center = Vector((seed_minimum + seed_maximum) / 2.0)
    direction = Vector((0.42, -0.83, 0.37)).normalized()
    # Fit the tight box's bounding sphere in the narrower field of view with a small margin.
    box_radius = float(np.linalg.norm(seed_maximum - seed_minimum)) / 2.0
    narrow_fov = 2.0 * math.atan(math.tan(horizontal_fov / 2.0) * min(1.0, HEIGHT / WIDTH))
    distance = box_radius * TURNTABLE_FRAMING_MARGIN / math.sin(narrow_fov / 2.0)
    for index in range(FRAMES):
        angle = 2 * math.pi * index / FRAMES
        x = direction.x * math.cos(angle) - direction.y * math.sin(angle)
        y = direction.x * math.sin(angle) + direction.y * math.cos(angle)
        turntable_camera.location = seed_center + Vector((x, y, direction.z)) * distance
        turntable_camera.rotation_euler = (seed_center - turntable_camera.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        scene.render.filepath = str(turntable_dir / f"{index:03d}.png")
        bpy.ops.render.render(write_still=True)

    bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "showcase.blend"))
    print(f"Showcase written to: {output_dir}")


def read_points(path, np):
    """Read the binary PLY written by write_bounding_box_points."""
    with open(path, "rb") as stream:
        header = []
        while True:
            line = stream.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        count = int(next(line.split()[-1] for line in header if line.startswith("element vertex")))
        fields = [line.split() for line in header if line.startswith("property")]
        dtype = np.dtype([(name, "<f4" if kind == "float" else "u1") for _, kind, name in fields])
        points = np.frombuffer(stream.read(count * dtype.itemsize), dtype=dtype)
    xyz = np.stack([points["x"], points["y"], points["z"]], axis=1).astype(np.float64)
    rgb = np.stack([points["red"], points["green"], points["blue"]], axis=1) / 255.0
    return xyz, rgb


def showcase_object(object_id, views_root, output_root, blender):
    """Render one object's seed showcase and turntable GIF; return its output folder."""
    object_dir = (views_root / object_id).resolve()
    if not (object_dir / "metadata.json").is_file():
        raise FileNotFoundError(f"No rendered views for object: {object_dir}")
    output_dir = (output_root / object_id).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="showcase-turntable-", dir=output_dir) as temp_dir:
        turntable_dir = Path(temp_dir)
        subprocess.run(
            [
                blender, "--background", "--factory-startup", "--python-exit-code", "1",
                "--python", str(Path(__file__).resolve()), "--",
                "--blender-worker", "--object-dir", str(object_dir), "--output-dir", str(output_dir),
                "--turntable-dir", str(turntable_dir),
            ],
            check=True,
        )
        frames = sorted(turntable_dir.glob("*.png"))
        if len(frames) != FRAMES:
            raise RuntimeError(f"Expected {FRAMES} turntable frames, got {len(frames)}")
        save_gif_from_files(frames, output_dir / "turntable.gif")
    return output_dir


def main():
    if "--blender-worker" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--blender-worker", action="store_true")
        parser.add_argument("--object-dir", type=Path, required=True)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--turntable-dir", type=Path, required=True)
        args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
        render_showcase(args.object_dir.resolve(), args.output_dir.resolve(), args.turntable_dir.resolve())
        return

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--object", dest="object_id", required=True, help="Object folder name under views/.")
    parser.add_argument("--views-root", type=Path, default=ROOT / "views")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--blender", default=shutil.which("blender"), help="Blender executable.")
    args = parser.parse_args()

    if not args.blender:
        parser.error("Blender was not found on PATH; pass --blender")
    try:
        output_dir = showcase_object(args.object_id, args.views_root, args.output_root, args.blender)
    except FileNotFoundError as error:
        parser.error(str(error))
    print(f"Showcase written to: {output_dir}")


if __name__ == "__main__":
    main()
