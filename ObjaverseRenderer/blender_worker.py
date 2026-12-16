"""Blender worker launched by renderer.py."""

import json
import math
import os
from pathlib import Path
import random
import sys


NORMALIZATION_METHOD = "unit_bounding_radius_v1"


def check_output_frame(object_dir, normalize_scene, bounding_box_init=None):
    """Keep incompatible coordinate frames and seed protocols apart."""
    directory = Path(object_dir)
    metadata_path = directory / "metadata.json"
    metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    elif not any((directory / name).exists() for name in (
        "images", "global_transforms", "points3d.ply", "sparse",
        "transforms_train.json", "transforms_test.json", "rendered_scene.blend",
    )):
        return

    method = metadata.get("scene_normalization", {}).get("method")
    expected = NORMALIZATION_METHOD if normalize_scene else None
    if method != expected:
        raise ValueError(f"{directory} uses a different scene normalization. Use a separate output root.")
    if bounding_box_init is not None:
        from bounding_box_initialization import BOUNDING_BOX_INITIALIZATION

        method = metadata.get("point_cloud_initialization", {}).get("method")
        expected = BOUNDING_BOX_INITIALIZATION["method"] if bounding_box_init else None
        if method != expected:
            raise ValueError(f"{directory} uses a different point-cloud initializer. Use a separate output root.")


def get_config_path():
    """Read the config path passed after Blender's '--' separator."""
    if "--" not in sys.argv:
        raise RuntimeError("Expected Blender arguments after '--'.")

    args = sys.argv[sys.argv.index("--") + 1 :]
    if "--config" not in args:
        raise RuntimeError("Missing '--config <path>' argument.")

    return args[args.index("--config") + 1]


def safe_name(value):
    """Make a string safe to use as a folder name."""
    result = "".join(
        char if char.isalnum() or char in "-_." else "_" for char in str(value)
    )
    return result.strip("._") or "object"


def load_config():
    config_path = get_config_path()
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    config["_directory"] = os.path.dirname(os.path.abspath(config_path))
    return config


def import_model(glb_path):
    """Import the GLB and return its world-space center and bounding radius."""
    import bpy
    from mathutils import Vector

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.import_scene.gltf(filepath=glb_path)

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError(f"No mesh objects imported from: {glb_path}")

    bpy.context.view_layer.update()

    corners = [
        obj.matrix_world @ Vector(corner)
        for obj in mesh_objects
        for corner in obj.bound_box
    ]

    if any(not math.isfinite(value) for point in corners for value in point):
        raise ValueError("Imported object has non-finite bounds")

    minimum = Vector(
        (
            min(point.x for point in corners),
            min(point.y for point in corners),
            min(point.z for point in corners),
        )
    )
    maximum = Vector(
        (
            max(point.x for point in corners),
            max(point.y for point in corners),
            max(point.z for point in corners),
        )
    )

    center = (minimum + maximum) / 2.0
    bounding_radius = (maximum - minimum).length / 2.0
    if not math.isfinite(bounding_radius) or bounding_radius <= 0:
        raise ValueError("Imported object has empty or invalid bounds")
    return center, bounding_radius


def normalize_model(scene, center, bounding_radius):
    """Apply one uniform transform to the imported hierarchy."""
    import bpy

    scale = 1.0 / bounding_radius
    roots = [obj for obj in scene.objects if obj.parent is None]
    parent = bpy.data.objects.new("SceneNormalization", None)
    scene.collection.objects.link(parent)
    for obj in roots:
        obj.parent = parent
    parent.location = -center * scale
    parent.scale = (scale,) * 3
    bpy.context.view_layer.update()
    return {
        "method": NORMALIZATION_METHOD,
        "source_center": list(center),
        "source_bounding_radius": bounding_radius,
        "scale": scale,
        "target_bounding_radius": 1.0,
    }


def _create_light(
    name, light_type, location, rotation, energy, use_shadow=False, specular_factor=1.0
):
    """Create a light as in the official Objaverse-XL script."""
    import bpy

    light_data = bpy.data.lights.new(name=name, type=light_type)
    light_object = bpy.data.objects.new(name, light_data)
    bpy.context.collection.objects.link(light_object)
    light_object.location = location
    light_object.rotation_euler = rotation
    light_data.use_shadow = use_shadow
    light_data.specular_factor = specular_factor
    light_data.energy = energy
    return light_object


def randomize_lighting():
    """Sample the official Objaverse-XL rig once per object."""
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()
    key_light = _create_light(
        name="Key_Light",
        light_type="SUN",
        location=(0, 0, 0),
        rotation=(0.785398, 0, -0.785398),
        energy=random.choice([3, 4, 5]),
    )
    fill_light = _create_light(
        name="Fill_Light",
        light_type="SUN",
        location=(0, 0, 0),
        rotation=(0.785398, 0, 2.35619),
        energy=random.choice([2, 3, 4]),
    )
    rim_light = _create_light(
        name="Rim_Light",
        light_type="SUN",
        location=(0, 0, 0),
        rotation=(-0.785398, 0, -3.92699),
        energy=random.choice([3, 4, 5]),
    )
    bottom_light = _create_light(
        name="Bottom_Light",
        light_type="SUN",
        location=(0, 0, 0),
        rotation=(3.14159, 0, 0),
        energy=random.choice([1, 2, 3]),
    )
    return dict(
        key_light=key_light,
        fill_light=fill_light,
        rim_light=rim_light,
        bottom_light=bottom_light,
    )


def configure_camera(scene, center, bounding_radius, config):
    """Create a camera and calculate a conservative distance to fit the model."""
    import bpy

    camera_data = bpy.data.cameras.new("DatasetCamera")
    camera = bpy.data.objects.new("DatasetCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    horizontal_fov = math.radians(config["horizontal_fov_deg"])
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = 36.0
    camera_data.lens = camera_data.sensor_width / (2.0 * math.tan(horizontal_fov / 2.0))
    camera_data.clip_start = max(bounding_radius * 0.001, 1e-7)

    distance_scale = config.get("camera_distance_scale", 1.15)
    distance = (
        bounding_radius / max(math.sin(horizontal_fov / 2.0), 0.01) * distance_scale
    )
    camera_data.clip_end = max(distance + bounding_radius * 10.0, 100.0)

    return camera, distance, horizontal_fov


def configure_render(scene, config):
    """Use the Cycles settings from the supplied Objaverse-XL script."""
    import bpy

    scene.render.engine = "CYCLES"
    scene.render.resolution_x = int(config["image_width"])
    scene.render.resolution_y = int(config["image_height"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    scene.cycles.samples = 128
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = 3
    scene.cycles.transmission_bounces = 3
    scene.cycles.filter_width = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.device = "CPU"

    # GPU is optional. CPU remains the fallback if a usable device isn't found.
    if config.get("use_gpu", False):
        preferences = bpy.context.preferences.addons["cycles"].preferences
        usable_gpu = False
        try:
            preferences.compute_device_type = "CUDA"
            preferences.refresh_devices()
            for device in preferences.devices:
                device.use = device.type == "CUDA"
                usable_gpu |= device.use
                print("Cycles device:", device.name, device.type, device.use)
        except (TypeError, RuntimeError) as error:
            print(f"CUDA unavailable; using CPU: {error}")

        scene.cycles.device = "GPU" if usable_gpu else "CPU"


def render_frame(scene, camera, center, distance, direction, image_path):
    """Render one view and return its camera transform record."""
    import bpy
    from mathutils import Vector

    direction = Vector(direction).normalized()
    camera.location = center + direction * distance
    camera.rotation_euler = (
        (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    )

    bpy.context.view_layer.update()
    scene.render.filepath = image_path
    bpy.ops.render.render(write_still=True)

    return {
        # FastGS appends ".png" to paths from the transforms file.
        "file_path": os.path.splitext(os.path.basename(image_path))[0],
        "transform_matrix": [
            [float(value) for value in row] for row in camera.matrix_world
        ],
    }


def write_transforms(path, horizontal_fov, frames):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "camera_angle_x": horizontal_fov,
                "frames": frames,
            },
            file,
            indent=2,
        )


def tight_world_bounds():
    """Return the world-space (minimum, maximum) over every mesh vertex in the open scene."""
    import bpy
    import numpy as np

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", vertices)
        finally:
            evaluated.to_mesh_clear()
        if not len(vertices):
            continue
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        points.append(vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    if not points:
        raise RuntimeError("No mesh vertices in the scene.")
    points = np.concatenate(points)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite mesh vertices in the scene.")
    return points.min(axis=0), points.max(axis=0)


def main():
    # The worker script and sampling.py should be beside one another.
    worker_dir = os.path.dirname(os.path.abspath(__file__))
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)

    import bpy
    from mathutils import Vector
    from bounding_box_initialization import BOUNDING_BOX_INITIALIZATION, write_bounding_box_points
    from sampling import fibonacci_lattice, test_view_directions

    config = load_config()
    config_dir = config["_directory"]

    glb_path = os.path.abspath(os.path.join(config_dir, config["glb_path"]))
    object_id = safe_name(config["object_id"])
    object_dir = os.path.abspath(os.path.join(config_dir, config["object_dir"]))

    if not os.path.isfile(glb_path):
        raise FileNotFoundError(f"GLB file not found: {glb_path}")

    normalize_scene = config.get("normalize_scene", False)
    bounding_box_init = normalize_scene and config.get("bounding_box_init", False)
    check_output_frame(object_dir, normalize_scene, bounding_box_init)
    os.makedirs(object_dir, exist_ok=True)
    scene = bpy.context.scene
    center, bounding_radius = import_model(glb_path)
    normalization = None
    if normalize_scene:
        normalization = normalize_model(scene, center, bounding_radius)
        center = Vector((0.0, 0.0, 0.0))
        bounding_radius = 1.0

    lights = randomize_lighting()
    camera, distance, horizontal_fov = configure_camera(
        scene,
        center,
        bounding_radius,
        config,
    )
    configure_render(scene, config)

    lattice_size = int(config["lattice_size"])
    lattice = fibonacci_lattice(lattice_size)
    trajectory_elevation = float(config.get("trajectory_elevation_deg", 20.0))

    image_train_dir = os.path.join(object_dir, "images", "train")
    image_test_dir = os.path.join(object_dir, "images", "test")

    metadata = {
        "object_id": object_id,
        "glb_path": os.path.relpath(glb_path, object_dir).replace("\\", "/"),
        "lighting": "objaverse_xl",
        "light_energies": {name: light.data.energy for name, light in lights.items()},
        "lattice_size": lattice_size,
        "trajectory_elevation_deg": trajectory_elevation,
        "render_device": scene.cycles.device.lower(),
    }
    if normalization is not None:
        metadata["scene_normalization"] = normalization
    seed_bounds = None
    if bounding_box_init:
        seed_bounds = tight_world_bounds()
        metadata["point_cloud_initialization"] = {
            **BOUNDING_BOX_INITIALIZATION,
            "min": seed_bounds[0].tolist(),
            "max": seed_bounds[1].tolist(),
        }

    # Record the coordinate frame before any output that a retry could reuse.
    metadata_path = Path(object_dir) / "metadata.json"
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary.replace(metadata_path)
    if seed_bounds is not None:
        write_bounding_box_points(Path(object_dir) / "points3d.ply", *seed_bounds)
    os.makedirs(image_train_dir, exist_ok=True)
    os.makedirs(image_test_dir, exist_ok=True)

    # Render every lattice direction exactly once. Subset manifests below
    # reference these shared images instead of copying or rerendering them.
    all_train_frames = []
    for lattice_index, direction in enumerate(lattice):
        image_name = f"{lattice_index:03d}.png"
        image_path = os.path.join(image_train_dir, image_name)
        frame = render_frame(
            scene,
            camera,
            center,
            distance,
            direction,
            image_path,
        )
        frame["file_path"] = os.path.join(
            "images",
            "train",
            os.path.splitext(image_name)[0],
        ).replace("\\", "/")
        all_train_frames.append(frame)

    global_transforms_dir = os.path.join(object_dir, "global_transforms")
    os.makedirs(global_transforms_dir, exist_ok=True)
    write_transforms(
        os.path.join(global_transforms_dir, "transforms_train.json"),
        horizontal_fov,
        all_train_frames,
    )

    test_frames = []
    for image_number, direction in enumerate(test_view_directions()):
        image_name = f"{image_number:03d}.png"
        image_path = os.path.join(image_test_dir, image_name)

        frame = render_frame(
            scene,
            camera,
            center,
            distance,
            direction,
            image_path,
        )

        frame["file_path"] = os.path.join(
            "images",
            "test",
            os.path.splitext(image_name)[0],
        ).replace("\\", "/")

        test_frames.append(frame)

    write_transforms(
        os.path.join(global_transforms_dir, "transforms_test.json"),
        horizontal_fov,
        test_frames,
    )

    if config.get("save_blend_file", False):
        blend_path = os.path.join(object_dir, "rendered_scene.blend")
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    print(f"Finished rendering object '{object_id}' to: {object_dir}")


if __name__ == "__main__":
    main()
