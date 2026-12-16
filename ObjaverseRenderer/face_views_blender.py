"""Blender worker launched by render_face_views.py.

For each job it reopens the object's saved corpus scene (or rebuilds it from
the GLB with the recorded light energies), places the camera at each given
camera-to-world matrix, and renders into the job's staging directory. The
driver validates the outputs; this worker writes no corpus files itself.
"""

import json
import math
import os
from pathlib import Path
import sys
import traceback


def job_file():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 2 or args[0] != "--jobs":
        raise RuntimeError("Expected '-- --jobs <path>'.")
    return Path(args[1])


def open_saved_scene(job):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=job["blend_path"], load_ui=False)
    scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError(f"No scene camera in {job['blend_path']}")
    return scene, scene.camera


def rebuild_scene(job):
    """Rebuild the corpus scene with blender_worker's own steps and recorded lights."""
    import bpy
    from mathutils import Vector

    from blender_worker import configure_camera, import_model, normalize_model, randomize_lighting

    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    center, radius = import_model(job["glb_path"])
    if job["normalization"] is not None:
        if job["normalization"].get("method") != "unit_bounding_radius_v1":
            raise ValueError(f"Unsupported scene normalization {job['normalization']}")
        normalize_model(scene, center, radius)
        center, radius = Vector((0.0, 0.0, 0.0)), 1.0
    lights = randomize_lighting()
    for name, light in lights.items():
        light.data.energy = job["light_energies"][name]
    camera, _, _ = configure_camera(scene, center, radius, {
        "horizontal_fov_deg": math.degrees(job["camera_angle_x"]),
        "camera_distance_scale": job["camera_distance_scale"],
    })
    return scene, camera


def configure_device(scene, job):
    from blender_worker import configure_render

    # Reapply the corpus render settings; only the device preference is not stored in the scene.
    configure_render(scene, {
        "image_width": job["image_size"][0],
        "image_height": job["image_size"][1],
        "use_gpu": job["device"] == "gpu",
    })
    if job["device"] == "gpu" and scene.cycles.device != "GPU":
        raise RuntimeError("Recorded GPU rendering, but no CUDA device is usable.")


def render_job(job):
    import bpy
    from mathutils import Matrix

    output = Path(job["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if job["source"] == "blend":
        scene, camera = open_saved_scene(job)
    else:
        scene, camera = rebuild_scene(job)
    configure_device(scene, job)
    recorded = {}
    for name, matrix in job["cameras"].items():
        camera.matrix_world = Matrix(matrix)
        bpy.context.view_layer.update()
        scene.render.filepath = str(output / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        recorded[name] = [[float(value) for value in row] for row in camera.matrix_world]
    (output / "frames.json").write_text(json.dumps({
        "matrices": recorded,
        "blender_version": bpy.app.version_string,
        "cycles_device": scene.cycles.device.lower(),
        "cycles_seed": scene.cycles.seed,
    }, indent=2), encoding="utf-8")


def main():
    worker_dir = os.path.dirname(os.path.abspath(__file__))
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    jobs = json.loads(job_file().read_text(encoding="utf-8"))
    for job in jobs:
        try:
            render_job(job)
        except Exception:
            # Keep rendering the rest; the driver records this object as failed.
            message = traceback.format_exc()
            print(message, file=sys.stderr)
            Path(job["output_dir"]).mkdir(parents=True, exist_ok=True)
            (Path(job["output_dir"]) / "error.txt").write_text(message, encoding="utf-8")


if __name__ == "__main__":
    main()
