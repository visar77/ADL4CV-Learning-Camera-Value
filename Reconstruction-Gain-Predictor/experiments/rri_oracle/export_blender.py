"""Blender worker: write the world-space triangles of each object's corpus scene. No rendering.

Opens rendered_scene.blend, or rebuilds the scene from the GLB with the recorded normalization.
Run by labels.py: blender --background --factory-startup --python export_blender.py -- <jobs.json>
"""
import json
from pathlib import Path
import sys
import traceback

import bpy
import numpy as np


def open_scene(job):
    if job["blend"]:
        bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["glb"])
    if job["normalization"]:
        if job["normalization"]["method"] != "unit_bounding_radius_v1":
            raise ValueError("Unknown scene normalization")
        scale = job["normalization"]["scale"]
        parent = bpy.data.objects.new("SceneNormalization", None)
        roots = [o for o in bpy.context.scene.objects if o.parent is None]
        bpy.context.scene.collection.objects.link(parent)
        for o in roots:
            o.parent = parent
        parent.location = [-c * scale for c in job["normalization"]["source_center"]]
        parent.scale = (scale,) * 3


def triangles():
    """[T, 3, 3] of everything the renderer would see, with modifiers, armatures and instances applied."""
    bpy.context.view_layer.update()
    graph, parts = bpy.context.evaluated_depsgraph_get(), []
    for instance in graph.object_instances:
        shown = instance.object
        if shown.type != "MESH" or shown.original.hide_render:
            continue
        mesh = shown.to_mesh()
        mesh.calc_loop_triangles()
        points = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", points)
        index = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", index)
        matrix = np.array(instance.matrix_world, np.float64)
        world = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        parts.append(world.astype(np.float32)[index].reshape(-1, 3, 3))
        shown.to_mesh_clear()
    if not sum(map(len, parts)):
        raise ValueError("The scene has no triangles")
    return np.concatenate(parts)


for job in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text()):
    try:
        open_scene(job)
        np.save(job["output"], triangles())
    except Exception:
        Path(job["output"] + ".error").write_text(traceback.format_exc())
