# Bounding-box seed showcase

Run from `ObjaverseRenderer/`:

```bash
python demo/demo_random_bb_init/showcase_point_cloud.py --object "Crate"
python demo/demo_random_bb_init/showcase_multiple_objects.py --objects Crate Table
python demo/demo_random_bb_init/showcase_multiple_objects.py   # every object under views/
```

The object must already have rendered views in `views/<object-id>/`. The script
imports the GLB in Blender, writes the bounding-box seed with the same function
the pipeline uses, and places it in the same frame as the views. Scenes with
normalization enabled use the normalized frame.

Outputs are in `runs/<object-id>/`:

- `points3d.ply`: the 50,000-point seed cloud.
- `renders/test_XXX.png`: one render per held-out test view, showing the object
  and the seed points.
- `turntable.gif`: a 60-frame, 360-degree view from afar, with the same camera
  path as `demo_pipeline/render_gif.py`. The seed points are larger and the
  background is dark so the cloud is visible at that distance.
- `showcase.blend`: the object, the seed points, an orange wireframe box at the
  object's tight bounds, and one camera per test view.

The orange box is the tight axis-aligned bounds of the object's vertices in the
normalized frame. The points keep the seed's gray colors.

`showcase_multiple_objects.py` renders these outputs for each object. It keeps
going if one object fails and lists the failures at the end.

Use `--blender` for a Blender executable that is not on `PATH`. Rendering uses the
settings in the object's `_worker_config.json`.
