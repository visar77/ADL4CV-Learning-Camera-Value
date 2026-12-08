# Predict gains for new cameras

```bash
python predict.py --checkpoint checkpoints/lvsm.pt \
  --input path/to/request.json --device auto
```

The request contains `context` and `candidates` lists. Each entry has a camera-to-world `pose` (or `transform_matrix`). DINOv2 and LVSM context entries also have an RGB `image` path, resolved relative to the request. Candidate entries can carry an `id`. LVSM and DINOv2 with `prope` or `prope-patches` require a common `camera_angle_x` in radians or per-camera `intrinsics`; other DINOv2 variants do not use intrinsics. If candidate intrinsics are omitted, identical context intrinsics are assumed. Choose `camera_convention` as `blender` (default) or `opencv`. [Example request](../examples/inference_request.json)

The pose-only control accepts the same pose lists and needs only the camera convention. Image backbones load lazily and encode the context once per request. Pass `--lvsm-checkpoint` if the LVSM weight file has moved, or `--dinov2-checkpoint` with the matching DINOv2 snapshot directory. Use `--candidate-batch-size` to control memory.

The JSON output is sorted by `expected_tier`. Each row includes `candidate`, six `probabilities` in tier order, the most likely `tier`, `expected_tier`, and signed `expected_gain_db`.

## Python

```python
from src import GainEstimator

model = GainEstimator("checkpoints/lvsm.pt")
result = model.predict_distribution(
    context_images, context_poses, candidate_poses, camera_angle_x=0.8,
)
gains_db = result.expected_gain_db
```

Both `predict_distribution()` and `predict()` return CPU tensors in input candidate order. `predict()` returns the expected-dB tensor directly. Context images can be file paths, PIL images, RGB/RGBA NumPy arrays, or RGB/RGBA PyTorch tensors in channel-first form. Floating RGB values use the range [0, 1]. Poses can be 4×4 or flattened. Intrinsics can use pixel K matrices or normalized `[fx/W, fy/H, cx/W, cy/H]`. If candidate image dimensions differ, pass `candidate_image_size=(width, height)` when calibration uses pixel coordinates.
