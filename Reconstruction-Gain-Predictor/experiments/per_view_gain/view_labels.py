"""PSNR gain of every action on each of the 14 test views, and the 14 test cameras.

Order of the views: the eight cube corners, then the six cube faces (ObjaverseRenderer/sampling.py). The cameras are
the same for all objects. Run this file to write <data>/view-gains.pt and to check the labels:
  - the mean over the 14 views equals the gain of the manifest for every action;
  - view k really is camera k: a candidate helps the test views near it most, so among the cameras of its group
    (corners or faces) the one whose closeness to the candidate explains the gains of view k best must be camera k.
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("FASTGS_IJKL_DATA", str(ROOT / "data/fastgs-ijkl-full"))
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/fastgs_ijkl_split"), str(ROOT.parent / "ObjaverseRenderer")]

import numpy as np
import torch

import face_views
import run
from src.data.records import context_key
from src.utils.file_io import atomic_save
from src.utils.geometry import to_opencv

VIEWS = 14
CORNERS = 8
FILE = run.DATA / "view-gains.pt"


def identity(samples):
    return [f"{s.scene_id}\x1f{s.experiment_id}\x1f{s.candidate_id}" for s in samples]


def test_cameras():
    """[14, 4, 4] OpenCV camera-to-world matrices, equal for every object of the corpus."""
    first, count = None, 0
    for path in sorted((ROOT / "data/fastgs-all/hf").glob("*/current/views/*/global_transforms/transforms_test.json")):
        manifest = json.loads(path.read_text())
        corners = np.array([f["transform_matrix"] for f in manifest["frames"]])
        if first is None:
            first = np.concatenate((corners, face_views.planned_cameras(manifest)["faces"]))
        if not np.allclose(corners, first[:CORNERS], atol=1e-5):
            raise ValueError(f"{path} has other test cameras.")
        count += 1
    if not count:
        raise FileNotFoundError("No transforms_test.json found under data/fastgs-all/hf")
    print(f"test cameras agree for {count} objects")
    return to_opencv(torch.tensor(first, dtype=torch.float32), "blender")


def psnr(result, key):
    out = []
    for block, views in (("metrics", CORNERS), ("face_metrics", VIEWS - CORNERS)):
        scores = result[block][key]["per_view"]
        if sorted(scores) != [f"{k:05d}" for k in range(views)]:
            raise ValueError(f"Unexpected test views {sorted(scores)}")
        out += [scores[f"{k:05d}"]["PSNR"] for k in range(views)]
    return np.array(out)


def view_gains(samples):
    out, results, path = np.empty((len(samples), VIEWS), np.float32), None, None
    for i, s in enumerate(samples):
        source = Path(s.source_results)
        source = source if source.is_absolute() else run.DATA / source
        if source != path:
            path, results = source, json.loads(source.read_text())
        if (results["experiment_id"], ) != (s.experiment_id, ):
            raise ValueError(f"{source} belongs to another experiment.")
        out[i] = psnr(results, s.candidate_id) - psnr(results, "base")
    return torch.from_numpy(out)


def best_matching_camera(samples, gains, cameras):
    """[14] camera of the same group whose closeness to the candidate correlates best with the gains of each view.

    Both sides are centred within the context, so neither the context nor the camera's average place matters."""
    _, group = np.unique([str(context_key(s)) for s in samples], return_inverse=True)
    count = np.bincount(group)[:, None]
    centre = lambda x: x - (np.stack([np.bincount(group, c) for c in x.T], 1) / count)[group]
    candidates = np.array([s.candidate_pose for s in samples]).reshape(-1, 4, 4)[:, :3, 3]
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    closeness = centre(unit(candidates) @ unit(cameras[:, :3, 3].numpy()).T)
    g = centre(gains.double().numpy())
    g -= g.mean(1, keepdims=True)  # what is special about this view
    correlation = (g.T @ closeness) / np.linalg.norm(g, axis=0)[:, None] / np.linalg.norm(closeness, axis=0)
    correlation[:CORNERS, CORNERS:] = correlation[CORNERS:, :CORNERS] = -np.inf
    return correlation


def load(samples):
    data = torch.load(FILE, weights_only=True)
    if data["identity"] != identity(samples):
        raise ValueError(f"{FILE} was made for other actions.")
    return data["gains"], data["cameras"]


def main():
    samples = run.load_actions(run.DATA / "view14.jsonl")
    cameras, gains = test_cameras(), view_gains(samples)
    error = (gains.mean(1) - run.signed_gains(samples)).abs().max()
    print(f"{len(samples)} actions; largest difference between the 14-view mean and the manifest {error:.1e} dB")
    if error > 1e-3 or not torch.isfinite(gains).all():
        raise ValueError("The per-view gains do not reproduce the manifest.")
    correlation = best_matching_camera(samples, gains, cameras)
    match = correlation.argmax(1)
    print("best matching camera per view:", match.tolist())
    print("correlation with its own camera:", np.diag(correlation).round(2).tolist())
    if (match != np.arange(VIEWS)).any():
        raise ValueError("The stored view order does not match the cameras.")
    train = gains[run.split_indices(samples)[0]["train"]]
    print("training gains, quantiles 0, .1, 1, 50, 99, 99.9, 100 %:",
          np.quantile(train.numpy(), [0, .001, .01, .5, .99, .999, 1]).round(2).tolist())
    atomic_save(dict(identity=identity(samples), gains=gains, cameras=cameras), FILE)
    print(f"Wrote {FILE}")


if __name__ == "__main__":
    main()
