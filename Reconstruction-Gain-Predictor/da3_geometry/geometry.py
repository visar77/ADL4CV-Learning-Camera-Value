"""Project foreground depth from distinct context views into a candidate camera."""
import numpy as np
import torch

from src.utils.geometry import to_opencv

FIELDS = ("unknown_fraction", "single_view_fraction", "multi_view_fraction",
          "mean_log1p_confidence", "mean_relative_depth_spread")
COLUMNS = [f"{quadrant}.{field}" for quadrant in ("TL", "TR", "BL", "BR") for field in FIELDS]


def cameras(poses, convention):
    return to_opencv(torch.tensor(poses, dtype=torch.float32).reshape(-1, 4, 4), convention).numpy()


def surface_clouds(depth, confidence, masks, poses, intrinsics, stride):
    """Sample each source separately. Keep locally front-facing surface normals."""
    if depth.ndim != 3 or depth.shape != confidence.shape or depth.shape != masks.shape:
        raise ValueError("Depth, confidence and alpha masks must share shape [views,height,width].")
    if len(poses) != len(depth) or len(intrinsics) != len(depth):
        raise ValueError("Each depth map needs its source camera.")
    _, h, w = depth.shape
    yy, xx = np.mgrid[:h:stride, :w:stride]
    clouds = []
    for z, conf, mask, pose, (fx, fy, cx, cy) in zip(depth, confidence, masks, poses, intrinsics):
        z, conf, mask = z[::stride, ::stride], conf[::stride, ::stride], mask[::stride, ::stride]
        xyz = np.stack((((xx + .5) / w - cx) / fx * z,
                        ((yy + .5) / h - cy) / fy * z, z), axis=-1).astype(np.float32)
        valid = mask & np.isfinite(z) & (z > 0) & np.isfinite(conf) & (conf >= 0)
        # One-sided differences. Reject normals spanning an alpha edge or a depth discontinuity.
        center = xyz[:-1, :-1]
        normal = np.cross(xyz[:-1, 1:] - center, xyz[1:, :-1] - center)
        good = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
        good &= (np.abs(z[:-1, 1:] - z[:-1, :-1]) < .1 * z[:-1, :-1])
        good &= (np.abs(z[1:, :-1] - z[:-1, :-1]) < .1 * z[:-1, :-1])
        normal *= np.where((normal * center).sum(-1) > 0, -1., 1.)[..., None]
        rotation = pose[:3, :3]
        clouds.append((center[good] @ rotation.T + pose[:3, 3], normal[good] @ rotation.T,
                       conf[:-1, :-1][good]))
    return clouds


def descriptor(clouds, pose, intrinsics, grid=64, tolerance=.02):
    """Frontmost sample per source per cell, then compare across distinct sources."""
    fx, fy, cx, cy = intrinsics
    cells = grid * grid
    depths = np.full((len(clouds), cells), np.inf, np.float32)
    scores = np.zeros_like(depths)
    for i, (points, normals, confidence) in enumerate(clouds):
        relative = points - pose[:3, 3]
        camera = relative @ pose[:3, :3]
        front = (camera[:, 2] > 1e-6) & ((relative * normals).sum(1) < 0)
        x, y, z = camera[front].T
        u, v = fx * x / z + cx, fy * y / z + cy
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        cell = (v[inside] * grid).astype(int) * grid + (u[inside] * grid).astype(int)
        # Sort by cell then depth so a source can cast only one vote per cell.
        z = z[inside]
        order = np.lexsort((z, cell))
        unique, first = np.unique(cell[order], return_index=True)
        picked = order[first]
        depths[i, unique] = z[picked]
        scores[i, unique] = confidence[front][inside][picked]

    nearest = depths.min(0)
    supported = np.isfinite(depths) & (depths <= nearest * (1 + tolerance))
    counts = supported.sum(0)
    mean_conf = (np.log1p(scores) * supported).sum(0) / np.maximum(counts, 1)
    furthest = np.where(supported, depths, 0).max(0)
    spread = np.zeros(cells, np.float32)
    multi = counts >= 2
    spread[multi] = furthest[multi] / nearest[multi] - 1
    half = grid // 2
    features = []
    for y, x in ((0, 0), (0, half), (half, 0), (half, half)):
        region = np.s_[y:y+half, x:x+half]
        count = counts.reshape(grid, grid)[region]
        conf = mean_conf.reshape(grid, grid)[region][count > 0]
        delta = spread.reshape(grid, grid)[region][count >= 2]
        features.extend(((count == 0).mean(), (count == 1).mean(), (count >= 2).mean(),
                         conf.mean() if conf.size else 0., delta.mean() if delta.size else 0.))
    return torch.tensor(features, dtype=torch.float32)
