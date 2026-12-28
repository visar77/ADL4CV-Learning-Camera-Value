"""Silhouette visual hull of the context views and what a candidate would newly see.

Only context alpha masks and known cameras are used; the candidate image never is.
Cameras are OpenCV camera-to-world matrices with normalized intrinsics (fx, fy, cx, cy)
acting on image coordinates in [0, 1].
"""
import numpy as np

HULL_COLUMNS = (
    "hull_area",                # candidate image fraction covered by the hull silhouette
    "novel_pixel_fraction",     # silhouette pixels whose frontmost hull surface no context sees
    "novel_visible_fraction",   # candidate-visible surface voxels unseen by every context
    "novel_surface_fraction",   # the same count relative to the whole hull surface
    "seen_surface_fraction",    # hull surface seen by at least one context (context-level)
    "candidate_surface_fraction",
    "mean_log1p_seen_views",    # over candidate-visible surface
    "multi_view_fraction",      # candidate-visible surface seen by two or more contexts
    "hull_occupancy",           # occupied fraction of the carving cube (context-level)
    "boundary_fraction",        # occupied voxels touching the cube boundary (framing sanity)
)
GRID = 64            # voxels per cube side
MARGIN = 1.1         # cube half-side relative to the framed bounding radius
IMAGE = 32           # z-buffer side; a surface voxel then spans under one pixel, leaving no holes
TOLERANCE = 3.0      # visibility depth tolerance in voxel sizes


def bounding_radius(poses, intrinsics):
    """Renderer framing (unit_bounding_radius_v1): distance = R / sin(half_fov) * 1.15."""
    distance = np.median(np.linalg.norm(poses[:, :3, 3], axis=1))
    half_fov = np.arctan(.5 / np.median(np.asarray(intrinsics, float)[:, 0]))
    return distance * np.sin(half_fov) / 1.15


def project(points, pose, intrinsics):
    fx, fy, cx, cy = intrinsics
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    safe = np.where(z > 1e-6, z, 1.)
    return fx * camera[:, 0] / safe + cx, fy * camera[:, 1] / safe + cy, z


def dilate(mask):
    padded = np.pad(mask, 1)
    h, w = mask.shape
    return np.any([padded[y:y + h, x:x + w] for y in range(3) for x in range(3)], axis=0)


def carve(masks, poses, intrinsics, grid=GRID):
    """Keep voxels that project inside every (one-pixel dilated) context silhouette."""
    half = MARGIN * bounding_radius(poses, intrinsics)
    axis = ((np.arange(grid) + .5) / grid * 2 - 1) * half
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    occupied = np.ones(len(points), bool)
    for mask, pose, k in zip(masks, poses, intrinsics):
        mask = dilate(np.asarray(mask, bool))
        side_y, side_x = mask.shape
        u, v, z = project(points, pose, k)
        inside = (z > 1e-6) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        px = np.clip((u * side_x).astype(int), 0, side_x - 1)
        py = np.clip((v * side_y).astype(int), 0, side_y - 1)
        occupied &= inside & mask[py, px]
    volume = occupied.reshape(grid, grid, grid)
    padded = np.pad(volume, 1)
    interior = volume.copy()
    for axis_index in range(3):
        for shift in (-1, 1):
            interior &= np.roll(padded, shift, axis_index)[1:-1, 1:-1, 1:-1]
    surface = (volume & ~interior).reshape(-1)
    boundary = np.zeros_like(volume)
    boundary[[0, -1]] = boundary[:, [0, -1]] = boundary[:, :, [0, -1]] = True
    return dict(points=points, occupied=occupied, surface=np.flatnonzero(surface),
                voxel=2 * half / grid, boundary=float((volume & boundary).sum() / max(1, volume.sum())))


def visible(points, pose, intrinsics, voxel, image=IMAGE):
    """Visible mask over points, plus the frontmost point per covered pixel."""
    u, v, z = project(points, pose, intrinsics)
    inside = (z > 1e-6) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    pixel = np.clip((v * image).astype(int), 0, image - 1) * image + np.clip((u * image).astype(int), 0, image - 1)
    depth = np.full(image * image, np.inf)
    np.minimum.at(depth, pixel[inside], z[inside])
    seen = inside & (z <= depth[pixel] + TOLERANCE * voxel)
    index = np.flatnonzero(inside)
    order = np.lexsort((z[index], pixel[index]))
    pixels, first = np.unique(pixel[index][order], return_index=True)
    return seen, pixels, index[order][first]


class ContextHull:
    """Carve once per context; then describe any candidate camera."""

    def __init__(self, masks, poses, intrinsics):
        self.hull = carve(masks, poses, intrinsics)
        self.surface_points = self.hull["points"][self.hull["surface"]]
        counts = np.zeros(len(self.surface_points), int)
        for pose, k in zip(poses, intrinsics):
            counts += visible(self.surface_points, pose, k, self.hull["voxel"])[0]
        self.seen_views = counts

    def features(self, pose, intrinsics):
        h, surface, counts = self.hull, self.surface_points, self.seen_views
        if not len(surface):
            return np.zeros(len(HULL_COLUMNS), np.float32)
        occupied = h["points"][h["occupied"]]
        _, silhouette, _ = visible(occupied, pose, intrinsics, h["voxel"])
        candidate, pixels, front = visible(surface, pose, intrinsics, h["voxel"])
        unseen = counts == 0
        n_visible = max(1, candidate.sum())
        values = (
            len(silhouette) / IMAGE ** 2,
            unseen[front].mean() if len(pixels) else 0.,
            (candidate & unseen).sum() / n_visible,
            (candidate & unseen).sum() / len(surface),
            (~unseen).mean(),
            candidate.sum() / len(surface),
            np.log1p(counts[candidate]).mean() if candidate.any() else 0.,
            (candidate & (counts >= 2)).sum() / n_visible,
            h["occupied"].mean(),
            h["boundary"],
        )
        return np.asarray(values, np.float32)
