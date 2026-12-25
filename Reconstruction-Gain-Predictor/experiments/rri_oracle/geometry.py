"""Exact depth of a triangle mesh in known cameras, and Chamfer distances to the visible surface."""
import torch

VOXELS = 256         # the reference surface keeps one point per voxel, across the longest side of the object
REFERENCE = 100000   # at most this many reference points per object; a random subset would add noise to the RRI
PAIRS = 2 ** 24      # triangle-pixel tests per chunk


def depth_map(triangles, pose, focal, side):
    """[side, side] camera-space z of the nearest triangle at every pixel centre, inf where there is none.

    pose is an OpenCV camera-to-world matrix; focal is relative to the image side, the principal point is central.
    """
    camera = (triangles - pose[:3, 3]) @ pose[:3, :3]
    z = camera[..., 2]
    if not (z > 1e-6).all():
        raise ValueError("Geometry reaches behind the camera.")
    pixel = (focal * camera[..., :2] / z[..., None] + .5) * side - .5  # pixel centres are integers
    low = pixel.amin(1).ceil().long().clamp(min=0)
    high = pixel.amax(1).floor().long().clamp(max=side - 1)
    extent = (high - low + 1).clamp(min=0)
    a, b, c = pixel.unbind(1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    count = extent[:, 0] * extent[:, 1] * (area != 0)
    keep = count.nonzero()[:, 0]
    depth = torch.full((side * side,), torch.inf, device=triangles.device)
    ends = count[keep].cumsum(0)
    start = 0
    while start < len(keep):
        used = ends[start - 1] if start else 0
        stop = max(start + 1, int(torch.searchsorted(ends, used + PAIRS, right=True)))
        t = keep[start:stop]
        n = count[t]
        row = torch.repeat_interleave(torch.arange(len(t), device=t.device), n)
        offset = torch.arange(len(row), device=t.device) - (n.cumsum(0) - n)[row]
        t = t[row]
        x, y = low[t, 0] + offset % extent[t, 0], low[t, 1] + offset // extent[t, 0]
        # Relative to the first corner, so single precision suffices.
        px, py = x - a[t, 0], y - a[t, 1]
        ux, uy, vx, vy = b[t, 0] - a[t, 0], b[t, 1] - a[t, 1], c[t, 0] - a[t, 0], c[t, 1] - a[t, 1]
        wb, wc = (px * vy - py * vx) / area[t], (ux * py - uy * px) / area[t]
        wa = 1 - wb - wc
        hit = (wa >= -1e-5) & (wb >= -1e-5) & (wc >= -1e-5)
        inverse = wa / z[t, 0] + wb / z[t, 1] + wc / z[t, 2]  # 1/z is linear in the image
        depth.scatter_reduce_(0, (y * side + x)[hit], 1 / inverse[hit], "amin")
        start = stop
    return depth.reshape(side, side)


def back_project(depth, pose, focal):
    side = len(depth)
    y, x = torch.isfinite(depth).nonzero().unbind(1)
    z = depth[y, x]
    rays = torch.stack((((x + .5) / side - .5) / focal, ((y + .5) / side - .5) / focal, torch.ones_like(z)), 1)
    return (rays * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def reference_surface(views, seed=77):
    """Evenly spaced points on the surface that at least one of the views sees."""
    points = torch.cat(views)
    low = points.amin(0)
    size = (points.amax(0) - low).max() / VOXELS
    cell = ((points - low) / size).long()
    _, voxel, count = torch.unique((cell[:, 0] * 1024 + cell[:, 1]) * 1024 + cell[:, 2], return_inverse=True, return_counts=True)
    # The sample closest to the voxel mean, so that reference points lie on the surface.
    mean = points.new_zeros(len(count), 3).index_add_(0, voxel, points - low) / count[:, None]
    distance = (points - low - mean[voxel]).norm(dim=1)
    best = distance.new_full((len(count),), torch.inf).scatter_reduce_(0, voxel, distance, "amin")
    first = torch.full((len(count),), len(points), device=points.device)
    index = (distance == best[voxel]).nonzero()[:, 0]
    first.scatter_reduce_(0, voxel[index], index, "amin")
    if len(first) > REFERENCE:
        first = first[torch.randperm(len(first), generator=torch.Generator().manual_seed(seed))[:REFERENCE].to(first.device)]
    return points[first]


def nearest(reference, points):
    """Exact distance of every reference point to its nearest point, with a KD-tree on the CPU.

    Comparing all pairs instead took almost six hours for 200 objects on the GPU.
    """
    if not len(points):
        return reference.new_full((len(reference),), torch.inf)
    from scipy.spatial import cKDTree
    distance, _ = cKDTree(points.cpu().numpy()).query(reference.cpu().numpy(), workers=-1)
    return torch.from_numpy(distance).to(reference)


def nearest_all_pairs(reference, points, chunk=1024):
    """The same by comparing all pairs, as a check in the tests."""
    return torch.cat([torch.cdist(r, points, compute_mode="donot_use_mm_for_euclid_dist").amin(1)
                      for r in reference.split(chunk)])


def observed(reference, depth, pose, focal, slack=1e-3, slope=.02):
    """Which reference points this camera sees: not behind the depth map, allowing for its slope between pixels.

    slack and slope are fractions of the depth.
    """
    side = len(depth)
    camera = (reference - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    pixel = ((focal * camera[:, :2] / z[:, None] + .5) * side).long()
    inside = ((pixel >= 0) & (pixel < side)).all(1)
    x, y = pixel.clamp(0, side - 1).unbind(1)
    finite = torch.where(torch.isfinite(depth), depth, -torch.inf)
    around = torch.nn.functional.max_pool2d(finite[None, None], 3, 1, 1)[0, 0][y, x]
    own = finite[y, x]
    limit = torch.where(torch.isfinite(own), torch.minimum(around, own * (1 + slope)), around)
    return inside & (z <= limit * (1 + slack))


def improvements(distances, contexts):
    """CD(base), CD(base + candidate) per (base cameras, candidate) from the per-camera reference distances.

    Noise-free depth puts every captured point on the surface, so the capture-to-surface half of the Chamfer distance
    is zero and only the surface-to-capture half remains.
    """
    out = []
    for base, candidate in contexts:
        covered = torch.stack([distances[c] for c in base]).amin(0)
        out.append((covered.mean(), torch.minimum(covered, distances[candidate]).mean()))
    return torch.tensor(out, dtype=torch.float64)
