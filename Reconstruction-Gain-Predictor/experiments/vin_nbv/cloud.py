"""Fused point cloud of one context: VIN-NBV's partial reconstruction, with a normal and a view count per point.

Lengths are in units of the framed object radius R (da3_geometry/hull.py), with the object centred at the origin.
"""
import torch

VOXELS = 192        # voxels across the object diameter 2 R
EXTENT = 2.         # points farther than EXTENT * R from the origin on any axis are depth outliers
TOLERANCE = .02     # a view observes a point if its depth map agrees within this fraction
POINT_SCALE, NORMAL_SCALE = 32767 / EXTENT, 127.


def fuse(points, normals, radius):
    """Voxel downsampling: mean position (units of R) and unit mean normal of the samples in each voxel."""
    points = points / radius
    keep = (points.abs() < EXTENT).all(1)
    points, normals = points[keep], normals[keep]
    normals = torch.nn.functional.normalize(normals, dim=1)
    side = int(EXTENT * VOXELS)
    cell = ((points + EXTENT) * (VOXELS / 2)).long().clamp(0, side - 1)
    _, voxel, count = torch.unique((cell[:, 0] * side + cell[:, 1]) * side + cell[:, 2],
                                   return_inverse=True, return_counts=True)
    total = points.new_zeros(len(count), 6).index_add_(0, voxel, torch.cat((points, normals), 1))
    return total[:, :3] / count[:, None], torch.nn.functional.normalize(total[:, 3:], dim=1), 1 - keep.float().mean()


def visibility(points, depth, masks, poses, intrinsics, radius):
    """Number of context views whose depth map shows the point, at least one (its own source)."""
    count = torch.zeros(len(points), dtype=torch.long, device=points.device)
    height, width = depth.shape[1:]
    for z, mask, pose, (fx, fy, cx, cy) in zip(depth, masks, poses, intrinsics.tolist()):
        camera = (points * radius - pose[:3, 3]) @ pose[:3, :3]
        front = camera[:, 2] > 1e-6
        distance = torch.where(front, camera[:, 2], 1.)
        u, v = fx * camera[:, 0] / distance + cx, fy * camera[:, 1] / distance + cy
        inside = front & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        x, y = (u * width).long().clamp(0, width - 1), (v * height).long().clamp(0, height - 1)
        count += inside & mask[y, x] & ((distance - z[y, x]).abs() < TOLERANCE * z[y, x])
    return count.clamp_min(1)


def pack(points, normals, count):
    """Ten bytes per point."""
    return dict(points=(points * POINT_SCALE).round().short().cpu(),
                normals=(normals * NORMAL_SCALE).round().to(torch.int8).cpu(), count=count.to(torch.uint8).cpu())
