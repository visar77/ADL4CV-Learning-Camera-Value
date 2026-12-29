"""The surface that depth maps of posed views show, what each camera sees of it, and where it must go on unseen.

Cameras are OpenCV camera-to-world matrices with square pixels and a centered image. `focal` is the focal length as a
share of the image width. The object lies around the origin, in world units.
"""
from torch import Tensor
from torch.nn import functional as F
import torch

CELL = 0.04    # Side of the cubes that fuse the depth maps.
RASTER = 64    # Side of a z-buffer in pixels. A cube is about one pixel wide.
MARGIN = 0.08  # Depth behind the front surface that still counts as visible.
JUMP = 0.15    # Neighboring pixels further apart in depth lie on different surfaces.


def project(points: Tensor, cameras: Tensor, focal: float, size: int) -> tuple[Tensor, Tensor, Tensor]:
    """Pixel index [camera,point] in a size x size image, depth, and whether the point is inside the image."""
    rotation, center = cameras[:, :3, :3], cameras[:, :3, 3]
    local = torch.einsum("pi,cij->cpj", points, rotation) - torch.einsum("ci,cij->cj", center, rotation)[:, None]
    z = local[..., 2]
    column, row = ((local[..., k] / z.clamp(min=1e-3) * focal + 0.5) * size for k in (0, 1))
    inside = (z > 0.1) & (column >= 0) & (column < size) & (row >= 0) & (row < size)
    return row.clamp(0, size - 1).long() * size + column.clamp(0, size - 1).long(), z, inside


def facing(points: Tensor, normals: Tensor, cameras: Tensor) -> Tensor:
    """[camera,point]: cosine between the normal and the direction to the camera, negative if seen from behind."""
    return (F.normalize(cameras[:, None, :3, 3] - points[None], dim=-1) * normals[None]).sum(dim=-1)


def surface_points(depth: Tensor, cameras: Tensor, focal: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """World points and normals [view,S,S,3] of depth maps [view,S,S] (0 = none), where there is depth, and where the
    normal is reliable too."""
    size = depth.shape[-1]
    ticks = ((torch.arange(size, device=depth.device) + 0.5) / size - 0.5) / focal
    y, x = torch.meshgrid(ticks, ticks, indexing="ij")
    local = torch.stack((x, y, torch.ones_like(x)), dim=-1) * depth[..., None]
    has = depth > 0
    valid, sides = has.clone(), []
    for axis in (1, 2):
        before, after = local.roll(1, axis), local.roll(-1, axis)
        near = has.roll(1, axis) & has.roll(-1, axis) & ((after - before)[..., 2].abs() < JUMP)
        near.narrow(axis, 0, 1).fill_(False)
        near.narrow(axis, size - 1, 1).fill_(False)
        valid &= near
        sides.append(after - before)
    normals = F.normalize(torch.cross(*sides, dim=-1), dim=-1)
    normals = torch.where((normals * local).sum(dim=-1, keepdim=True) > 0, -normals, normals)  # Toward the camera
    rotation, center = cameras[:, None, None, :3, :3], cameras[:, None, None, :3, 3]
    return (rotation @ local[..., None])[..., 0] + center, (rotation @ normals[..., None])[..., 0], has, valid


def fuse(points: Tensor, normals: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted mean of the points and normals in every cube of side CELL, and the mean weight. Opposite surfaces stay
    apart."""
    axis = normals.abs().argmax(dim=-1)
    side = 2 * axis + (normals.gather(-1, axis[:, None])[:, 0] > 0)
    key = torch.cat(((points / CELL).floor().long(), side[:, None]), dim=1) + 512
    key = ((key[:, 0] * 1024 + key[:, 1]) * 1024 + key[:, 2]) * 1024 + key[:, 3]
    cubes, member = key.unique(return_inverse=True)
    total = torch.zeros(len(cubes), device=points.device).index_add_(0, member, weights).clamp(min=1e-6)

    def mean(values):
        summed = torch.zeros(len(cubes), 3, device=points.device).index_add_(0, member, values * weights[:, None])
        return summed / total[:, None]

    return mean(points), F.normalize(mean(normals), dim=-1), total / member.bincount(minlength=len(cubes))


def _z_buffer(index: Tensor, z: Tensor, use: Tensor) -> Tensor:
    """[camera,RASTER^2]: smallest depth of the used points around every pixel (3 x 3), inf without a point."""
    depth = torch.full((len(z), RASTER ** 2), 1e3, device=z.device)
    depth.scatter_reduce_(1, index, z.masked_fill(~use, 1e3), "amin")
    depth = -F.max_pool2d(-depth.view(-1, 1, RASTER, RASTER), 3, stride=1, padding=1).flatten(1)
    return depth.masked_fill(depth > 1e2, torch.inf)


class Surface:
    """A surface of points with outward normals, and what every camera sees of it.

    holes:    [camera], the share of the object's pixels where the camera looks at the back of a surface. The surface that
              must be in front of it is missing, because no context view shows it.
    straight: [camera,2 * point], how straight the camera sees the front of every point (cosine, 0 if it doesn't), and
              then the back of every point, where the camera looks at a hole.
    """

    def __init__(self, points: Tensor, normals: Tensor, cameras: Tensor, focal: float):
        self.points, self.normals, self.cameras, self.focal = points, normals, cameras, focal
        index, z, inside = project(points, cameras, focal, RASTER)
        toward = facing(points, normals, cameras)
        front, back = (_z_buffer(index, z, inside & side) for side in (toward > 0, toward <= 0))
        self.nearest = torch.minimum(front, back)
        hole = back < front - MARGIN
        self.holes = hole.sum(dim=1) / self.nearest.isfinite().sum(dim=1).clamp(min=1)
        shown = inside & (z <= self.nearest.gather(1, index) + MARGIN)
        behind = shown & hole.gather(1, index)
        self.straight = torch.cat((toward.clamp(min=0) * shown, (-toward).clamp(min=0) * behind), dim=1)

    def sees(self, points: Tensor) -> Tensor:
        """[camera,point]: whether nothing lies in front of other points. Which way they face is not checked."""
        index, z, inside = project(points, self.cameras, self.focal, RASTER)
        return inside & (z <= self.nearest.gather(1, index) + MARGIN)


def unseen_surface(depth: Tensor, masks: Tensor, cameras: Tensor, focal: float, seen: Tensor, side: int = 56,
                   extent: float = 1.1, clear: float = 0.06) -> tuple[Tensor, Tensor]:
    """The part of the object's surface that no depth map shows: points and outward normals.

    A cube of cells is carved with the masks [view,H,W] and the depth maps [view,S,S] of the context views: a cell is empty
    if a view sees background there, or if more views look through it than have their surface there. The rest is closed.
    Its surface cells away from the `seen` points [point,3] are the ones that no context view has seen.
    """
    device, cell = depth.device, 2 * extent / side
    ticks = (torch.arange(side, device=device) + 0.5) * cell - extent
    cells = torch.stack(torch.meshgrid(ticks, ticks, ticks, indexing="ij"), dim=-1).flatten(0, 2)
    index, z, inside = project(cells, cameras, focal, depth.shape[-1])
    surface = depth.flatten(1).gather(1, index)
    wide = F.max_pool2d(masks[:, None].float(), 3, 1, 1)[:, 0]  # Thin parts could get lost to rounding.
    outline = wide.flatten(1).gather(1, project(cells, cameras, focal, masks.shape[-1])[0]) > 0
    on = (surface > 0) & ((z - surface).abs() <= clear)
    through = (surface > 0) & (z < surface - clear)
    filled = ~(inside & ~outline).any(dim=0) & (through.sum(dim=0) <= on.sum(dim=0)) & (cells.norm(dim=-1) < extent)

    solid = filled.view(1, 1, side, side, side).float()
    border = solid * F.max_pool3d(1 - F.pad(solid, (1,) * 6), 3, 1)  # Filled, with an empty cell around it.
    smooth = F.avg_pool3d(F.avg_pool3d(F.pad(solid, (3,) * 6), 3, 1), 3, 1)[0, 0]
    slope = torch.stack((smooth[2:, 1:-1, 1:-1] - smooth[:-2, 1:-1, 1:-1],
                         smooth[1:-1, 2:, 1:-1] - smooth[1:-1, :-2, 1:-1],
                         smooth[1:-1, 1:-1, 2:] - smooth[1:-1, 1:-1, :-2]), dim=-1).flatten(0, 2)
    known = torch.zeros(side ** 3, device=device)
    if len(seen):
        x, y, z = ((seen + extent) / cell).long().clamp(0, side - 1).unbind(-1)
        known[(x * side + y) * side + z] = 1
    known = F.max_pool3d(known.view_as(solid), 5, 1, 2).flatten() > 0  # Within two cells of the seen surface.
    keep = (border.flatten() > 0) & ~known & ~on.any(dim=0) & (slope.norm(dim=-1) > 1e-4)
    return cells[keep], -F.normalize(slope[keep], dim=-1)
