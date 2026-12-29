"""The rough shape that the object masks of posed views leave over, and which cameras see its surface."""
import math

from torch import Tensor
from torch.nn import functional as F
import torch

RESOLUTION = 20  # Cells along a side of the cube.


def carve_hull(masks: Tensor, cameras: Tensor, intrinsics: tuple, extent: float, points: int = 256
               ) -> tuple[Tensor, Tensor, Tensor]:
    """Filled cells [G,G,G] of the cube from -extent to extent, and at most `points` surface points with outward normals.

    masks: [view,H,W] bool. cameras: [view,4,4] OpenCV camera-to-world. intrinsics: normalized fx, fy, cx, cy.
    A cell is filled if its center lies on the object in every view.
    """
    fx, fy, cx, cy = intrinsics
    ticks = torch.linspace(-extent, extent, RESOLUTION, device=cameras.device)
    cells = torch.stack(torch.meshgrid(ticks, ticks, ticks, indexing="ij"), dim=-1).flatten(0, 2)
    local = (cells[None] - cameras[:, None, :3, 3]) @ cameras[:, :3, :3]
    z = local[..., 2].clamp(min=1e-4)
    at = 2 * torch.stack((fx * local[..., 0] / z + cx, fy * local[..., 1] / z + cy), dim=-1) - 1
    share = F.grid_sample(masks[:, None].float(), at[:, :, None], mode="bilinear", padding_mode="zeros",
                          align_corners=False)[:, 0, :, 0]
    filled = ((share > 0.5) & (local[..., 2] > 0.1)).all(dim=0)
    if filled.sum() < 8:  # Thin objects can miss all cell centers.
        filled = torch.zeros_like(filled)
        filled[share.mean(dim=0).topk(64).indices] = True

    solid = filled.view(1, 1, *[RESOLUTION] * 3).float()
    smooth = F.avg_pool3d(solid, 3, stride=1, padding=1)
    surface = (solid > 0.5) & (smooth < 0.999)
    if surface.sum() < 4:
        surface = solid > 0.5
    padded = F.pad(smooth, (1,) * 6)[0, 0]
    slope = torch.stack((padded[2:, 1:-1, 1:-1] - padded[:-2, 1:-1, 1:-1],
                         padded[1:-1, 2:, 1:-1] - padded[1:-1, :-2, 1:-1],
                         padded[1:-1, 1:-1, 2:] - padded[1:-1, 1:-1, :-2]), dim=-1).flatten(0, 2)
    chosen = surface.flatten().nonzero()[:, 0]
    if len(chosen) > points:
        chosen = chosen[torch.linspace(0, len(chosen) - 1, points, device=chosen.device).long()]
    return solid[0, 0] > 0.5, cells[chosen], F.normalize(-slope[chosen], dim=-1, eps=1e-6)


def hull_visibility(filled: Tensor, points: Tensor, normals: Tensor, centers: Tensor, extent: float) -> Tensor:
    """[camera,point]: True where the hull doesn't block the line from a surface point to a camera center.

    Rays move in half cells. They start one cell above the surface plus two cells along the ray, and are blocked by two
    steps inside the hull. Otherwise the coarse cells around a point would hide it. Whether the surface faces the camera
    is not checked here.
    """
    size = len(filled)
    cell = 2 * extent / (size - 1)
    toward = F.normalize(centers[:, None] - points[None], dim=-1)
    steps = 2 + 0.5 * torch.arange(math.ceil(2 * math.sqrt(3) * (size - 1)), device=points.device)  # The cube's diagonal
    at = (points + cell * normals)[None, :, None] + cell * steps[:, None] * toward[:, :, None]
    index = ((at + extent) / cell).round().long()
    inside = ((index >= 0) & (index < size)).all(dim=-1)
    x, y, z = index.clamp(0, size - 1).unbind(-1)
    return (filled[x, y, z] & inside).sum(dim=-1) < 2
