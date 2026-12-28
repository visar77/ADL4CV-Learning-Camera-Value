"""The View Introspection Network of VIN-NBV (arXiv 2505.06219), reimplemented; no code is published.

BASELINES.md lists which choices are the paper's and which are ours where it gives no detail.
"""
import torch
from torch import nn
import torch.nn.functional as F

from baselines.vin_nbv.cloud import NORMAL_SCALE, POINT_SCALE

RENDER = 512        # the paper's projection size, pooled to 256
CHANNELS = 5        # normal (3), view count, depth
CLASSES = 15
DISC = [(y, x) for y in range(-2, 3) for x in range(-2, 3) if y * y + x * x <= 4]
DIRECTIONS = 64     # half planes that approximate the convex hull of the non-empty pixels
FAR = torch.iinfo(torch.int64).max


class Clouds:
    """All context clouds in one block of device memory."""

    def __init__(self, shards, device):
        sizes = torch.tensor([len(s["points"]) for s in shards])
        self.sizes, self.starts = sizes.to(device), (sizes.cumsum(0) - sizes).to(device)
        for name in ("points", "normals", "count"):
            out = torch.empty((int(sizes.sum()), *shards[0][name].shape[1:]), dtype=shards[0][name].dtype, device=device)
            for start, shard in zip((sizes.cumsum(0) - sizes).tolist(), shards):
                out[start:start + len(shard[name])] = shard[name].to(device)
            setattr(self, name, out)
        self.radius = torch.tensor([s["radius"] for s in shards], device=device)

    def gather(self, contexts):
        """Points, normals, counts of the contexts one after the other, and the row each point belongs to."""
        sizes = self.sizes[contexts]
        row = torch.repeat_interleave(torch.arange(len(contexts), device=sizes.device), sizes)
        first = sizes.cumsum(0) - sizes
        index = torch.arange(len(row), device=row.device) - first[row] + self.starts[contexts][row]
        return (self.points[index].float() / POINT_SCALE, self.normals[index].float() / NORMAL_SCALE,
                self.count[index].float(), row)


def shift(image, dy, dx):
    """Move an image by whole pixels and fill the border with FAR."""
    h, w = image.shape[-2:]
    out = torch.full_like(image, FAR)
    out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        image[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def rasterize(points, normals, count, row, poses, intrinsics, side=RENDER):
    """One point per pixel, each point a disc of radius two pixels: features [B, 5, side, side] and the non-empty mask.

    poses are OpenCV camera-to-world matrices in units of the object radius. Normals are turned into the candidate
    camera, the depth is divided by the camera's distance from the object centre, and empty pixels are zero.
    """
    batch = len(poses)
    camera = torch.einsum("ni,nij->nj", points - poses[row, :3, 3], poses[row, :3, :3])
    z = camera[:, 2]
    safe = torch.where(z > 1e-6, z, 1.)
    fx, fy, cx, cy = intrinsics[row].unbind(1)
    u, v = fx * camera[:, 0] / safe + cx, fy * camera[:, 1] / safe + cy
    inside = ((z > 1e-6) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)).nonzero()[:, 0]
    distance = poses[:, :3, 3].norm(dim=1)
    depth = z / distance[row]
    x, y = (u[inside] * side).long().clamp(max=side - 1), (v[inside] * side).long().clamp(max=side - 1)
    # Depth in the upper bits and the point in the lower 32, so the minimum is the frontmost point.
    key = ((depth[inside] * 2 ** 20).long().clamp(0, 2 ** 30) << 32) | inside
    front = torch.full((batch * side * side,), FAR, dtype=torch.int64, device=points.device)
    front.scatter_reduce_(0, (row[inside] * side + y) * side + x, key, "amin")
    front = front.reshape(batch, side, side)
    nearest = front
    for dy, dx in DISC:
        nearest = torch.minimum(nearest, shift(front, dy, dx))
    filled = nearest != FAR
    index = nearest[filled] & 0xffffffff
    turned = torch.einsum("ni,nij->nj", normals[index], poses[row[index], :3, :3])
    values = torch.cat((turned, count[index, None] / 10, depth[index, None]), 1)
    image = points.new_zeros(batch, side, side, CHANNELS)
    image[filled] = values
    return image.permute(0, 3, 1, 2), filled


def emptiness(filled):
    """Image fractions of the empty pixels inside and outside the convex hull of the non-empty pixels."""
    batch, side = len(filled), filled.shape[-1]
    coarse = side // 4
    angle = torch.arange(DIRECTIONS, device=filled.device) * (2 * torch.pi / DIRECTIONS)
    centre = (torch.arange(coarse, device=filled.device) + .5) / coarse
    projected = (angle.sin()[:, None, None] * centre[:, None] + angle.cos()[:, None, None] * centre).flatten(1)
    occupied = F.max_pool2d(filled[:, None].float(), 4).flatten(1) > 0
    support = torch.stack([torch.where(occupied, p, -torch.inf).amax(1) for p in projected], 1)
    hull = torch.ones(batch, coarse * coarse, dtype=torch.bool, device=filled.device)
    for k, p in enumerate(projected):
        hull &= p <= support[:, k, None] + 1e-6
    hull = hull.reshape(batch, coarse, coarse).repeat_interleave(4, 1).repeat_interleave(4, 2)
    return torch.stack(((~filled & hull).float().mean((1, 2)), (~filled & ~hull).float().mean((1, 2))), 1)


def grid_features(image, filled):
    """F_v and F_p: the variance over the non-empty 3x3 neighbours and the features, average-pooled to half size."""
    weight = F.avg_pool2d(filled[:, None].float(), 3, 1, 1)
    mean = F.avg_pool2d(image, 3, 1, 1) / weight.clamp_min(1e-6)
    square = F.avg_pool2d(image.square(), 3, 1, 1) / weight.clamp_min(1e-6)
    variance = (square - mean.square()).clamp_min(0) * filled[:, None]
    return F.avg_pool2d(torch.cat((variance, image), 1), 2)


@torch.no_grad()
def view_features(clouds, contexts, poses, intrinsics, chunk=32):
    """Network inputs [B, 10, 256, 256] and [B, 2] for candidate cameras in corpus units."""
    grids, empties = [], []
    for part in torch.arange(len(contexts), device=contexts.device).split(chunk):
        scaled = poses[part].clone()
        scaled[:, :3, 3] /= clouds.radius[contexts[part], None]
        image, filled = rasterize(*clouds.gather(contexts[part]), scaled, intrinsics[part])
        grids.append(grid_features(image, filled))
        empties.append(emptiness(filled))
    return torch.cat(grids), torch.cat(empties)


class VIN(nn.Module):
    def __init__(self, hidden=256, classes=CLASSES):
        super().__init__()
        layers, width = [], 2 * CHANNELS
        for _ in range(4):
            layers += [nn.Conv2d(width, hidden, 3, 2, 1), nn.GroupNorm(32, hidden), nn.ReLU(inplace=True)]
            width = hidden
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.rank = nn.Sequential(nn.Linear(hidden + 3, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        # CORAL: one shared score and an ordered set of thresholds.
        self.score = nn.Linear(hidden, 1, bias=False)
        self.bias = nn.Parameter(torch.arange(classes - 1, 0, -1).float() / (classes - 1))

    def forward(self, grid, empty, views):
        """Logits of P(class > k), [B, classes - 1]."""
        with torch.autocast(grid.device.type, dtype=torch.bfloat16, enabled=grid.is_cuda):
            view = self.encoder(grid)
        x = torch.cat((view.float(), empty, views[:, None].float() / 10), 1)
        return self.score(self.rank(x)) + self.bias


def coral_loss(logits, labels):
    above = (labels[:, None] > torch.arange(logits.shape[1], device=logits.device)).float()
    return F.binary_cross_entropy_with_logits(logits, above, reduction="none").sum(1).mean()


def expected_class(logits):
    return logits.sigmoid().sum(1)


class RankLabels:
    """Their target: z-scores per number of base views, then classes with equally many training candidates.

    The paper soft-clips the z-scores with tanh first. That is monotone, so it cannot change equal-frequency classes.
    """

    def __init__(self, gains, views, training, classes=CLASSES):
        z = torch.full_like(gains, torch.nan)
        for v in views.unique():
            fit = gains[training][views[training] == v]
            if len(fit) < 2:
                raise ValueError(f"No training candidates with {int(v)} base views.")
            z[views == v] = (gains[views == v] - fit.mean()) / fit.std()
        cuts = torch.quantile(z[training].double(), torch.arange(1, classes, dtype=torch.float64) / classes)
        self.classes = torch.bucketize(z.double(), cuts)
