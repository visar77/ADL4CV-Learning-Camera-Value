"""Numbers on what is still unknown about the shape of an object, for TwoShapeNet.

The context images leave two answers to the question where the object is:
- The outer shape is everything that the outlines of all context images allow. A reconstruction can put something anywhere
  in it.
- The inner shape is the part of it that the depth maps don't look through, the best guess of the true object.
The space between them is probably empty, but no outline says so. Stray geometry ("ghosts") can survive there, above all if
few views look through it, or if all of them see the same color behind it. A new camera removes the ghosts that it sees in
front of the empty background, and those in front of a surface with another color.

All numbers are areas, angles, volumes and colors. None of them names a camera, and no candidate or test image is used.
"""
import math

from torch import Tensor
from torch.nn import functional as F
import torch

from src.data.surface_numbers import SOFT, TESTS
from src.utils.surface import project

GRID, EXTENT = 72, 1.05  # Cells along the cube around the object, and half its side. The objects fit into a radius of 1.
CELL = 2 * EXTENT / GRID
RASTER = 48              # Side of the images in which surfaces and ghosts are counted
MARGIN = 0.06            # Distance to a surface that still counts as on it. The depth error is about 0.03.
SAME_COLOR = 0.08        # Spread of the colors behind a ghost (0 to 1) up to which it can fool all views
COLOR_SIZE = 128         # Side of the images of image_colors()
COSTS = 4                # Weights of a surface pixel: 1, squared brightness, contrast to the mean color, gradient
STATIC, CHANGE = 5, 4    # Sums that are the same for all candidates, and sums that depend on the candidate
SURFACE = COSTS * (STATIC + CHANGE + 2)
GHOSTS = 4 * 5           # Four ways to say which ghosts survive, with five numbers each
SHAPE_NUMBERS = 2 * SURFACE + GHOSTS + 1
CANDIDATE_NUMBERS = 46
TEXTURE_NUMBERS = 13     # Of an image. A view set has their mean and spread.
OVERALL_NUMBERS = CANDIDATE_NUMBERS + 2 * TEXTURE_NUMBERS


# ---------------------------------------------------------------- Images


def _slopes(rgb: Tensor, alpha: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Brightness, gradient, Laplacian, and the pixels [image,H,W] away from the outline, which only shows the background."""
    gray = (rgb * rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(dim=1)
    gradient = torch.stack(torch.gradient(gray, dim=(1, 2))).norm(dim=0)
    kernel = rgb.new_tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])[None, None]
    laplacian = F.conv2d(gray[:, None], kernel, padding=1)[:, 0].abs()
    cross = rgb.new_tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])[None, None]
    inner = (alpha[:, None] > 0).float()
    for _ in range(2):
        inner = (F.conv2d(inner, cross, padding=1) > 4.5).float()
    return gray, gradient, laplacian, inner[:, 0] > 0


def image_colors(rgba: Tensor) -> Tensor:
    """[image,COLOR_SIZE,COLOR_SIZE,5] of RGBA images [image,4,H,W] in [0, 1]: color times alpha, alpha, and the root of the
    mean gradient inside the object, in steps of 1/255."""
    if rgba.shape[-1] != rgba.shape[-2] or rgba.shape[-1] % COLOR_SIZE:
        raise ValueError(f"The images must be square, with a side that is a multiple of {COLOR_SIZE} pixels.")
    color = rgba[:, :3] * rgba[:, 3:]
    _, gradient, _, inner = _slopes(color, rgba[:, 3])
    values = torch.cat((color, rgba[:, 3:], (gradient * inner)[:, None], inner[:, None].float()), dim=1)
    values = F.avg_pool2d(values, rgba.shape[-1] // COLOR_SIZE)
    texture = (values[:, 4:5] / values[:, 5:].clamp(min=1e-3)).sqrt()
    values = torch.cat((values[:, :4], texture), dim=1).clamp(0, 1).permute(0, 2, 3, 1)
    return (values * 255 + 0.5).floor() / 255


def texture_numbers(rgba: Tensor) -> Tensor:
    """[image,TEXTURE_NUMBERS] of RGBA images [image,4,H,W] in [0, 1].

    Shares of the object and of its outline, mean and 90% quantile of the gradient, mean and 95% quantile of the Laplacian,
    mean color, spread of the brightness, spread of the color, saturation, share of strong gradients, mean square of the
    whole image, share of bright pixels.
    """
    masks = rgba[:, 3] > 0
    rgb = rgba[:, :3] * masks[:, None]
    gray, gradient, laplacian, inner = _slopes(rgb, rgba[:, 3])
    numbers = rgba.new_zeros(len(rgba), TEXTURE_NUMBERS)
    for i, (mask, core) in enumerate(zip(masks, inner)):
        numbers[i, 0] = mask.float().mean()
        numbers[i, 1] = 1 - core.sum() / mask.sum().clamp(min=1)
        if core.sum() <= 20:
            continue
        slope, bend, light, color = gradient[i][core], laplacian[i][core], gray[i][core], rgb[i][:, core]
        numbers[i, 2:] = torch.stack((
            slope.mean(), slope.quantile(0.9), bend.mean(), bend.quantile(0.95), color.mean(), light.std(),
            color.std(dim=1).mean(), (color.amax(dim=0) - color.amin(dim=0)).mean(), (slope > 0.05).float().mean(),
            rgb[i].square().mean(), (light > 0.9).float().mean()))
    return numbers


# ---------------------------------------------------------------- Shapes


def cell_grid(device) -> Tensor:
    """Centers [cell,3] of the cells of a ball around the object."""
    ticks = (torch.arange(GRID, device=device) + 0.5) * CELL - EXTENT
    cells = torch.cartesian_prod(ticks, ticks, ticks)
    return cells[cells.norm(dim=-1) < EXTENT]


def nearest_cells(index: Tensor, z: Tensor, use: Tensor, raster: int) -> tuple[Tensor, Tensor]:
    """[camera,pixel]: depth of the nearest used cell (1000 without one), and which cell it is (-1 without one)."""
    empty = (1 << 62) - 1
    key = (z * 65536).long() * (1 << 24) + torch.arange(z.shape[1], device=z.device)  # Depth first, then the cell
    nearest = torch.full((len(z), raster ** 2), empty, device=z.device)
    nearest.scatter_reduce_(1, index, key.masked_fill(~use, empty), "amin")
    none = nearest == empty
    return ((nearest >> 24).float() / 65536).masked_fill(none, 1e3), (nearest & ((1 << 24) - 1)).masked_fill(none, -1)


def outer_shape(alpha: Tensor, cells: Tensor, cameras: Tensor, focal: float, chunk: int = 1 << 20) -> tuple[Tensor, Tensor]:
    """The cells that all outlines [view,S,S] allow, and the share of this volume that each outline alone cuts away. Works on
    parts of the cells, because all of them in every view can need more memory than a GPU has."""
    def count(outlines):
        """[cell]: outlines that rule a cell out, and [view]: cells that only this outline rules out."""
        counts, alone = [], torch.zeros(len(outlines), dtype=torch.long, device=cells.device)
        for part in cells.split(chunk):
            out = ~outlines.gather(1, project(part, cameras, focal, alpha.shape[-1])[0])
            counts.append(out.sum(dim=0))
            alone += (out & (counts[-1] == 1)).sum(dim=1)
        return torch.cat(counts), alone

    outside, alone = count(alpha.flatten(1) > 0)
    if (outside == 0).sum() < 200:  # Thin objects slip between the cells.
        outside, alone = count(F.max_pool2d(alpha[:, None], 3, 1, 1).flatten(1) > 0)
    outer = outside == 0
    if outer.sum() < 20:
        outer = (len(alpha) - outside).float() / len(alpha) > 0.8
    if outer.sum() < 20:
        outer = cells.norm(dim=-1) < 0.3
    return outer, alone / outer.sum()


def in_box(cells: Tensor, box: Tensor, side: float) -> Tensor:
    """Which cells of this side lie in a box, given by two corners [2,3]."""
    return ((cells > box[0] - side / 2) & (cells < box[1] + side / 2)).all(dim=-1)


def _saved(part: Tensor, whole: Tensor) -> Tensor:
    """log(before / after) of an error of which `part` goes away."""
    return -(1 - (part / whole.clamp(min=1e-6)).clamp(0, 0.98)).log()


def _soft(angle: Tensor) -> Tensor:
    return 1 - (-angle / SOFT).exp()


def _directions(cameras: Tensor) -> Tensor:
    return F.normalize(cameras[:, :3, 3], dim=-1)


class TwoShapes:
    """Both shapes of one view set, as cells, and what every camera sees of them. "Targets" are the test views and then the
    candidates. All colors are [R, G, B, gradient]."""

    def __init__(self, images: Tensor, depth: Tensor, context: Tensor, candidates: Tensor, tests: Tensor, focal: float,
                 cells: Tensor, *, fine: float = 1.0, box: Tensor | None = None, shape: Tensor | None = None,
                 cuts: Tensor | None = None):
        """images: image_colors() of the context views. depth: their depth maps [view,S,S], 0 for none. context, candidates,
        tests: OpenCV camera-to-world matrices of cameras that look at the origin. cells: cell_grid().

        fine: the cells are this much smaller than CELL. Images and margins get finer with them.
        box: the outer shape ends at this box, two corners [2,3].
        shape: [cell], an inner shape from elsewhere. It replaces the depth maps.
        cuts: of outer_shape(), if the cells don't cover all that a single outline allows."""
        self.images, self.context, self.candidates, self.tests = images, context, candidates, tests
        self.cell, self.raster, self.margin = CELL / fine, round(RASTER * fine), MARGIN / fine
        if box is None:
            outer, own_cuts = outer_shape(images[..., 3], cells, context, focal)
        else:
            outer = in_box(cells, box, self.cell)
            inside, own_cuts = outer_shape(images[..., 3], cells[outer], context, focal)
            outer[outer.clone()] = inside
        self.cuts = own_cuts if cuts is None else cuts
        self.cells = cells[outer]
        count, targets = len(self.cells), TESTS + len(candidates)

        # What every context view shows at every cell, and whether it looks through the cell
        index = project(self.cells, context, focal, images.shape[1])[0]
        color, cover, texture = images.flatten(1, 2).gather(1, index[..., None].expand(-1, -1, 5)).split((3, 1, 1), dim=-1)
        self.looks = torch.cat((color / cover.clamp(min=0.05), texture), dim=-1).clamp(max=1)  # [view,cell,4]
        if shape is None:
            index, z, _ = project(self.cells, context, focal, depth.shape[-1])
            surface = depth.flatten(1).gather(1, index)
            self.free = (surface > 0) & (z - surface < -self.margin)
            on = (surface > 0) & ((z - surface).abs() <= self.margin)
            self.inner = self.free.sum(dim=0) <= on.sum(dim=0)
        else:
            self.inner = shape[outer]
        if self.inner.sum() < 20:
            self.inner = torch.ones_like(self.inner)
        if shape is not None:
            index, z, _ = project(self.cells, context, focal, self.raster)
            surface = nearest_cells(index, z, self.inner.expand_as(z), self.raster)[0].gather(1, index)
            self.free, on = z < surface - self.margin, (z <= surface + self.margin) & self.inner
        self.through = self.free.sum(dim=0)

        cameras = torch.cat((tests, candidates, context))
        self.index, self.z, _ = project(self.cells, cameras, focal, self.raster)
        self.outer_front = nearest_cells(self.index, self.z, torch.ones_like(self.z, dtype=torch.bool), self.raster)
        self.inner_front = nearest_cells(self.index[:targets], self.z[:targets], self.inner.expand(targets, count),
                                         self.raster)
        self.sees_inner = on & self.inner  # [view,cell]: which context view sees which cell of a shape
        self.sees_outer = self._reaches(self.outer_front[0], slice(targets, None))

        full = images[..., 3] > 0.5
        known = images[..., [0, 1, 2, 4]][full] if full.any() else images.new_zeros(1, 4)
        self.mean = known.mean(dim=0)
        self.contrast = (known[:, :3] - self.mean[:3]).square().mean()
        self.brightness = known[:, :3].square().mean()
        self.closest = (_directions(context) @ _directions(cameras[:targets]).T).argsort(dim=0, descending=True)

    def _reaches(self, nearest: Tensor, cameras: slice) -> Tensor:
        """[camera,cell]: whether nothing of a shape, given by its nearest_cells() depth, lies in front of a cell."""
        return self.z[cameras] <= nearest[cameras].gather(1, self.index[cameras]) + self.margin

    def _look(self, views: Tensor, target: int) -> Tensor:
        """[cell,4]: the looks from the context view closest to the target, among those marked in views [view,cell]."""
        order = self.closest[:, target]
        return self.looks[order[views[order].float().argmax(dim=0)], torch.arange(len(self.cells), device=views.device)]

    def surface(self, seen: Tensor, front: tuple[Tensor, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
        """[candidate,14,SURFACE]: what is unseen or badly seen of a shape in the test views, and what the candidate fixes.

        A pixel counts by its area, brightness, contrast and texture, because an error on a dark, uniform surface costs
        little PSNR. seen: [view,cell]. front: nearest_cells() of the shape.
        Also returns the pixels that show the shape [14,pixel], their looks, and the cells that the candidates see.
        """
        M, nearest, count = len(self.candidates), front[0], seen.sum(dim=0)
        shown, cell = front[1][:TESTS] >= 0, front[1][:TESTS].clamp(min=0)  # [14,pixel]
        unseen, single = (count == 0)[cell] & shown, (count == 1)[cell] & shown
        looks = torch.stack([self._look(seen, t)[cell[t]] for t in range(TESTS)])
        looks = torch.where(unseen[..., None], self.mean, looks)
        points = self.cells[cell]
        to_test = F.normalize(self.tests[:, None, :3, 3] - points, dim=-1)

        def angles(cameras, visible):
            """[camera,14,pixel]: angle to the test view, pi where the camera doesn't see the cell."""
            cosine = torch.stack([(to_test * F.normalize(center - points, dim=-1)).sum(dim=-1)
                                  for center in cameras[:, :3, 3]])
            return cosine.clamp(-1, 1).acos().masked_fill(~visible, math.pi)

        before = angles(self.context, seen[:, cell])
        before = torch.cat((before, torch.full_like(before[:1], math.pi).expand(2, -1, -1)))
        first, second = before.topk(2, dim=0, largest=False).values
        reveals = self._reaches(nearest, slice(TESTS, TESTS + M))
        new = angles(self.candidates, reveals[:, cell])

        costs = shown * torch.stack((
            torch.ones_like(first), torch.where(unseen, self.brightness, looks[..., :3].square().mean(dim=-1)),
            torch.where(unseen, self.contrast, (looks[..., :3] - self.mean[:3]).square().mean(dim=-1)), looks[..., 3]))
        static = torch.stack((torch.ones_like(first), unseen.float(), single.float(), _soft(first), _soft(second)))
        change = torch.stack(((unseen & reveals[:, cell]).float(), (single & reveals[:, cell]).float(),
                              _soft(first) - _soft(torch.minimum(first, new)),
                              _soft(second) - _soft(torch.minimum(torch.maximum(first, new), second))))
        static = torch.einsum("stp,ktp->tsk", static, costs) / self.raster ** 2
        change = torch.einsum("smtp,ktp->mtsk", change, costs).clamp(min=0) / self.raster ** 2
        numbers = torch.cat((static.expand(M, -1, -1, -1).flatten(2).sqrt(), change.flatten(2).sqrt(),
                             _saved(change[:, :, 0], static[:, 1] + 0.05 * static[:, 0]),
                             _saved(change[:, :, 2], static[:, 3])), dim=-1)
        return numbers, (shown, looks, reveals)

    def ghosts(self, shown: Tensor, looks: Tensor) -> tuple[Tensor, list[Tensor], Tensor]:
        """What stray geometry could cover in the test views, and how much of that the candidate removes.

        shown, looks: from surface() of the inner shape. Returns [candidate,14,GHOSTS], twelve numbers [candidate] on the
        volume of the ghosts, and the spread [cell] of the colors behind every cell.
        """
        M, inner_depth = len(self.candidates), self.inner_front[0]
        ghost, through = ~self.inner, self.through

        # How wrong every cell would look in every test view if it lies in front of what is really there, [14,cell]
        background = looks[..., :3] * shown[..., None]
        wrong = torch.stack([(self._look(self.free, t)[:, :3] - background[t][self.index[t]]).square().mean(dim=-1)
                             for t in range(TESTS)])
        wrong = wrong * (self.z[:TESTS] < inner_depth[:TESTS].gather(1, self.index[:TESTS]) - self.margin)

        # Views that look through a ghost onto the same color can't tell that it is there.
        weight, colors = self.free.float()[..., None], self.looks[..., :3]
        total, squares = (colors * weight).sum(dim=0), (colors.square() * weight).sum(dim=0)

        def spread(total, squares, count):
            return (squares / count - (total / count).square()).clamp(min=0).mean(dim=-1)

        def fools(variance):
            return (-variance / (2 * SAME_COLOR ** 2)).exp()

        behind_spread = spread(total, squares, through.clamp(min=1)[:, None])

        # The candidate sees a ghost in front of the empty background, or passes it and sees a surface behind it.
        index, z = (values[TESTS:TESTS + M] for values in (self.index, self.z))
        depth, cell = (values[TESTS:] for values in self.inner_front)
        outside = ~(cell >= 0).gather(1, index)
        passes = ~outside & (z < depth.gather(1, index) - self.margin)
        unseen = ~self.sees_inner.any(dim=0)
        behind = []
        for m in range(M):
            color = torch.where(unseen[:, None], self.mean[:3], self._look(self.sees_inner, TESTS + m)[:, :3])
            behind.append((color[cell[m].clamp(min=0)] * (cell[m] >= 0)[:, None])[index[m]])
        behind = torch.stack(behind)
        now = fools(behind_spread)
        later = fools(spread(total + behind, squares + behind.square(), (through + 1)[:, None]))
        few, stays = through.clamp(min=1), ghost * ~outside
        survival = (  # Weights of the cells before [cell] and after [candidate,cell] the candidate joins
            (ghost.float(), stays),                                                               # All ghosts
            (ghost * (through <= 1).float(), ghost * (through <= 1) * ~(outside | passes)),       # Seen through at most once
            (ghost * now, stays * torch.where(passes, later, now)),                               # In front of equal colors
            (ghost * now / few, stays * torch.where(passes, later / (through + 1), now / few)))   # ... seen by few views

        def covered(ghosts):
            """[...,cell] -> error on the background and on the object, [...,14]."""
            errors = (ghosts[..., None, :] * wrong).flatten(0, -2)
            worst = torch.zeros(len(errors), self.raster ** 2, device=errors.device)
            pixels = self.index[:TESTS].expand(*ghosts.shape[:-1], -1, -1).flatten(0, -2)
            worst = worst.scatter_reduce_(1, pixels, errors, "amax").unflatten(0, (*ghosts.shape[:-1], TESTS))
            return (worst * ~shown).mean(dim=-1), (worst * shown).mean(dim=-1)

        numbers, volumes = [], []
        for before, after in survival:
            before, after = before.float(), after.float()
            (empty, on_object), (empty_after, on_object_after) = covered(before), covered(after)
            numbers += [empty.expand(M, TESTS).sqrt(), on_object.expand(M, TESTS).sqrt(),
                        (empty - empty_after).clamp(min=0).sqrt(), (on_object - on_object_after).clamp(min=0).sqrt(),
                        ((empty + on_object + 1e-4) / (empty_after + on_object_after + 1e-4)).log()]
            volume, left = before.sum().expand(M), after.sum(dim=-1)
            volumes += [(volume * self.cell ** 3).sqrt(), ((volume - left).clamp(min=0) * self.cell ** 3).sqrt(),
                        (volume - left) / volume.clamp(min=1)]
        return torch.stack(numbers, dim=-1), volumes, behind_spread

    def overall(self, reveals: Tensor, reveals_outer: Tensor, behind_spread: Tensor) -> list[Tensor]:
        """34 numbers, [candidate] or a scalar for the whole view set. reveals: [candidate,cell] of both shapes."""
        def share(values):
            return values.float().mean(dim=-1)

        views, cells = len(self.context), len(self.cells)
        ghost, volume = ~self.inner, cells * self.cell ** 3
        near = _directions(self.candidates) @ _directions(self.context).T
        nearest, farthest = near.argmax(dim=1), near.argmin(dim=1)
        area = share(self.images[..., 3].flatten(1) > 0)
        inner_outline, outline = (front[1][TESTS:TESTS + len(near)] >= 0 for front in (self.inner_front, self.outer_front))
        inner_area, outer_area = share(inner_outline), share(outline)
        skin = torch.zeros(cells, dtype=torch.bool, device=near.device)  # Cells of the outer shape that any camera sees
        skin[self.outer_front[1][self.outer_front[1] >= 0]] = True
        count = self.sees_outer.sum(dim=0)
        unseen, unseen_outer = ~self.sees_inner.any(dim=0) & self.inner, (count == 0) & skin
        return [
            inner_area, outer_area, share(outline & ~inner_outline), inner_area / area.mean(), outer_area / area.mean(),
            outer_area / area.max(), outer_area / area[nearest],
            share(self.inner), torch.tensor(math.sqrt(volume)), unseen.sum() / self.inner.sum(),
            (reveals & unseen).sum(dim=-1) / self.inner.sum(), unseen_outer.sum() / skin.sum(),
            (reveals_outer & unseen_outer).sum(dim=-1) / skin.sum(),
            (reveals_outer & (count == 1) & skin).sum(dim=-1) / skin.sum(),
            share(ghost & (self.through == 1)), share(ghost & (self.through == 2)), share(ghost & (self.through > 2)),
            behind_spread[ghost].sqrt().mean() if ghost.any() else torch.zeros(()),
            self.contrast.sqrt(), self.brightness.sqrt(), self.mean[3],
            area.mean(), area.max(), area.std() if views > 1 else torch.zeros(()),
            self.cuts.mean(), self.cuts.min(), self.cuts.max(), self.cuts.median(), self.cuts[nearest], self.cuts[farthest],
            near.abs().amax(dim=1), near.amax(dim=1), cells / skin.sum(), volume / area.mean() ** 1.5]

    def numbers(self) -> tuple[Tensor, Tensor]:
        """[candidate,14,SHAPE_NUMBERS] and [candidate,CANDIDATE_NUMBERS]."""
        M = len(self.candidates)
        inner, (shown, looks, reveals) = self.surface(self.sees_inner, self.inner_front)
        outer, (shown_outer, _, reveals_outer) = self.surface(self.sees_outer, self.outer_front)
        ghosts, volumes, behind_spread = self.ghosts(shown, looks)
        excess = (shown_outer & ~shown).float().mean(dim=-1).expand(M, TESTS)[..., None]
        whole = volumes + self.overall(reveals, reveals_outer, behind_spread)
        return (torch.cat((inner, outer, ghosts, excess), dim=-1),
                torch.stack([values.float().to(excess.device).expand(M) for values in whole], dim=-1))


@torch.no_grad()
def shape_numbers(rgba: Tensor, depth: Tensor, context: Tensor, candidates: Tensor, tests: Tensor, focal: float,
                  cells: Tensor) -> tuple[Tensor, Tensor]:
    """[candidate,14,SHAPE_NUMBERS] and [candidate,OVERALL_NUMBERS] of one view set.

    rgba: context images [view,4,H,W] in [0, 1], colors not multiplied by alpha. The rest as in TwoShapes.
    """
    of_views, of_candidates = TwoShapes(image_colors(rgba), depth, context, candidates, tests, focal, cells).numbers()
    texture = texture_numbers(rgba)
    texture = torch.cat((texture.mean(dim=0), texture.std(dim=0, correction=0)))
    return of_views, torch.cat((of_candidates, texture.expand(len(candidates), -1)), dim=-1)
