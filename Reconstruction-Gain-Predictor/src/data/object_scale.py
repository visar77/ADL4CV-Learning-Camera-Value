"""Shape numbers at the scale of every object, for BeliefNet.

src/data/shape_numbers.py measures all objects on one grid. Here an object that takes little space gets smaller cells, a finer
raster and a thinner surface, so that thin and small objects are measured as well as large ones. The numbers come from the
completed shape of src/data/completed_shapes.py:
    boxed       numbers of the two shapes, with the outer one cut off at the box of the completed shape
    completed   the same with the completed shape as the inner one
    box         how large this box is, as a whole and in every test view
    agreement   how much the context images disagree about the same surface point, by the angle between the views. This is the
                error that a reconstruction makes on a surface that it knows only from another side: large for shiny or finely
                structured objects, small for matt ones. Given now and with the candidate.
Everything follows from the context images, their cameras and the candidate poses. How much images usually disagree is a
constant from the context images of the training objects, usual.npy in the cache.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import time

from torch import Tensor
from torch.nn import functional as F
import numpy as np
import torch

from src.data.completed_shapes import CELLS, bounds, cells_in_world
from src.data.records import sample_key
from src.data.shape_numbers import (CANDIDATE_NUMBERS, CELL, EXTENT, RASTER, SHAPE_NUMBERS, TwoShapes, cell_grid, in_box,
                                    nearest_cells, outer_shape)
from src.utils.geometry import look_at_center
from src.utils.surface import project

FINER = 1.5                # Cells are this much smaller than what the size of the object asks for.
MANY, MOST = 150_000, 5    # Cells that an object may have before FINER, and into how many parts a side is cut at most
SAVE_EVERY = 200           # View sets after which an interrupted cache can go on

SCALES = 1, 2, 4           # The colors are compared in images of 128, 64 and 32 pixels.
LIMITS = 15, 30, 45, 60, 90         # Degrees between two views of a point ...
MIDDLES = 8, 22, 37, 52, 75, 120    # ... and the middle of the six ranges
PAIRS = 300                # Pairs of views that weigh as much as what is usual
SURFACE_POINTS = 20_000    # Of an object at most
ENOUGH = 20                # Pairs from which on a view set counts for what is usual at an angle
HIDDEN = 3.1               # Angles above it stand for "no camera sees the point".

BOX_NUMBERS, AGREEMENT_NUMBERS = 7, 13
WIDTHS = {"boxed": (14, SHAPE_NUMBERS), "boxed_overall": (CANDIDATE_NUMBERS,), "completed": (14, SHAPE_NUMBERS),
          "completed_overall": (CANDIDATE_NUMBERS,), "agreement": (14, AGREEMENT_NUMBERS), "box": (14, 1),
          "box_overall": (BOX_NUMBERS,)}


# ---------------------------------------------------------------- Shapes


def fineness(cells: int) -> int:
    """Into how many parts the side of a cell is cut, for an outer shape with this many cells of cell_grid()."""
    return int(min(max((MANY / max(cells, 1)) ** (1 / 3), 1), MOST))


def fine_grid(fine: float, frame: Tensor) -> Tensor:
    """Centers [cell,3] of cells with the side CELL / fine, in the frame [2,3] and one normal cell around it."""
    side = CELL / fine
    ticks = (torch.arange(math.ceil(2 * EXTENT / side) + 2, device=frame.device) - 0.5) * side - EXTENT
    axes = [ticks[(ticks > frame[0, k] - CELL) & (ticks < frame[1, k] + CELL)] for k in range(3)]
    cells = torch.cartesian_prod(*axes)
    return cells[cells.norm(dim=-1) < EXTENT]


def shape_in_cells(logits: Tensor, frame: Tensor, cells: Tensor, side: float) -> tuple[Tensor, Tensor]:
    """A completed shape in the cells of fine_grid(), [cell], and its box [2,3]. Without a shape, the box is the frame."""
    solid, own = logits.flatten() > 0, cells_in_world(frame)
    if solid.sum() < 20:
        return torch.zeros(len(cells), dtype=torch.bool, device=cells.device), frame
    at = ((cells - frame[0]) / (frame[1] - frame[0]) * 2 - 1).flip(-1)  # grid_sample() wants z, y, x.
    sampled = F.grid_sample(logits[None, None].float(), at[None, None, None], align_corners=False, padding_mode="border")
    shape = (sampled[0, 0, 0, 0] > 0) & in_box(cells, frame, side)
    if shape.sum() < 200:  # Thin objects slip between the centers of the cells.
        def number(points):
            x, y, z = ((points + EXTENT) / side + 1).floor().long().clamp(0, 4095).unbind(dim=-1)
            return (x * 4096 + y) * 4096 + z

        shape |= torch.isin(number(cells), number(own[solid]))
    return shape, bounds(own[solid], (frame[1] - frame[0]) / CELLS)


def box_numbers(box: Tensor, context: Tensor, candidates: Tensor, tests: Tensor) -> tuple[Tensor, Tensor]:
    """[candidate,14,1] and [candidate,BOX_NUMBERS]. None depends on how the object is turned around the vertical axis."""
    x, y, z = (box[1] - box[0]).unbind()

    def area(cameras):
        return F.normalize(cameras[:, :3, 3], dim=-1).abs() @ torch.stack((y * z, x * z, x * y))

    small, middle, large = (box[1] - box[0]).sort().values
    whole = torch.stack((small, middle, large, z, x * y * z, small / large)).expand(len(candidates), -1)
    return (area(tests)[None, :, None].expand(len(candidates), -1, -1),
            torch.cat((whole, area(candidates)[:, None] / area(context).mean()), dim=1))


# ---------------------------------------------------------------- Agreement of the colors


def interpolate(x: Tensor, values: Tensor) -> Tensor:
    """np.interp() of values [range] that belong to MIDDLES, at angles x in radians."""
    at = torch.tensor(MIDDLES, device=x.device, dtype=x.dtype).deg2rad()
    right = torch.bucketize(x.contiguous(), at).clamp(1, len(at) - 1)
    share = ((x - at[right - 1]) / (at[right] - at[right - 1])).clamp(0, 1)
    return values[right - 1] + share * (values[right] - values[right - 1])


class ColorAgreement:
    """What the context images of a view set say about the same points on the completed shape.

    squares [scale,range] and pairs [range]: summed squared color differences between two views, by their angle.
    contrast: mean square of the differences between the colors of the object.
    """

    def __init__(self, images: Tensor, cameras: Tensor, focal: float, radius: float, logits: Tensor, frame: Tensor, fine: int):
        """images: image_colors(). fine: fineness() of the object."""
        device, side = images.device, (frame[1] - frame[0]) / CELLS
        self.focal, self.reach = focal, 1.5 * side.max() + 0.01
        dense = int(radius / (focal * side.max()))  # Finer images would show holes between the cells.
        self.raster = max(RASTER, min(RASTER * fine, dense))
        solid = logits > 0
        if solid.sum() < 30:
            solid = logits > logits.max() - 3
        skin = (solid & (F.max_pool3d((~solid)[None, None].float(), 3, 1, 1)[0, 0] > 0)).flatten().nonzero()[:, 0]
        if len(skin) > SURFACE_POINTS:
            order = torch.randperm(len(skin), device=device, generator=torch.Generator(device).manual_seed(0))
            skin = skin[order[:SURFACE_POINTS]]
        self.points = cells_in_world(frame)[skin]
        soft = F.avg_pool3d(logits.clamp(-3, 3)[None, None], 3, 1, 1)[0, 0]
        slope = torch.stack([change / length for change, length in zip(torch.gradient(soft), side)], dim=-1)
        self.normals = -F.normalize(slope.flatten(0, 2)[skin], dim=-1)
        self.sees, self.to_view, _ = self.look(cameras)

        images = images[..., :4].permute(0, 3, 1, 2)

        def at_points(values):
            """[view,point,channel] of images [view,channel,S,S]."""
            index = project(self.points, cameras, focal, values.shape[-1])[0]
            return values.flatten(2).gather(2, index[:, None].expand(-1, values.shape[1], -1)).transpose(1, 2)

        self.sees = self.sees & (at_points(images[:, 3:])[..., 0] > 0.9)
        colors = []
        for scale in SCALES:
            small = F.avg_pool2d(images, scale)
            colors.append(at_points((small[:, :3] / small[:, 3:].clamp(min=0.05)).clamp(max=1)))
        weight = self.sees.float()
        count = weight.sum(dim=0)
        mean = (colors[1] * weight[..., None]).sum(dim=0) / count.clamp(min=1)[:, None]
        self.spread = ((colors[1] - mean).square().mean(dim=-1) * weight).sum(dim=0) / count.clamp(min=1)
        known = mean[count > 0]
        self.contrast = (known - known.mean(dim=0)).square().mean() if len(known) else images.new_zeros(())

        a, b = torch.triu_indices(len(cameras), len(cameras), 1, device=device)
        both = self.sees[a] & self.sees[b]
        angle = (self.to_view[a] * self.to_view[b]).sum(dim=-1).clamp(-1, 1).acos()[both]
        part = torch.bucketize(angle, torch.tensor(LIMITS, device=device, dtype=angle.dtype).deg2rad())

        def total(values):
            return torch.zeros(len(MIDDLES), device=device).index_add_(0, part, values)

        self.pairs = total(torch.ones_like(angle))
        self.squares = torch.stack([total((color[a] - color[b]).square().mean(dim=-1)[both]) for color in colors])

    def look(self, cameras: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Whether the cameras see the points [camera,point], the directions to them, and which point they see in a pixel
        [camera,pixel], -1 for none."""
        to_view = F.normalize(cameras[:, None, :3, 3] - self.points, dim=-1)
        index, z, _ = project(self.points, cameras, self.focal, self.raster)
        nearest, point = nearest_cells(index, z, torch.ones_like(z, dtype=torch.bool), self.raster)
        return ((z <= nearest.gather(1, index) + self.reach) & ((to_view * self.normals).sum(dim=-1) > 0.1), to_view, point)

    def curve(self, usual: Tensor) -> Tensor:
        """[scale,range]: squared color difference at every angle. It stays close to what is usual where few pairs of views
        show it. usual: usual_disagreement()."""
        usual = usual * self.contrast.clamp(min=1e-4)
        ratio = torch.where(self.pairs > 0, self.squares / self.pairs.clamp(min=1) / usual.clamp(min=1e-9), 1.0)
        sure = self.pairs.sqrt()
        lift = ((ratio.clamp(min=1e-3).log() * sure).sum(dim=1, keepdim=True) / (sure.sum() + 30)).exp()
        return ((self.squares + PAIRS * usual * lift) / (self.pairs + PAIRS)).cummax(dim=1).values

    def numbers(self, tests: Tensor, candidates: Tensor, usual: Tensor) -> Tensor:
        """[candidate,14,AGREEMENT_NUMBERS]"""
        _, to_test, point = self.look(tests)
        new, to_candidate, _ = self.look(candidates)
        shown, point, M = point >= 0, point.clamp(min=0), len(candidates)  # [14,pixel]
        toward = to_test.gather(1, point[..., None].expand(-1, -1, 3))

        def angles(directions, visible):
            """[camera,14,pixel]: angle to the test view, pi where the camera doesn't see the point."""
            cosine = torch.stack([(toward * values[point]).sum(dim=-1) for values in directions])
            return cosine.clamp(-1, 1).acos().masked_fill(~visible[:, point], math.pi)

        def share(values):
            return values.sum(dim=-1) / self.raster ** 2

        first, after = angles(self.to_view, self.sees).amin(dim=0), angles(to_candidate, new)
        helps, after = after < HIDDEN, torch.minimum(first, after)
        seen = shown & (first < HIDDEN)
        hidden, unknown, curve, output = shown & ~seen, self.contrast + 0.02, self.curve(usual), []
        for values in (curve[0], curve[2]):
            now, then = share(interpolate(first, values) * seen).expand(M, -1), share(interpolate(after, values) * seen)
            bare = (unknown * share(hidden.float())).expand(M, -1)
            left = unknown * share((hidden & ~helps).float()) + share(interpolate(after, values) * (hidden & helps))
            output += [now.sqrt(), (now - then).clamp(min=0).sqrt(), ((now + 1e-6) / (then + 1e-6)).log(),
                       ((now + bare + 1e-6) / (then + left + 1e-6)).log(), now / (now + bare + 1e-6)]
        spread, tiny = self.spread[point] * seen, 1e-5 / self.raster ** 2
        now, then = (share(spread * (1 - (-angle / 0.35).exp())) for angle in (first, after))
        now = now.expand(M, -1)
        output += [now.sqrt(), (now - then).clamp(min=0).sqrt(), ((now + tiny) / (then + tiny)).log()]
        return torch.stack(output, dim=-1)


def usual_disagreement(seen: list[tuple[Tensor, Tensor, Tensor]]) -> Tensor:
    """[scale,range]: the usual squared color difference, as a share of the contrast of an object.

    seen: pairs, contrast and squares of the ColorAgreement of every view set. The widest range is a median over all view sets.
    Every other one follows from its ratio to the next wider range in the same view sets, because only few of them have cameras
    less than 15 degrees apart.
    """
    pairs, contrast, squares = (torch.stack(values) for values in zip(*seen))
    values, known = squares / pairs.clamp(min=1)[:, None], pairs > ENOUGH
    if not known[:, -1].any():
        return torch.ones(len(SCALES), len(MIDDLES), device=pairs.device)
    output = [(values[:, :, -1] / contrast.clamp(min=1e-4)[:, None])[known[:, -1]].median(dim=0).values]
    for k in reversed(range(len(MIDDLES) - 1)):
        both = known[:, k] & known[:, k + 1]
        ratio = values[both, :, k] / values[both, :, k + 1].clamp(min=1e-9)
        output.append(output[-1] * ratio.median(dim=0).values.clamp(max=1) if both.any() else output[-1])
    return torch.stack(output[::-1], dim=1)


# ---------------------------------------------------------------- Cache


class ObjectScale:
    """Measures the view sets of src/data/completed_shapes.py."""

    def __init__(self, views, shapes):
        """views: ContextViews. shapes: CompletedShapes."""
        self.views, self.shapes, self.grid = views, shapes, cell_grid(views.device)
        self.tests = look_at_center(views.tests * views.radius)

    def read(self, i):
        images, (logits, frame) = self.views.images(i), self.shapes.read(self.views.first[i], self.views.device)
        outer, cuts = outer_shape(images[..., 3], self.grid, self.views.context[i], self.views.focal)
        return images, logits, frame, fineness(int(outer.sum())), cuts

    def agreement(self, i):
        images, logits, frame, fine, _ = self.read(i)
        return ColorAgreement(images, self.views.context[i], self.views.focal, self.views.radius, logits, frame, fine)

    @torch.no_grad()
    def usual(self):
        """usual_disagreement() of the training objects."""
        measured = (self.agreement(i) for i in self.views.training.nonzero()[:, 0].tolist())
        return usual_disagreement([(one.pairs, one.contrast, one.squares) for one in measured])

    @torch.no_grad()
    def numbers(self, i, usual):
        """The arrays of WIDTHS for the candidates of a view set, [candidate,...]."""
        images, logits, frame, coarse, cuts = self.read(i)
        context, candidates = self.views.context[i], self.views.candidates[self.views.rows[i]]
        given, fine = (images, self.views.depth(i), context, candidates, self.tests, self.views.focal), coarse * FINER
        while True:
            try:
                cells = fine_grid(fine, frame)
                shape, box = shape_in_cells(logits, frame, cells, CELL / fine)
                boxed = TwoShapes(*given, cells, fine=fine, box=box).numbers()
                completed = TwoShapes(*given, cells, fine=fine, shape=shape, cuts=cuts).numbers()
                break
            except torch.OutOfMemoryError:  # Some large objects have too many cells for the GPU.
                torch.cuda.empty_cache()
                fine *= 0.8
                if fine < 0.5:
                    raise
        agreement = ColorAgreement(images, context, self.views.focal, self.views.radius, logits, frame, coarse)
        return dict(zip(WIDTHS, (*boxed, *completed, agreement.numbers(self.tests, candidates, usual),
                                 *box_numbers(box, context, candidates, self.tests))))


def cache_object_scale(views, shapes, folder):
    """Returns the arrays of WIDTHS, each [candidate,...], and the row of every sample by sample_key(). An interrupted cache
    goes on where it stopped."""
    folder = Path(folder)
    index, partial, progress = (folder / name for name in ("samples.json", "samples.partial.json", "progress.txt"))
    files = {name: folder / f"{name}.npy" for name in WIDTHS}
    if not index.exists():
        folder.mkdir(parents=True, exist_ok=True)
        keys, (sets, M) = [sample_key(views.samples[row]) for row in views.rows.flatten().tolist()], views.rows.shape
        measure, start, done = ObjectScale(views, shapes), time.time(), 0
        if progress.exists() and json.loads(partial.read_text()) == keys:
            done = int(progress.read_text())
            arrays = {name: np.load(file, mmap_mode="r+") for name, file in files.items()}
        else:
            progress.unlink(missing_ok=True)
            np.save(folder / "usual.npy", measure.usual().cpu().numpy())
            print(f"usual disagreement of the images: {time.time() - start:.0f}s", flush=True)
            arrays = {name: np.lib.format.open_memmap(files[name], "w+", np.float32 if len(width) == 1 else np.float16,
                                                      (sets * M, *width)) for name, width in WIDTHS.items()}
            partial.write_text(json.dumps(keys))
        usual = torch.from_numpy(np.load(folder / "usual.npy")).to(views.device)
        for i in range(done, sets):
            for name, values in measure.numbers(i, usual).items():
                if not values.isfinite().all():
                    raise ValueError(f"Some numbers ({name}) of {views.first[i].scene_id} are not finite.")
                arrays[name][i * M:(i + 1) * M] = values.cpu().numpy()
            if views.device.type == "cuda":  # Every view set needs blocks of other sizes, and unused ones would pile up.
                torch.cuda.empty_cache()
            if (i + 1) % SAVE_EVERY == 0:
                for array in arrays.values():
                    array.flush()
                progress.with_suffix(".new").write_text(str(i + 1))
                progress.with_suffix(".new").replace(progress)
                print(f"object-scale numbers: {i + 1}/{sets} view sets, {time.time() - start:.0f}s", flush=True)
        for array in arrays.values():
            array.flush()
        partial.replace(index)  # Renamed last: without samples.json the cache isn't complete.
        progress.unlink(missing_ok=True)
    place = {key: i for i, key in enumerate(json.loads(index.read_text()))}
    return {name: np.load(file, mmap_mode="r") for name, file in files.items()}, place
