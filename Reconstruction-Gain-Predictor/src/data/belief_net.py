"""Inputs of BeliefNet: points on the completed shape of every view set, and numbers on what is unknown about the shape.

A batch has S view sets with M candidates each, and N slots for context views. The E = POINTS + LOOSE points are first those on
the surface, then loose ones between the object and the outlines, where stray geometry can survive. The C = N + 14 + M cameras
are the context views, the test views and the candidates:
    numbers [S,M,14,VIEW_NUMBERS]       angles between the cameras, and the shape numbers of three guesses of the shape
    overall [S,M,SET_NUMBERS]           the same for the candidate as a whole, and how well the context images are explained
    points [S,E,3], outward [S,POINTS,3]   points in the world, and the normals of those on the surface
    centers [S,C,3], valid [S,N]        centers of the cameras, 0 for empty slots, and which slots hold a context view
    sees [S,C,E]                        how freely a camera sees a point, 0 to 1. 0 for surface that faces away
    behind [S,C,LOOSE]                  whether the camera sees the object behind a loose point
    evidence [S,E,EVIDENCE]             what the images and depth maps say about a point
    brightness [S,14,LOOSE]             expected squared color of a loose point in every test view
    amounts [S,AMOUNTS]                 area of a surface point, volume of a loose point, side of a cell, filled and open share
The number of context views is not among them, because every layout of the training data has its own. Redundant candidates
repeat a context camera and get exactly what this camera sees.

Every view set of the training has several versions with other points and slightly moved cameras. Version 0 is exact.
All inputs follow from the context images, their cameras and the candidate poses. The scores without and with the candidate
are targets of the training only.

Caches beside the dataset, built if missing: small-images-128, completed-shapes, object-scale, belief-points.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.data.completed_shapes import CELLS, CompletedShapes, set_name
from src.data.image_features import load_parts
from src.data.object_scale import AGREEMENT_NUMBERS, BOX_NUMBERS
from src.data.records import sample_key
from src.data.shape_numbers import CANDIDATE_NUMBERS, OVERALL_NUMBERS, SHAPE_NUMBERS
from src.data.two_shape_net import ShapeNumbers
from src.models.da3 import correct_depth
from src.models.perceiver14 import ANGLE_NUMBERS, view_angles
from src.utils.geometry import DEGREE, TEST_VIEW_DIRECTIONS, harmonics, look_at_center

EMPTY = -19.5             # Cells outside of a context outline have a lower logit.
POINTS, LOOSE = 192, 64
LOOKS = 8                 # Color, its spread, texture, DA3 confidence, whether a context view sees the point, occupancy
COMPONENTS = 24           # Principal components of DINOv2
AMOUNTS = 5
MOVE = 3.0                # Degrees by which a candidate moves in a version of the training. Context views move a third of it.
INSIDE = 0.98             # Share of a completed shape that must lie inside of the outlines. Of another object it is about 0.7.
PARALLEL = 50             # View sets from which on processes are worth their start
VERSIONS = 3                      # Of every view set of the training
SETTINGS = (0.05, 0.3), (0.3, 0.1), (0.1, 0.03)  # Of residuals(): how much the color varies with the direction, and noise
RESIDUALS = 2 * len(SETTINGS)     # Of every point
SET_RESIDUALS = 4 * len(SETTINGS)
EVIDENCE = LOOKS + COMPONENTS + 1 + 2 + 1 + RESIDUALS  # ..., the spread of the components, depth gaps, distance to the nearest
#                                                        seen point, and residuals()
ANGLES = ANGLE_NUMBERS - 2        # Without the two numbers on the count of the context views
VIEW_GROUPS = ANGLES, SHAPE_NUMBERS, SHAPE_NUMBERS, SHAPE_NUMBERS, 1, AGREEMENT_NUMBERS
SET_GROUPS = (CANDIDATE_NUMBERS, OVERALL_NUMBERS - CANDIDATE_NUMBERS, CANDIDATE_NUMBERS, CANDIDATE_NUMBERS, BOX_NUMBERS,
              SET_RESIDUALS)
VIEW_NUMBERS, SET_NUMBERS = sum(VIEW_GROUPS), sum(SET_GROUPS)
SKIN = 23, 24, 25, 44             # Of the CANDIDATE_NUMBERS: they depend on the other candidates, so they are set to 0.


# ---------------------------------------------------------------- Points on a completed shape


def morton_order(cells):
    """Order of cells [E,3] along a curve that keeps neighbors together."""
    code = torch.zeros(len(cells), dtype=torch.long)
    for bit in range(6):
        for axis in range(3):
            code |= ((cells[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code.argsort()


def move(centers, degrees, generator):
    """Camera centers [K,3], turned around the origin by about this angle."""
    if not degrees:
        return centers
    directions = F.normalize(centers, dim=-1) + torch.randn(centers.shape, generator=generator) * math.radians(degrees)
    return F.normalize(directions, dim=-1) * centers.norm(dim=-1, keepdim=True)


def toward(centers, points):
    """[camera,point,3]: directions from the points to the cameras."""
    return F.normalize(centers[:, None] - points[None], dim=-1)


def sampled(images, pixels):
    """[view,point,...]: values of images [view,H,W,...] at positions [view,point,2] in [0, 1]."""
    height, width = images.shape[1:3]
    x, y = (pixels[..., 0] * width).long().clamp(0, width - 1), (pixels[..., 1] * height).long().clamp(0, height - 1)
    return images[torch.arange(len(images))[:, None], y, x]


def plain_colors(pixels):
    """Colors without the alpha that small-images-128 has multiplied them with."""
    return (pixels[..., :3] / pixels[..., 3:4].clamp(min=0.05)).clamp(max=1)


class Shape:
    """A completed shape: logits of the occupancy [CELLS,CELLS,CELLS], and the corners [2,3] of the volume in the world."""

    def __init__(self, logits, frame):
        self.logits, self.low, self.size = logits, frame[0], (frame[1] - frame[0]) / CELLS
        self.solid = logits > 0
        if self.solid.sum() < 20:
            self.solid = logits >= logits.flatten().topk(200).values[-1]
        self.open = logits > EMPTY  # Inside all context outlines, with the object

    def to_world(self, places):
        return self.low + places * self.size

    def crossed(self, places, directions):
        """[camera,point]: occupied cells on the way from places [point,3], in cells, along directions [camera,point,3]."""
        step = directions / self.size
        step = step / step.abs().amax(dim=-1, keepdim=True).clamp(min=1e-9)
        cells = (places[None, :, None] + step[:, :, None] * (torch.arange(CELLS) + 0.6)[None, None, :, None]).floor().long()
        inside = ((cells >= 0) & (cells < CELLS)).all(dim=-1)
        x, y, z = cells.clamp(0, CELLS - 1).unbind(dim=-1)
        return (self.solid[x, y, z] & inside).sum(dim=-1)

    def surface(self):
        """Cells of the object with an empty neighbor, their normals, and their areas."""
        padded = F.pad(self.solid[None, None].float(), (1,) * 6)[0, 0]
        middle = slice(1, -1)
        inner = (padded[2:, middle, middle] * padded[:-2, middle, middle] * padded[middle, 2:, middle]
                 * padded[middle, :-2, middle] * padded[middle, middle, 2:] * padded[middle, middle, :-2])
        soft = F.avg_pool3d(F.pad(self.logits.sigmoid()[None, None], (2,) * 6), 3, 1)[0, 0]
        slope = torch.stack((soft[2:, middle, middle] - soft[:-2, middle, middle],
                             soft[middle, 2:, middle] - soft[middle, :-2, middle],
                             soft[middle, middle, 2:] - soft[middle, middle, :-2]), dim=-1) / self.size
        cells = (self.solid & (inner == 0)).nonzero()
        cells = cells[morton_order(cells)]
        normals = -F.normalize(slope[tuple(cells.T)], dim=-1)
        return cells, normals, self.size.prod() / (normals.abs() * self.size).amax(dim=-1).clamp(min=1e-6)

    def loose(self):
        cells = (self.open & ~self.solid).nonzero()
        return cells[morton_order(cells)] if len(cells) else cells


class ViewSet:
    """Cameras (OpenCV) and small images of a view set. images: [view,128,128,...], color times alpha, alpha, texture."""

    def __init__(self, context, candidates, images, focal, radius):
        self.context, self.candidates, self.images, self.focal, self.radius = context, candidates, images, focal, radius
        self.tests = look_at_center(torch.tensor(TEST_VIEW_DIRECTIONS) * radius)

    def project(self, points):
        """Positions [view,point,2] in the context images, in [0, 1], and depths [view,point]."""
        local = torch.einsum("kei,kij->kej", points[None] - self.context[:, None, :3, 3], self.context[:, :3, :3])
        return local[..., :2] / local[..., 2:].clamp(min=1e-3) * self.focal + 0.5, local[..., 2]


def share_inside(shape, views):
    """Share of the cells of the object that lie inside of every context outline."""
    cells = (shape.logits > 0).nonzero()
    if not len(cells):
        return 1.0
    outlines = F.max_pool2d(views.images[..., 3][:, None], 3, 1, 1)[:, 0] > 0
    return sampled(outlines, views.project(shape.to_world(cells + 0.5))[0]).float().mean().item()


def weighted_mean(values, weights, floor):
    """[point,...]: means of values [view,point,...] over the views."""
    return (values * weights[..., None]).sum(dim=0) / weights.sum(dim=0).clamp(min=floor)[:, None]


def pick_points(shape, surface, loose, views, confidence, version, generator):
    """The points of a version, and what all cameras see of them. surface, loose: Shape.surface() and Shape.loose()."""
    cells, normals, area = surface
    offset = torch.rand(1, generator=generator).item() if version else 0.5
    ends = area.cumsum(0)
    pick = torch.searchsorted(ends, (torch.arange(POINTS) + offset) / POINTS * ends[-1]).clamp(max=len(cells) - 1)
    normals, places = normals[pick], cells[pick].float() + 0.5
    if len(loose):
        between = loose[((torch.arange(LOOSE) + offset) / LOOSE * len(loose)).long()].float() + 0.5
    else:  # They get no weight.
        between = places[:LOOSE].clone()
    places = torch.cat((places, between))
    points, degrees = shape.to_world(places), MOVE if version else 0.0
    context = views.context[:, :3, 3]
    centers = [move(context, degrees / 3, generator), views.tests[:, :3, 3],
               move(views.candidates[:, :3, 3], degrees, generator)]

    directions = toward(torch.cat(centers), points)
    start = places.clone()
    start[:POINTS] += normals / normals.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)  # One cell above the surface
    sees = torch.exp(-0.7 * shape.crossed(start, directions).float())
    straight = (directions[:, :POINTS] * normals[None]).sum(dim=-1)
    sees[:, :POINTS] *= straight > 0
    behind = shape.crossed(places[POINTS:], -directions[:, POINTS:]) > 0

    # Colors come from the true cameras, also in a version with moved ones.
    K, pixels = len(context), views.project(points)[0]
    seen, sure = sampled(views.images, pixels), sampled(confidence, pixels).clamp(min=1).log()
    weights = sees[:K].clone()
    weights[:, :POINTS] *= straight[:K].clamp(min=0)
    weights = weights * (seen[..., 3] > 0.05)
    known = weights.sum(dim=0) > 0.05

    def mean(values):
        return weighted_mean(values, weights, 1e-3)

    colors, solid = plain_colors(seen), views.images[..., 3] > 0.5
    color, texture = mean(colors), mean(seen[..., 4:5])
    spread = (mean(colors.square()) - color.square()).clamp(min=0).mean(dim=-1, keepdim=True).sqrt()
    usual = plain_colors(views.images)[solid].mean(dim=0) if solid.any() else torch.full((3,), 0.5)
    usual_texture = views.images[..., 4][solid].mean() if solid.any() else torch.tensor(0.0)
    occupancy = shape.logits[tuple(places.long().clamp(0, CELLS - 1).T)].sigmoid()
    looks = torch.cat((torch.where(known[:, None], color, usual), spread, torch.where(known[:, None], texture, usual_texture),
                       mean(sure[..., None]), known[:, None].float(), occupancy[:, None]), dim=-1)
    amounts = torch.stack((ends[-1] / POINTS, len(loose) * shape.size.prod() / LOOSE, shape.size.prod() ** (1 / 3),
                           shape.solid.float().mean(), shape.open.float().mean()))
    return {"points": points.half(), "outward": normals.half(), "sees": (sees * 255).byte(), "behind": behind,
            "centers": torch.cat(centers), "looks": looks.half(), "amounts": amounts}


def depth_gaps(depth, along):
    """How far the surface of a depth map lies behind points at the depth `along`, 0 without a surface."""
    return ((depth - along) * (depth > 0)).clamp(-0.3, 0.3)


def depth_evidence(picked, views, features, depth, more=()):
    """[point,COMPONENTS + 4]: means of the DINOv2 components [view,H,W,COMPONENTS] and their spread, of the gaps between the
    points and the depth maps, and the distance to the nearest seen point. Hidden points borrow from the 4 nearest seen ones.
    more: further values [view,point], whose means come before the distance."""
    points, normals = picked["points"].float(), picked["outward"].float()
    context = views.context[:, :3, 3]
    weights = picked["sees"][:len(context)].float() / 255
    weights[:, :POINTS] *= (toward(context, points)[:, :POINTS] * normals[None]).sum(dim=-1).clamp(min=0)
    pixels, along = views.project(points)
    gap = depth_gaps(sampled(depth, pixels), along)
    parts = F.grid_sample(features.permute(0, 3, 1, 2), pixels[:, None] * 2 - 1, align_corners=False, padding_mode="border")
    parts = parts[:, :, 0].transpose(1, 2)

    def mean(values):
        return weighted_mean(values, weights, 1e-3)

    middle = mean(parts)
    spread = (mean(parts.square()) - middle.square()).clamp(min=0).mean(dim=-1, keepdim=True).sqrt()
    values = torch.cat((middle, spread, mean(torch.stack((gap, gap.abs(), *more), dim=-1))), dim=-1)
    known, far = weights.sum(dim=0) > 0.05, torch.zeros(len(points), 1)
    if known.any() and not known.all():
        near = torch.cdist(points[~known], points[known]).topk(min(4, int(known.sum())), largest=False)
        share = 1 / near.values.clamp(min=1e-3)
        values[~known] = (values[known][near.indices] * share[..., None]).sum(dim=1) / share.sum(dim=1, keepdim=True)
        far[~known] = near.values[:, :1]
    return torch.cat((values, far), dim=-1).half()


# ---------------------------------------------------------------- One view set


def residuals(colors, weights, directions, straight, usual):
    """How well the context images explain each other, measured by leaving one view out, in closed form.

    The color of a point as a function of the direction is a Gaussian belief over 16 spherical harmonics. Every context view
    that sees the point is a measurement. A view that the others predict badly shows a shiny surface or a wrong shape.
    colors [view,point,3], weights [view,point]: what the context views see. directions [view + 14,point,3]: to the context
    and the test views. straight [view,point]: cosine to the normal. usual [3]: mean color of the surface.
    Returns logs of the errors, [point,RESIDUALS] and [SET_RESIDUALS], and the brightness [14,point] in the test views.
    """
    K, parts = len(colors), (slice(0, POINTS), slice(POINTS, None))
    w, difference, waves = weights * straight.sqrt(), colors - usual, harmonics(directions)

    def of_parts(one, two):
        return torch.cat((one.expand(POINTS), two.expand(LOOSE)))

    of_points, of_set, brightness = [], [], None
    for share, noise in SETTINGS:
        prior = torch.where(DEGREE == 0, 1.0, share ** 0.5)
        f, precision = waves * prior, w / noise
        information = torch.eye(16) + torch.einsum("ce,cei,cej->eij", precision, f[:K], f[:K])
        z = torch.linalg.solve_triangular(torch.linalg.cholesky(information), f.permute(1, 2, 0), upper=False)  # [point,16,view]
        belief = torch.einsum("eic,ce,cer->eir", z[..., :K], precision, difference)
        own = precision * z[..., :K].square().sum(dim=1).T          # Share of a view in the belief about its own color
        rest = (1 - own).clamp(min=0.02)
        error = (difference - torch.einsum("eic,eir->cer", z[..., :K], belief)).square().mean(dim=-1) / rest.square()
        variance = (noise / w.clamp(min=1e-3) / rest).clamp(max=50)
        top, bottom, total = w * error, w * variance, w.sum(dim=0)
        ratios = [(top[:, part].sum() + 1e-3) / (bottom[:, part].sum() + 1e-2) for part in parts]
        means = [top[:, part].sum() / total[part].sum().clamp(min=1e-3) for part in parts]
        # A point with few views borrows from the others of its kind.
        of_points += [((top.sum(dim=0) + 0.5 * of_parts(*means)) / (total + 0.5) + 1e-5).log(),
                      ((top.sum(dim=0) + 2 * of_parts(*ratios)) / (bottom.sum(dim=0) + 2) + 1e-6).log()]
        of_set += [(value + 1e-6).log() for value in (*ratios, *means)]
        if brightness is None:
            expected = torch.einsum("eit,eir->ter", z[..., K:], belief) + usual
            brightness = expected.clamp(0, 1).square().mean(dim=-1)
    return torch.stack(of_points, dim=-1), torch.stack(of_set), brightness


def measure_points(shape, views, features, confidence, depth, versions, seed):
    """Arrays of every version of a view set. Without the slots for missing context views."""
    surface, loose, results, K = shape.surface(), shape.loose(), [], len(views.context)
    for version in range(versions):
        picked = pick_points(shape, surface, loose, views, confidence, version, torch.Generator().manual_seed(seed + version))
        points, normals, looks = picked["points"].float(), picked["outward"].float(), picked["looks"].float()
        seen = sampled(views.images, views.project(points)[0])
        directions = toward(picked["centers"][:K + len(views.tests)], points)
        straight = torch.ones(K, len(points))
        straight[:, :POINTS] = (directions[:K, :POINTS] * normals).sum(dim=-1).clamp(min=0)
        weights = (seen[..., 3] > 0.05) * picked["sees"][:K].float() / 255
        usual = looks[:POINTS, :3].mean(dim=0)
        of_points, of_set, brightness = residuals(plain_colors(seen), weights, directions, straight, usual)
        evidence = torch.cat((looks, depth_evidence(picked, views, features, depth), of_points), dim=-1)
        results.append({"points": picked["points"], "outward": picked["outward"], "sees": picked["sees"],
                        "behind": picked["behind"], "centers": picked["centers"], "evidence": evidence.half(),
                        "amounts": picked["amounts"], "brightness": brightness[:, POINTS:].half(), "residuals": of_set})
    return results


_open = {}  # In every process: the arrays of the caches, the principal components, and the sizes that all view sets share


def _start(files, shared):
    torch.set_num_threads(1)
    _open.clear()
    _open.update({name: load_parts(*file, mmap_mode="r") for name, file in files.items()}, **shared)


def _measure(job):
    """All versions of a view set, as NumPy arrays, because every tensor between processes would need an open file."""
    def read(name, rows):
        return torch.from_numpy(np.nan_to_num(np.array(_open[name][rows]).astype(np.float32)))

    shape = Shape(read("logits", job["shape"]), read("frames", job["shape"]))
    views = ViewSet(torch.from_numpy(job["context"]), torch.from_numpy(job["candidates"]),
                    read("images", job["images"])[..., :5] / 255, _open["focal"], _open["radius"])
    if share_inside(shape, views) < INSIDE:
        raise ValueError(f"The completed shape of {job['name']} doesn't fit to the outlines of its images. Choose another "
                         "folder to build new caches.")
    mean, std, basis = map(torch.from_numpy, _open["components"])
    results = measure_points(shape, views, (read("features", job["features"]) - mean) / std @ basis,
                             read("confidence", job["depth"])[:, ::4, ::4],
                             correct_depth(read("depth", job["depth"]), _open["radius"]), job["versions"], job["seed"])
    K, empty = len(job["context"]), _open["slots"] - len(job["context"])
    for result in results:
        for name in ("sees", "behind", "centers"):
            values = result[name]
            values = torch.cat((values, values[job["copies"]]))  # Redundant candidates, from the context view they repeat
            cameras = torch.cat((torch.arange(K + len(views.tests)), K + len(views.tests) + torch.from_numpy(job["order"])))
            values = values[cameras]
            result[name] = torch.cat((F.pad(values[:K], (0, 0, 0, empty)), values[K:]))
    return [{name: values.numpy() for name, values in result.items()} for result in results]


# ---------------------------------------------------------------- Cache of the points


def principal_components(places, features, small, images=1500):
    """Mean, spread and principal components of DINOv2 features on the object, from some images. places: row in the small images
    -> row in the features."""
    some = np.random.default_rng(0).permutation(np.array(sorted(places)))[:images].tolist()
    patches = []
    for image in some:
        mask = torch.from_numpy(np.array(small[image][..., 3]))[None].float()
        values = np.array(features[places[image]])
        patches.append(values[F.adaptive_max_pool2d(mask, len(values))[0].numpy() > 100].astype(np.float32))
    patches = np.concatenate(patches)
    mean, std = patches.mean(axis=0), patches.std(axis=0) + 1e-6
    patches = (patches - mean) / std
    sizes, vectors = np.linalg.eigh(patches.T @ patches / len(patches))
    basis = vectors[:, ::-1][:, :COMPONENTS] / np.sqrt(np.maximum(sizes[::-1][:COMPONENTS], 1e-6))
    return tuple(torch.from_numpy(values.astype(np.float32)) for values in (mean, std, basis))


def repeated_views(context, candidates):
    """[candidate]: the context camera that a candidate repeats exactly, -1 for a new one."""
    same = (context[None] - candidates[:, None]).abs().amax(dim=(2, 3)) < 1e-6
    return torch.where(same.any(dim=1), same.float().argmax(dim=1), -1)


def cache_points(views, folder, sources, features, workers=8):
    """The arrays of measure_points() for all view sets, one row per version, and the first row of every view set.

    views: ContextViews. sources: folders of the caches small-images-128, completed-shapes and da3-views.
    features: folder of the DINOv2 features, their array, and the row of every path.
    """
    folder = Path(folder)
    index, names = folder / "sets.json", ("points", "outward", "sees", "behind", "centers", "evidence", "amounts", "brightness",
                                          "residuals")
    sets = [[sample_key(views.samples[row]) for row in rows] for rows in views.rows.tolist()]
    versions = [VERSIONS if training else 1 for training in views.training.tolist()]
    if not index.exists():
        folder.mkdir(parents=True, exist_ok=True)
        start, shapes = time.time(), CompletedShapes(sources["shapes"])
        feature_folder, array, feature_rows = features
        components = principal_components(
            {views.image_rows[path]: feature_rows[path] for i in views.training.nonzero()[:, 0].tolist()
             for path in views.first[i].image_paths}, array, views.small)
        np.savez(folder / "components.npz", **dict(zip(("mean", "std", "basis"), (x.numpy() for x in components))))
        jobs = []
        for i, sample in enumerate(views.first):
            context, candidates = views.context[i].cpu(), views.candidates[views.rows[i]].cpu()
            copies = repeated_views(context, candidates)
            new = copies < 0
            order = torch.where(new, new.cumsum(0) - 1, int(new.sum()) + (~new).cumsum(0) - 1)
            place = views.depth_maps.rows(sample)
            jobs.append({"name": " ".join(set_name(sample)), "shape": shapes.row(sample), "seed": 1000 * i,
                         "versions": versions[i], "context": context.numpy(), "candidates": candidates[new].numpy(),
                         "copies": copies[~new].numpy(), "order": order.numpy(), "depth": place,
                         "images": [views.image_rows[path] for path in sample.image_paths],
                         "features": [feature_rows[path] for path in sample.image_paths]})
        files = {"logits": (sources["shapes"], "logits.npy"), "frames": (sources["shapes"], "frames.npy"),
                 "images": (sources["images"], "maps.npy"), "features": (feature_folder, "features.npy"),
                 "depth": (sources["depth"], "depth.npy"), "confidence": (sources["depth"], "conf.npy")}
        shared = {"focal": views.focal, "radius": views.radius, "components": tuple(x.numpy() for x in components),
                  "slots": max(map(len, views.context))}
        arrays, at = {}, 0

        def keep(results):
            nonlocal at
            for result in results:
                for name, values in result.items():
                    if values.dtype.kind == "f" and not np.isfinite(values).all():
                        raise ValueError(f"Some numbers of the points ({name}) are not finite.")
                    if name not in arrays:
                        arrays[name] = np.lib.format.open_memmap(folder / f"{name}.npy", "w+", values.dtype,
                                                                 (sum(versions), *values.shape))
                    arrays[name][at] = values
                at += 1

        if len(jobs) < PARALLEL:
            threads = torch.get_num_threads()
            try:
                _start(files, shared)
                for job in jobs:
                    keep(_measure(job))
            finally:
                _open.clear()
                torch.set_num_threads(threads)
        else:  # New processes instead of copies of this one, which may already use the GPU
            with ProcessPoolExecutor(min(workers, os.cpu_count() or 1), get_context("spawn"), _start, (files, shared)) as pool:
                for results in pool.map(_measure, jobs, chunksize=8):
                    keep(results)
        for array in arrays.values():
            array.flush()
        index.write_text(json.dumps({"sets": sets, "versions": versions}))  # Written last
        print(f"points of {len(jobs)} view sets in {time.time() - start:.0f}s", flush=True)
    saved, place, end = json.loads(index.read_text()), {}, 0
    for keys, count in zip(saved["sets"], saved["versions"]):
        place[tuple(keys)], end = (end, count), end + count
    missing = sum(place.get(tuple(keys), (0, 0))[1] < count for keys, count in zip(sets, versions))
    if missing:
        raise ValueError(f"The cache {folder} has no points, or too few versions, for {missing} of {len(sets)} view sets. "
                         "Choose another folder to build a new cache.")
    return {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in names}, [place[tuple(keys)][0] for keys in sets]


# ---------------------------------------------------------------- Batches


class BeliefData(ShapeNumbers):
    feature_dim = None  # The network reads the image features only through the evidence of the points.

    def __init__(self, views, scores, *, points, scale, numbers):
        """views: ContextViews. scores: view_scores(). points, scale: results of cache_points() and
        cache_object_scale(). numbers: cache of the shape numbers, built if it is missing."""
        start = time.time()
        self.samples, self.device, self.radius, self.focal = views.samples, views.device, views.radius, views.focal
        self.rows = views.splits
        self.set_rows = {int(rows[0]): rows.to(self.device) for rows in views.rows}
        intrinsics = {k for sample in self.samples for k in (*sample.context_intrinsics, sample.candidate_intrinsics)}
        if len(intrinsics) != 1:
            raise ValueError("BeliefNet needs the same intrinsics for all cameras.")
        self.intrinsics, = intrinsics
        self.views, self.tests, self.cand = views, views.tests, views.candidates
        if not scores.isfinite().all():
            raise ValueError("BeliefNet needs the PSNR and the SSIM of all test views.")
        self.scores = scores.float().to(self.device)
        self.gains = scores[..., 0].diff(dim=2)[..., 0].float().to(self.device)
        self.place = {int(rows[0]): i for i, rows in enumerate(views.rows)}
        self.training = views.training
        slots = max(map(len, views.context))
        self.src = torch.eye(4, device=self.device).repeat(len(views), slots, 1, 1)
        self.valid = torch.zeros(len(views), slots, dtype=torch.bool, device=self.device)
        for i, context in enumerate(views.context):
            self.src[i, :len(context)], self.valid[i, :len(context)] = context, True
        arrays, first = points
        self.versions, self.first = VERSIONS, torch.tensor(first, device=self.device)
        self.points = {name: self._load(array) for name, array in arrays.items()}
        if self.points["evidence"].shape[-1] != EVIDENCE:
            raise ValueError("The cache of the points comes from another version of the code. Choose another folder.")
        self.shape, self.overall = self._shape_numbers(Path(numbers))
        self.scale = self._by_sample(*scale, self._rows())
        print(f"inputs of {len(views)} view sets in {time.time() - start:.0f}s", flush=True)

    def _load(self, array, chunk=500):
        """An array of a cache on the device, in parts to save memory."""
        output = torch.empty(array.shape, dtype=torch.from_numpy(np.array(array[:1])).dtype, device=self.device)
        for i in range(0, len(array), chunk):
            output[i:i + chunk] = torch.from_numpy(np.array(array[i:i + chunk])).to(self.device)
        return output

    def _by_sample(self, arrays, place, rows):
        """Arrays [sample,...] with the cached values of these rows, nan for all others."""
        missing = sum(sample_key(self.samples[row]) not in place for row in rows)
        if missing:
            raise ValueError(f"A cache of BeliefNet has no numbers for {missing} of {len(rows)} samples. "
                             "Choose another folder to build new caches.")
        places, output = np.array([place[sample_key(self.samples[row])] for row in rows]), {}
        for name, array in arrays.items():
            dtype = torch.from_numpy(np.array(array[:1])).dtype
            output[name] = torch.full((len(self.samples), *array.shape[1:]), torch.nan, dtype=dtype, device=self.device)
            for i in range(0, len(rows), 5000):
                values = torch.from_numpy(np.array(array[places[i:i + 5000]])).to(self.device)
                output[name][torch.tensor(rows[i:i + 5000], device=self.device)] = values
        return output

    # What ShapeNumbers asks for
    def read_depth(self, row):
        return self.views.depth(self.place[row]), None

    def context_cameras(self, row):
        return self.views.context[self.place[row]]

    def scene(self):
        return {"radius": self.radius, "intrinsics": self.intrinsics}

    def targets(self, rows):
        return self.gains[rows.flatten().to(self.device)]

    def errors(self, rows):
        """Further targets for these view sets: PSNR and SSIM without [S,14,2] and with the candidates [S,M,14,2], SSIM as
        -10 log10(1 - SSIM)."""
        rows = rows.to(self.device)
        scores = self.scores[rows].clone()
        scores[..., 1] = -10 * (1 - scores[..., 1]).clamp(min=1e-5).log10()
        return scores[:, :, :, 0].mean(dim=1), scores[:, :, :, 1]

    def _angles(self, sets, rows):
        M = rows.shape[1]
        cameras = {"src": self.src[sets].repeat_interleave(M, 0), "valid": self.valid[sets].repeat_interleave(M, 0),
                   "cand": self.cand[rows.flatten()], "tests": self.tests}
        return view_angles(cameras)[..., ANGLE_NUMBERS - ANGLES:].unflatten(0, rows.shape)

    def batch(self, rows, version=0):
        """rows: [view set,candidate], whole rows of self.rows. version: of the view sets of the training. 0 is the exact one,
        and the only one of all others."""
        sets = torch.tensor([self.place[row] for row in rows[:, 0].tolist()])
        if version and not self.training[sets].all():
            raise ValueError("Only the view sets of the training have more than one version.")
        sets, rows = sets.to(self.device), rows.to(self.device)
        points = {name: values[self.first[sets] + version] for name, values in self.points.items()}
        residuals = self.points["residuals"][self.first[sets]][:, None].expand(-1, rows.shape[1], -1)
        scale = {name: values[rows].float() for name, values in self.scale.items()}
        plain, *others = self.overall[rows].split((CANDIDATE_NUMBERS, OVERALL_NUMBERS - CANDIDATE_NUMBERS), dim=-1)
        whole = [plain, scale["boxed_overall"], scale["completed_overall"]]
        for values in whole:
            values[..., SKIN] = 0
        return {"numbers": torch.cat((self._angles(sets, rows), self.shape[rows].float(), scale["boxed"], scale["completed"],
                                      scale["box"], scale["agreement"]), dim=-1),
                "overall": torch.cat((whole[0], *others, *whole[1:], scale["box_overall"], residuals), dim=-1),
                "valid": self.valid[sets], "sees": points["sees"].float() / 255, "behind": points["behind"],
                **{name: points[name].float() for name in ("points", "outward", "centers", "evidence", "brightness", "amounts")}}
