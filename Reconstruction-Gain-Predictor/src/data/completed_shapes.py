"""Completed shapes: the whole object as a volume of cells, guessed from the context images of a view set.

Depth maps know nothing about the hidden side of an object. The Completer, a small 3D network, fills it in. It gets the
outlines, depth maps and colors of the context views as a volume that covers the space that all outlines allow (the frame),
and says which cells belong to the object. It learns this from the outlines of all renders of the training objects. These are
shapes, no gains, and they are only targets: for a new object, the context images, their poses and the intrinsics are enough.

No network completes an object that it was trained on, because these shapes would be better than those of new objects. The
training objects are split into FOLDS parts, and every part is completed by a network that never saw it. All other objects
get the network of fold 0. Renders of validation and test objects are never read.

The cache holds logits.npy [view set,48,48,48], frames.npy [view set,2,3] with two corners of the volume in the world, the
networks fold*.pt, and sets.json with the object and experiment of every view set.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
import os
import time

from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
import numpy as np
import torch

from src.data.batches import collate_cameras
from src.data.image_features import _is_complete, _read_index, _write_index, cache_parts, load_parts, load_rgba
from src.data.shape_numbers import CELL, COLOR_SIZE, cell_grid, image_colors, outer_shape
from src.data.splits import PARTITIONS, view_sets
from src.models.da3 import correct_depth
from src.utils.geometry import TEST_VIEW_DIRECTIONS, to_opencv
from src.utils.surface import project

CELLS = 48   # Cells along each side of the volume, whatever its size. Thin objects get thin cells.
SIZES = 6    # The last channels of the inputs: side lengths of the volume, and the position of the cell
INPUTS = 19  # Channels. See completion_inputs().
OUTSIDE = -20.0  # Logit of the cells that an outline rules out
FOLDS = 4
EPOCHS, BATCH = 6, 8
SURFACE = 0.06   # Distance to a depth map that counts as on the surface
AGREE = 0.985    # Share of the outlines in which a cell of the true shape lies. One of 108 may miss it by a pixel.


@torch.no_grad()
def cache_small_images(paths, folder, device, chunk=64):
    """image_colors() of all images as uint8, and the row of every path in them. Follows cache_image_maps()."""
    index, file = Path(folder) / "images.json", Path(folder) / "maps.npy"
    if not _is_complete(folder):
        index.parent.mkdir(parents=True, exist_ok=True)
        maps = np.lib.format.open_memmap(file, "w+", np.uint8, (len(paths), COLOR_SIZE, COLOR_SIZE, 5))
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for i in range(0, len(paths), chunk):
                rgba = torch.stack(list(pool.map(load_rgba, paths[i:i + chunk]))).to(device).float() / 255
                maps[i:i + chunk] = (image_colors(rgba) * 255).round().byte().cpu().numpy()
        maps.flush()
        _write_index(index, paths)
    return load_parts(folder, file.name, mmap_mode="r"), _read_index(index, paths)


def set_name(sample):
    return sample.scene_id, sample.experiment_id


class ContextViews:
    """Cameras (OpenCV), small images and depth maps of the context views of all view sets."""

    def __init__(self, samples, groups, images, depth_maps, device):
        """images: result of cache_small_images(). depth_maps: DepthMaps of DA3."""
        self.splits = {name: view_sets(samples, groups[name]) for name in PARTITIONS}
        self.rows = torch.cat(list(self.splits.values()))  # [view set,candidate]
        self.training = torch.arange(len(self.rows)) < len(self.splits["train"])
        self.samples, self.first = samples, [samples[row] for row in self.rows[:, 0].tolist()]
        self.device, self.depth_maps = torch.device(device), depth_maps
        cameras = collate_cameras(samples)
        context, self.candidates = (cameras[name].reshape(len(samples), -1, 4, 4).float().to(self.device)
                                    for name in ("context_poses", "candidate_pose"))
        self.context = [context[row, :len(sample.image_paths)] for row, sample in zip(self.rows[:, 0].tolist(), self.first)]
        self.candidates = self.candidates[:, 0]
        self.radius = self.candidates[:, :3, 3].norm(dim=1).mean().item()
        self.focal = self.first[0].candidate_intrinsics[0]
        self.tests = torch.tensor(TEST_VIEW_DIRECTIONS, device=self.device)
        self.small, self.image_rows = images

    def __len__(self):
        return len(self.rows)

    def images(self, i):
        """[view,128,128,5] in [0, 1], see image_colors()."""
        rows = [self.image_rows[path] for path in self.first[i].image_paths]
        return torch.from_numpy(np.array(self.small[rows][..., :5])).to(self.device).float() / 255

    def depth(self, i):
        """[view,S,S] of DA3 without its typical error, 0 for none."""
        return correct_depth(self.depth_maps.read(self.first[i], self.device)[0].nan_to_num(), self.radius)


# ---------------------------------------------------------------- Inputs and targets of the network


def unit_cells(device):
    """[cell,3]: centers of the cells of a volume whose corners are 0 and 1."""
    ticks = (torch.arange(CELLS, device=device) + 0.5) / CELLS
    return torch.cartesian_prod(ticks, ticks, ticks)


def cells_in_world(frame):
    return frame[0] + unit_cells(frame.device) * (frame[1] - frame[0])


def bounds(cells, side):
    """Two corners [2,3] of the box around cells with this side and these centers."""
    return torch.stack((cells.amin(dim=0) - side / 2, cells.amax(dim=0) + side / 2))


def open_space(views, i, grid):
    """Frame [2,3] of the space that all outlines of a view set allow. grid: cell_grid()."""
    return bounds(grid[outer_shape(views.images(i)[..., 3], grid, views.context[i], views.focal)[0]], CELL)


def completion_inputs(images, depth, cameras, focal, frame):
    """[INPUTS,48,48,48]: what the context views say about every cell. The first channel is 1 where all outlines allow it.

    images: [view,S,S,4 or more] with color times alpha, and alpha. depth: [view,S,S], 0 for none.
    """
    cells, views = cells_in_world(frame), len(images)
    index, z, _ = project(cells, cameras, focal, images.shape[1])
    pixel = images[..., :4].flatten(1, 2).gather(1, index[..., None].expand(-1, -1, 4)).float()
    inside, surface = pixel[..., 3] > 0, depth.flatten(1).gather(1, index).float()
    has, gap = surface > 0, surface - z  # gap > 0: the view looks through the cell
    on = has & (gap.abs() <= SURFACE)
    colors, near = (pixel[..., :3] / pixel[..., 3:].clamp(min=0.05)).clamp(max=1), (on & inside).float()[..., None]
    count = near.sum(dim=0).clamp(min=1)
    mean = (colors * near).sum(dim=0) / count
    spread = ((colors.square() * near).sum(dim=0) / count - mean.square()).clamp(min=0).mean(dim=-1).sqrt()

    def share(values):
        return values.float().mean(dim=0)

    short = (gap / 0.15).clamp(-1, 1) * has
    of_views = torch.stack((inside.all(dim=0).float(), 1 - share(inside), share(has & (gap > SURFACE)), share(on),
                            share(has & (gap < -SURFACE)), short.mean(dim=0), short.amax(dim=0), short.amin(dim=0),
                            4 * spread, torch.full_like(z[0], 2 / views)), dim=1)
    sides = (frame[1] - frame[0]).expand(len(cells), 3)
    numbers = torch.cat((of_views, mean, sides, 2 * unit_cells(frame.device) - 1), dim=1)
    return numbers.T.view(INPUTS, CELLS, CELLS, CELLS)


def object_folder(sample):
    """Folder of the object, with its renders in images/ and their cameras in global_transforms/."""
    return Path(sample.image_paths[0]).resolve().parents[2]


def render_files(folder):
    """Images and cameras [render,4,4] (OpenCV) of all renders of an object, those for training first."""
    paths, poses = [], []
    for part in ("train", "test"):
        frames = json.loads((folder / "global_transforms" / f"transforms_{part}.json").read_text())["frames"]
        paths += [folder / "images" / part / f"{i:03d}.png" for i in range(len(frames))]
        poses += [frame["transform_matrix"] for frame in frames]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("The training reads all renders of the training objects, but there is no "
                                f"{missing[0]}")
    return paths, to_opencv(torch.tensor(poses, dtype=torch.float32), "blender")


def outline(path):
    """128 x 128 cells of the image that contain a part of the object, packed into bits."""
    with Image.open(path) as image:
        alpha = np.asarray(image.convert("RGBA"))[..., 3]
    side = len(alpha) // COLOR_SIZE
    return np.packbits(alpha.reshape(COLOR_SIZE, side, COLOR_SIZE, side).max(axis=(1, 3)) > 0)


@torch.no_grad()
def true_shapes(views, frames):
    """Cells [48^3] of every training view set that lie in the outlines of all renders of its object."""
    members = {}
    for i in views.training.nonzero()[:, 0].tolist():
        members.setdefault(views.first[i].scene_id, []).append(i)
    shapes, start = {}, time.time()
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        for n, sets in enumerate(members.values(), 1):
            paths, cameras = render_files(object_folder(views.first[sets[0]]))
            outlines = np.unpackbits(np.stack(list(pool.map(outline, paths))), axis=1)
            outlines, cameras = torch.from_numpy(outlines).to(views.device).bool(), cameras.to(views.device)
            for i in sets:
                index = project(cells_in_world(frames[i]), cameras, views.focal, COLOR_SIZE)[0]
                shapes[i] = outlines.gather(1, index).float().mean(dim=0) > AGREE
            if n % 200 == 0:
                print(f"true shapes: {n}/{len(members)} objects, {time.time() - start:.0f}s", flush=True)
    return shapes


# ---------------------------------------------------------------- Network


class Residual(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, dim), nn.SiLU(), nn.Conv3d(dim, dim, 3, padding=1),
                               nn.GroupNorm(8, dim), nn.SiLU(), nn.Dropout3d(dropout), nn.Conv3d(dim, dim, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.f(x)


class Completer(nn.Module):
    """3D U-Net: what the context views say about every cell [set,INPUTS,CELLS,CELLS,CELLS] -> one logit per cell."""

    def __init__(self, dims: tuple[int, ...] = (24, 48, 96, 160)):
        super().__init__()
        self.stem = nn.Conv3d(INPUTS, dims[0], 3, padding=1)
        steps = list(zip(dims, dims[1:]))
        self.down = nn.ModuleList(nn.ModuleList((Residual(a), nn.Conv3d(a, b, 2, stride=2))) for a, b in steps)
        self.mid = nn.Sequential(Residual(dims[-1], 0.1), Residual(dims[-1], 0.1))
        self.up = nn.ModuleList(nn.ModuleList((nn.Conv3d(b, a, 1), Residual(a))) for a, b in steps)
        self.out = nn.Sequential(nn.GroupNorm(8, dims[0]), nn.SiLU(), nn.Conv3d(dims[0], 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        x, kept = self.stem(x), []
        for block, shrink in self.down:
            kept.append(block(x))
            x = shrink(kept[-1])
        x = self.mid(x)
        for (narrow, block), side in zip(reversed(self.up), reversed(kept)):
            x = block(F.interpolate(narrow(x), scale_factor=2, mode="nearest") + side)
        return self.out(x)[:, 0]


def turn_randomly(inputs: Tensor, truth: Tensor) -> tuple[Tensor, Tensor]:
    """A batch, mirrored and turned around the vertical axis. The positions of the cells stay those of the new place."""
    views, sides, place = inputs.split((INPUTS - SIZES, 3, 3), dim=1)
    for axis in (1, 2):
        if torch.rand(()) < 0.5:
            views, truth = views.flip(axis + 1), truth.flip(axis)
    if torch.rand(()) < 0.5:
        views, truth, sides = views.transpose(2, 3), truth.transpose(1, 2), sides[:, [1, 0, 2]]
    return torch.cat((views, sides, place), dim=1), truth


def completion_loss(logits: Tensor, truth: Tensor, hull: Tensor) -> Tensor:
    """Cross-entropy and Dice inside the outlines (hull). Cells outside of them are never part of the object."""
    def total(values):
        return values.sum(dim=(1, 2, 3))

    hull = hull.float()
    entropy = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    entropy = total(entropy * hull) / total(hull).clamp(min=50)
    guess, truth = logits.sigmoid() * hull, truth * hull
    return (entropy + 1 - (2 * total(guess * truth) + 10) / (total(guess) + total(truth) + 10)).mean()


# ---------------------------------------------------------------- Training and cache


class _Inputs:
    """completion_inputs() of every view set, from images and depth maps that stay on the device."""

    def __init__(self, views, frames):
        self.views, self.frames = views, frames
        used = sorted({views.image_rows[path] for sample in views.first for path in sample.image_paths})
        place = {row: n for n, row in enumerate(used)}
        self.images = torch.empty(len(used), COLOR_SIZE, COLOR_SIZE, 4, dtype=torch.uint8, device=views.device)
        for i in range(0, len(used), 1000):
            self.images[i:i + 1000] = torch.from_numpy(np.array(views.small[used[i:i + 1000]][..., :4])).to(views.device)
        self.rows = [[place[views.image_rows[path]] for path in sample.image_paths] for sample in views.first]
        self.depth = []
        for i in range(len(views)):
            depth = views.depth(i)
            at = ((torch.arange(COLOR_SIZE, device=views.device) + 0.5) / COLOR_SIZE * depth.shape[-1]).long()
            self.depth.append(depth[:, at][:, :, at].half())

    @torch.no_grad()
    def __call__(self, sets):
        return torch.stack([completion_inputs(self.images[self.rows[i]] / 255, self.depth[i], self.views.context[i],
                                              self.views.focal, self.frames[i]) for i in sets])


def assign_folds(names, training):
    """Object -> which network completes it, for the training objects. Whole objects are drawn into the folds."""
    objects = np.unique([name for name, known in zip(names, training) if known])
    np.random.default_rng(1).shuffle(objects)
    return {str(name): i % FOLDS for i, name in enumerate(objects)}


def _autocast(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def complete(network, inputs, sets):
    """Yields (view set, logits [48,48,48])."""
    network.eval()
    for part in np.array_split(sets, max(1, math.ceil(len(sets) / 12))):
        x = inputs(part)
        with _autocast(x.device):
            logits = network(x)
        yield from zip(part.tolist(), logits.float().masked_fill(x[:, 0] == 0, OUTSIDE).clamp(OUTSIDE, -OUTSIDE))


def train_fold(inputs, truth, train, held_out, epochs=None, seed=77):
    """A Completer for the objects of the held_out view sets, trained on the view sets in train."""
    torch.manual_seed(seed)
    order, device, epochs, size = np.random.default_rng(seed), inputs.views.device, epochs or EPOCHS, min(BATCH, len(train))
    network, steps, start = Completer().to(device), len(train) // size, time.time()
    optimizer = torch.optim.AdamW(network.parameters(), 1e-3, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1.5e-3, total_steps=steps * epochs, pct_start=0.1)
    for epoch in range(1, epochs + 1):
        network.train()
        for part in order.permutation(train)[:steps * size].reshape(-1, size):
            target = torch.stack([truth[i] for i in part.tolist()]).view(-1, *(CELLS,) * 3).float()
            x, target = turn_randomly(inputs(part), target)
            with _autocast(device):
                logits = network(x)
            loss = completion_loss(logits.float(), target, x[:, 0] > 0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        overlap = [((logits.flatten() > 0) & truth[i]).sum() / ((logits.flatten() > 0) | truth[i]).sum().clamp(min=1)
                   for i, logits in complete(network, inputs, held_out[::3])]
        print(f"  epoch {epoch}: overlap with the true shape {torch.stack(overlap).mean():.3f} on unseen objects, "
              f"{time.time() - start:.0f}s", flush=True)
    return network


def cache_completed_shapes(views, folder):
    """Trains the networks and completes all view sets (ContextViews). An interrupted cache goes on with the next network."""
    folder = Path(folder)
    if all((part / "sets.json").exists() for part in cache_parts(folder)):
        return
    if (folder / "done").exists():
        raise ValueError(f"The shapes in {folder} come from src/new_src_code, without a list of their view sets. Choose another "
                         "folder to build a new cache.")
    folder.mkdir(parents=True, exist_ok=True)
    grid = cell_grid(views.device)
    frames = torch.stack([open_space(views, i, grid) for i in range(len(views))])
    folds = assign_folds([sample.scene_id for sample in views.first], views.training.tolist())
    if len(folds) < 2:
        raise ValueError("The shape completion needs at least two training objects.")
    record = folder / "folds.json"
    if not record.exists() or json.loads(record.read_text()) != folds:  # Networks of another split can't be used.
        for file in folder.glob("fold?.pt"):
            file.unlink()
        record.write_text(json.dumps(folds))
    inputs, truth = _Inputs(views, frames), None
    fold, training = np.array([folds.get(sample.scene_id, 0) for sample in views.first]), views.training.numpy()
    logits = np.lib.format.open_memmap(folder / "logits.npy", "w+", np.float16, (len(views), *(CELLS,) * 3))
    for k in sorted(set(fold.tolist())):
        file = folder / f"fold{k}.pt"
        if file.exists():
            network = Completer().to(views.device)
            network.load_state_dict(torch.load(file, map_location=views.device, weights_only=True))
        else:
            print(f"shape completion, network {k + 1} of {FOLDS}", flush=True)
            truth = truth or true_shapes(views, frames)
            network = train_fold(inputs, truth, np.where(training & (fold != k))[0], np.where(training & (fold == k))[0])
            torch.save(network.state_dict(), file.with_suffix(".new"))
            file.with_suffix(".new").replace(file)
        for i, values in complete(network, inputs, np.where(fold == k)[0]):
            logits[i] = values.half().cpu().numpy()
    logits.flush()
    np.save(folder / "frames.npy", frames.cpu().numpy())
    (folder / "sets.json").write_text(json.dumps([set_name(sample) for sample in views.first]))  # Written last


class CompletedShapes:
    """Reads the cache by view set."""

    def __init__(self, folder):
        self.logits, self.frames = (load_parts(folder, f"{name}.npy", mmap_mode="r") for name in ("logits", "frames"))
        names = [tuple(name) for part in cache_parts(folder) for name in json.loads((part / "sets.json").read_text())]
        if len(names) != len(self.logits):
            raise ValueError(f"The cache {folder} holds {len(self.logits)} shapes for {len(names)} view sets.")
        self.place = {name: i for i, name in enumerate(names)}

    def row(self, sample):
        if set_name(sample) not in self.place:
            raise ValueError(f"There is no completed shape for {' '.join(set_name(sample))}. "
                             "Choose another folder to build a new cache.")
        return self.place[set_name(sample)]

    def read(self, sample, device):
        """Logits [48,48,48] and frame [2,3] of the view set of this sample."""
        row = self.row(sample)
        return tuple(torch.from_numpy(np.array(values[row])).to(device).float() for values in (self.logits, self.frames))
