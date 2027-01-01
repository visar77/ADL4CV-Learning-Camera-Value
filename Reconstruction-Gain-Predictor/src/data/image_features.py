"""Patch features and small mask and color maps of all images, cached on disk, and padded batches of view sets."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os

from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

from src.data.batches import collate_cameras
from src.utils.file_io import PROJECT_ROOT

RESERVED_MEMORY = 2.5e9  # GPU bytes left for the model when the training features move to the GPU.


def _load_image(path, image_size):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)


def cache_parts(folder):
    """The caches that a cache folder stands for: those in its parts.json, relative to the folder, or the folder itself. This
    way, new objects can get a cache of their own and be read together with the old ones."""
    folder = Path(folder)
    parts = folder / "parts.json"
    return [folder / part for part in json.loads(parts.read_text())] if parts.exists() else [folder]


class JoinedArrays:
    """Arrays read as one along their first axis, without copying them. Takes a number, a slice or a list of rows."""

    def __init__(self, arrays):
        if len({(array.shape[1:], array.dtype) for array in arrays}) != 1:
            raise ValueError("The parts of a cache must have arrays of the same shape and type.")
        self.arrays, self.dtype = arrays, arrays[0].dtype
        self.starts = np.cumsum([0] + [len(array) for array in arrays])
        self.shape = (int(self.starts[-1]), *arrays[0].shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        if isinstance(rows, slice):
            rows = np.arange(len(self))[rows]
        rows = np.asarray(rows)
        if rows.size and not (0 <= rows.min() and rows.max() < len(self)):
            raise IndexError("Row outside of the joined arrays.")
        part = np.searchsorted(self.starts, rows, side="right") - 1
        if rows.ndim == 0:
            return self.arrays[part][rows - self.starts[part]]
        output = np.empty((*rows.shape, *self.shape[1:]), self.dtype)
        for i, array in enumerate(self.arrays):
            here = part == i
            if here.any():
                output[here] = array[rows[here] - self.starts[i]]
        return output


def load_parts(folder, name, **options):
    """The array with this file name in a cache folder, joined if the cache has parts."""
    arrays = [np.load(part / name, **options) for part in cache_parts(folder)]
    return arrays[0] if len(arrays) == 1 else JoinedArrays(arrays)


def _is_complete(folder):
    return all((part / "images.json").exists() for part in cache_parts(folder))


def _write_index(index, paths):
    """Written after the arrays, so an interrupted cache is rebuilt."""
    index.write_text(json.dumps([os.path.relpath(path, PROJECT_ROOT) for path in paths]))


def _read_index(index, paths):
    names = [name for part in cache_parts(index.parent) for name in json.loads((part / index.name).read_text())]
    rows = {os.path.normpath(PROJECT_ROOT / name): i for i, name in enumerate(names)}
    missing = sum(os.path.abspath(path) not in rows for path in paths)
    if missing:
        raise ValueError(f"The feature cache {index.parent} is missing {missing} of {len(paths)} images. "
                         "Choose another folder to build a new cache.")
    return {path: rows[os.path.abspath(path)] for path in paths}


@torch.no_grad()
def cache_image_features(backbone, paths, folder, image_size, device, chunk=32):
    """Features [image,H,W,C] as a float16 array on disk, and the row of every path in it.

    An existing cache must contain all paths. It is found by image path, so it doesn't notice changed images.
    """
    index, array = Path(folder) / "images.json", Path(folder) / "features.npy"
    if not _is_complete(folder):
        index.parent.mkdir(parents=True, exist_ok=True)
        shape = (len(paths), *backbone.grid_size((image_size, image_size)), backbone.out_dim)
        features = np.lib.format.open_memmap(array, "w+", np.float16, shape)
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for i in range(0, len(paths), chunk):
                images = torch.stack(list(pool.map(lambda path: _load_image(path, image_size), paths[i:i + chunk])))
                features[i:i + chunk] = backbone(images[None].to(device).float() / 255)[0].half().cpu().numpy()
                if i // chunk % 100 == 0:
                    print(f"features: {i}/{len(paths)} images", flush=True)
        features.flush()
        _write_index(index, paths)
    rows = _read_index(index, paths)
    features = load_parts(folder, array.name, mmap_mode="r")
    grid = (*backbone.grid_size((image_size, image_size)), backbone.out_dim)
    if features.shape[1:] != grid:
        raise ValueError(f"The feature cache {folder} has shape {features.shape}, but the backbone gives {grid} per image.")
    return features, rows


def load_rgba(path):
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGBA"))).permute(2, 0, 1)


def image_maps(rgba, mask_size=128, look_size=32):
    """Masks [image,mask_size,mask_size] and looks [image,4,look_size,look_size] of RGBA images in [0, 1].

    The mask is the object grown by one cell, so that thin parts survive. The looks are the mean color of the object in
    every cell and the square root of the mean edge strength inside it, without the outline, or 0 without the object.
    """
    alpha = (rgba[:, 3:] > 0).float()
    masks = F.max_pool2d(F.adaptive_max_pool2d(alpha, mask_size), 3, stride=1, padding=1)[:, 0] > 0
    rgb = rgba[:, :3] * rgba[:, 3:]
    gray = (rgb * rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    sobel = gray.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
    slopes = F.conv2d(gray, torch.stack((sobel, sobel.T))[:, None], padding=1)
    inner = 1 - F.max_pool2d(1 - alpha, 5, stride=1, padding=2)

    def mean_where(values, weight):
        share = F.adaptive_avg_pool2d(weight, look_size)
        return torch.where(share > 0, F.adaptive_avg_pool2d(values, look_size) / share.clamp(min=1e-4), 0.0)

    edges = mean_where(slopes.norm(dim=1, keepdim=True) * inner, inner).sqrt()
    return masks, torch.cat((mean_where(rgb, rgba[:, 3:]), edges), dim=1)


@torch.no_grad()
def cache_image_maps(paths, folder, device, chunk=64):
    """The arrays of image_maps() for all images, and the row of every path in them. Follows cache_image_features()."""
    index, files = Path(folder) / "images.json", [Path(folder) / f"{name}.npy" for name in ("masks", "looks")]
    if not _is_complete(folder):
        index.parent.mkdir(parents=True, exist_ok=True)
        parts = []
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for i in range(0, len(paths), chunk):
                rgba = torch.stack(list(pool.map(load_rgba, paths[i:i + chunk]))).to(device).float() / 255
                masks, looks = image_maps(rgba)
                parts.append((masks.cpu().numpy(), looks.half().cpu().numpy()))
                if i // chunk % 100 == 0:
                    print(f"image maps: {i}/{len(paths)} images", flush=True)
        for file, arrays in zip(files, zip(*parts)):
            np.save(file, np.concatenate(arrays))
        _write_index(index, paths)
    return *(load_parts(folder, file.name) for file in files), _read_index(index, paths)


class FeatureBatches:
    """Model inputs of the requested samples, padded to the most context views in each batch.

    The features of the `resident` samples stay in GPU memory if they fit, because training rereads them every epoch.
    """

    def __init__(self, samples, features, image_rows, device, resident):
        cameras = collate_cameras(samples)
        self.context, self.candidate, self.mask = (cameras[k] for k in ("context_poses", "candidate_pose", "mask"))
        self.views = self.mask.sum(dim=1)
        self.images = torch.zeros(self.mask.shape, dtype=torch.long)
        for i, sample in enumerate(samples):
            self.images[i, :self.views[i]] = torch.tensor([image_rows[path] for path in sample.image_paths])
        self.features, self.device = features, torch.device(device)
        self.slot = torch.full((len(features),), -1)
        wanted = self.images[resident][self.mask[resident]].unique()
        if (self.device.type == "cuda"
                and torch.cuda.mem_get_info(self.device)[0] > len(wanted) * features[0].nbytes + RESERVED_MEMORY):
            self.resident = torch.empty(len(wanted), *features.shape[1:], dtype=torch.float16, device=self.device)
            for i in range(0, len(wanted), 256):
                self.resident[i:i + 256] = torch.from_numpy(features[wanted[i:i + 256].numpy()])
            self.slot[wanted] = torch.arange(len(wanted))

    def _read(self, images):
        slots = self.slot[images]
        if (slots >= 0).all():
            return self.resident[slots.to(self.device)]
        unique, inverse = images.unique(return_inverse=True)  # Candidates of one context share its images.
        return torch.from_numpy(self.features[unique.numpy()]).to(self.device)[inverse.to(self.device)]

    def by_views(self, rows):
        """Sort by view count, so that batches need little padding. Whole view sets stay together."""
        return rows[self.views[rows].argsort(stable=True)]

    def __call__(self, rows, size):
        """Yield the rows of each batch and the arguments of MultiViewCandidatePredictor.predict_from_features()."""
        for chunk in rows.split(size):
            mask = self.mask[chunk, :int(self.views[chunk].max())]
            values = self._read(self.images[chunk, :mask.shape[1]][mask])
            features = torch.zeros(*mask.shape, *values.shape[1:], device=self.device)
            features[mask.to(self.device)] = values.float()
            yield chunk, (features, self.context[chunk, :mask.shape[1]].to(self.device),
                          self.candidate[chunk].to(self.device), mask.to(self.device))
