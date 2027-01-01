"""Depth maps of all view sets, computed once and cached on disk.

A depth model sees all context images of a view set together, so an image that belongs to two view sets has two depth maps.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.data.batches import collate_cameras
from src.data.image_features import cache_parts, load_parts, load_rgba
from src.data.records import sample_key

SAVE_EVERY = 50  # View sets after which an interrupted cache can go on.


@torch.no_grad()
def cache_depth_maps(samples, sets, folder, load_model, side, device):
    """Depth and confidence of every context image, at half the side of the model's images. 0 outside of the object.

    sets: rows of the samples as [view set, candidate]. load_model() returns the network, for example VGGTDepth, which is
    called with RGBA images [view,4,side,side], cameras and the focal length. An interrupted cache goes on where it stopped.
    """
    folder = Path(folder)
    index, partial, progress = (folder / name for name in ("sets.json", "sets.partial.json", "progress.txt"))
    if all((part / index.name).exists() for part in cache_parts(folder)):
        return
    folder.mkdir(parents=True, exist_ok=True)
    keys = [[sample_key(samples[row]) for row in rows] for rows in sets.tolist()]
    first = [samples[row] for row in sets[:, 0].tolist()]
    ends = np.cumsum([len(sample.image_paths) for sample in first])
    done, files = 0, [folder / f"{name}.npy" for name in ("depth", "conf")]
    if progress.exists() and json.loads(partial.read_text()) == keys:
        done = int(progress.read_text())
        arrays = [np.load(file, mmap_mode="r+") for file in files]
    else:
        shape = (int(ends[-1]), side // 2, side // 2)
        arrays = [np.lib.format.open_memmap(file, "w+", np.float16, shape) for file in files]
        partial.write_text(json.dumps(keys))
    network, start = load_model(), time.time()
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        for i in range(done, len(first)):
            rgba = torch.stack(list(pool.map(load_rgba, first[i].image_paths))).to(device).float() / 255
            rgba = torch.cat((rgba[:, :3] * rgba[:, 3:], rgba[:, 3:]), dim=1)
            rgba = F.interpolate(rgba, (side, side), mode="bilinear", align_corners=False)
            cameras = collate_cameras([first[i]])["context_poses"].view(-1, 4, 4).to(device)
            maps = network(rgba, cameras, first[i].candidate_intrinsics[0])
            solid = rgba[:, 3, ::2, ::2] > 0.99
            for array, values in zip(arrays, maps):
                values = torch.where(solid, values[:, ::2, ::2], 0.0)
                array[ends[i] - len(rgba):ends[i]] = values.half().cpu().numpy()
            if (i + 1) % SAVE_EVERY == 0:
                for array in arrays:
                    array.flush()
                progress.with_suffix(".new").write_text(str(i + 1))
                progress.with_suffix(".new").replace(progress)  # A crash can't leave it empty.
                print(f"depth maps: {i + 1}/{len(first)} view sets, {time.time() - start:.0f}s", flush=True)
    for array in arrays:
        array.flush()
    partial.replace(index)  # Renamed last: without sets.json the cache isn't complete.
    progress.unlink(missing_ok=True)


class DepthMaps:
    """Reads the cache by view set."""

    def __init__(self, folder, samples):
        folder = Path(folder)
        self.depth, self.confidence = (load_parts(folder, f"{name}.npy", mmap_mode="r") for name in ("depth", "conf"))
        views = {sample_key(sample): len(sample.image_paths) for sample in samples}
        self.place, end = {}, 0
        for keys in [keys for part in cache_parts(folder) for keys in json.loads((part / "sets.json").read_text())]:
            if keys[0] not in views:
                raise ValueError(f"The depth cache {folder} belongs to another dataset. Choose another folder.")
            begin, end = end, end + views[keys[0]]
            self.place |= dict.fromkeys(keys, slice(begin, end))
        if len(self.depth) != end:
            raise ValueError(f"The depth cache {folder} holds {len(self.depth)} depth maps, but its view sets have {end} images.")

    def rows(self, sample):
        """Where the maps of the view set of this sample are in the arrays, as a slice in the order of its images."""
        if sample_key(sample) not in self.place:
            raise ValueError("The depth cache has no maps for some view sets. Choose another folder to build a new cache.")
        return self.place[sample_key(sample)]

    def read(self, sample, device):
        """Depth and confidence [view,S,S] of the view set of this sample, in the order of its images."""
        rows = self.rows(sample)
        return tuple(torch.from_numpy(np.array(x[rows])).to(device).float() for x in (self.depth, self.confidence))
