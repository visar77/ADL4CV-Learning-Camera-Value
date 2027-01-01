"""Inputs of TwoShapeNet: the tokens as surface points, and numbers on the unknown part of the shape.

Added to a batch of src/data/perceiver14.py, for S view sets with M candidates each and T tokens:
    looks [S,T,10]                             color, edges and mask share of the patches, as for Perceiver14
    point, normal, numbers, by_test, by_candidate   as in src/data/perceiver14v2.py, from depth maps of DA3
    shape [S*M,14,SHAPE_NUMBERS]               what is unseen, badly seen or covered by ghosts in every test view, and how
                                               much of that the candidate fixes
    overall [S*M,OVERALL_NUMBERS]              the same for the candidate as a whole, and the texture of the context images

The shape numbers are computed once from the full images and the depth maps, and cached on disk.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import time

import numpy as np
import torch

from src.data.image_features import load_rgba
from src.data.perceiver14 import scale, scaling
from src.data.perceiver14v2 import SurfaceTokenData
from src.data.records import sample_key
from src.data.shape_numbers import cell_grid, shape_numbers
from src.models.da3 import correct_depth
from src.utils.geometry import look_at_center


class ShapeNumbers:
    """The shape numbers of all view sets, computed once. A subclass has samples, set_rows, cand, tests, radius, focal, device,
    read_depth() and context_cameras()."""

    def _shape_numbers(self, folder):
        """[sample,14,SHAPE_NUMBERS] and [sample,OVERALL_NUMBERS] from the cache, nan for samples outside of the view sets."""
        index, files = folder / "samples.json", [folder / f"{name}.npy" for name in ("shape", "overall")]
        if not index.exists():
            folder.mkdir(parents=True, exist_ok=True)
            for file, values in zip(files, self._measure_shapes()):
                np.save(file, values)
            index.write_text(json.dumps([sample_key(self.samples[row]) for row in self._rows()]))  # Written last
        place = {key: i for i, key in enumerate(json.loads(index.read_text()))}
        rows = self._rows()
        missing = sum(sample_key(self.samples[row]) not in place for row in rows)
        if missing:
            raise ValueError(f"The cache {folder} has no shape numbers for {missing} of {len(rows)} samples. "
                             "Choose another folder to build a new cache.")
        places = [place[sample_key(self.samples[row])] for row in rows]
        output = []
        for file in files:
            values = torch.from_numpy(np.load(file)[places])
            full = torch.full((len(self.samples), *values.shape[1:]), torch.nan, dtype=values.dtype)
            full[rows] = values
            output.append(full.to(self.device))
        return output

    def _rows(self):
        return [row for rows in self.set_rows.values() for row in rows.tolist()]

    def _measure_shapes(self):
        """The arrays of the cache, in the order of _rows()."""
        cells, tests, parts, start = cell_grid(self.device), look_at_center(self.tests * self.radius), [], time.time()
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for i, (row, rows) in enumerate(self.set_rows.items(), 1):
                rgba = torch.stack(list(pool.map(load_rgba, self.samples[row].image_paths))).to(self.device).float() / 255
                shape, overall = shape_numbers(rgba, self.read_depth(row)[0], self.context_cameras(row),
                                               self.cand[rows], tests, self.focal, cells)
                parts.append((shape.half().cpu().numpy(), overall.cpu().numpy()))
                if i % 200 == 0:
                    print(f"shape numbers: {i}/{len(self.set_rows)} view sets, {time.time() - start:.0f}s", flush=True)
        shape, overall = (np.concatenate(arrays) for arrays in zip(*parts))
        if not (np.isfinite(shape).all() and np.isfinite(overall).all()):
            raise ValueError("Some shape numbers are not finite.")
        return shape, overall


class TwoShapeData(ShapeNumbers, SurfaceTokenData):
    def __init__(self, *args, folder):
        """folder: cache of the shape numbers. It is built if it is missing."""
        super().__init__(*args)
        start = time.time()
        self.looks_scaling = scaling(self.looks)
        self.looks = scale(self.looks, self.looks_scaling)
        self.geometry = {row: self._read_tokens(row)[0] for row in self.set_rows}
        self._scale_numbers()
        print(f"surfaces of {len(self.geometry)} view sets in {time.time() - start:.0f}s", flush=True)
        self.shape, self.overall = self._shape_numbers(Path(folder))

    def read_depth(self, row):
        depth, confidence = super().read_depth(row)
        return correct_depth(depth, self.radius), confidence

    def context_cameras(self, row):
        return self.src[row][self.valid[row]]

    def scene(self):
        return super().scene() | {"looks_scaling": self.looks_scaling}

    def batch(self, rows):
        flat = rows.flatten().to(self.device)
        batch = super().batch(rows)
        return batch | {"looks": self.looks[batch["token_rows"]], "shape": self.shape[flat].float(),
                        "overall": self.overall[flat]}
