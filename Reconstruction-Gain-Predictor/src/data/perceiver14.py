"""Inputs of Perceiver14 and Perceiver14V2: whole view sets on the device, one row per set or per candidate.

Keys of a batch, for S view sets with M candidates each, padded to T tokens and N context views:
    tokens [S,T,C]    DINOv2 features of the patches that show the object
    view, pad [S,T]   context view of every token, and True for padding
    rays [S,T,3]      direction through the patch center in the camera frame
    area [S,T,1]      share of the object in the token's image
    src [S*M,N,4,4], valid [S*M,N], cand [S*M,4,4]   context cameras, which are real, and candidates (OpenCV)
    tests [14,3], radius                             directions of the test cameras, and distance of all cameras
Perceiver14Data adds the looks of the patches and the visual hull, src/data/perceiver14v2.py the depth maps.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from src.data.batches import collate_cameras
from src.data.records import sample_key, signed_gains
from src.data.splits import view_sets
from src.utils.file_io import resolve_reference
from src.utils.geometry import TEST_VIEW_DIRECTIONS
from src.utils.manifest import load_manifest
from src.utils.visual_hull import carve_hull, hull_visibility

HULL_POINTS = 256
HULL_EXTENT = 0.4  # Half the side of the hull's cube, as a share of the distance of the cameras.


def view_scores(samples, manifest):
    """[sample,14,2,2] in double precision: on every test view, without and with the candidate, PSNR in dB and SSIM (nan if
    it was not measured), read from the results.json files."""
    folder = Path(manifest).resolve().parent
    sources = {sample_key(sample): sample.source_results for sample in load_manifest(manifest)}
    records, scores = {}, []
    for sample in samples:
        repeats = []
        for key in sample.label_sources or (sample_key(sample),):  # load_actions() averages repeated measurements.
            _, experiment, candidate = key.split("\x1f")
            if sample.label_kind == "redundancy_control":
                candidate = "base"  # It repeats a context camera. Some files don't list its scores.
            if sources[key] not in records:
                payload = json.loads(resolve_reference(sources[key], folder).read_text())
                payload = payload.get("results", payload) if isinstance(payload, dict) else payload
                records[sources[key]] = payload if isinstance(payload, list) else [payload]
            record, = (r for r in records[sources[key]] if r["experiment_id"] == experiment)
            views = [[(view["PSNR"], view.get("SSIM", math.nan)) for block in ("metrics", "face_metrics")
                      for _, view in sorted(record[block][name]["per_view"].items())] for name in ("base", candidate)]
            repeats.append(np.stack(views, axis=1))
        scores.append(np.mean(repeats, axis=0))
    scores = torch.from_numpy(np.stack(scores))
    gains = (scores[:, :, 1, 0] - scores[:, :, 0, 0]).float()
    if gains.shape[1] != len(TEST_VIEW_DIRECTIONS) or not torch.allclose(gains.mean(dim=1), signed_gains(samples), atol=1e-4):
        raise ValueError("The gains on the 14 test views do not average to the gains of the manifest. "
                         "Build it with dataset.py --metrics-key metrics_14view.")
    return scores


def view_psnr(samples, manifest):
    """[sample,14,2]: the PSNR of view_scores()."""
    return view_scores(samples, manifest)[..., 0]


def view_gains(samples, manifest):
    """[sample,14]: candidate PSNR minus base PSNR in dB on every test view."""
    return view_psnr(samples, manifest).diff(dim=2)[..., 0].float()


def patch_rays(intrinsics, side, device):
    """[patch,3]: directions through the patch centers in the camera frame."""
    fx, fy, cx, cy = intrinsics
    ticks = (torch.arange(side, device=device) + 0.5) / side
    y, x = torch.meshgrid(ticks, ticks, indexing="ij")
    return F.normalize(torch.stack(((x - cx) / fx, (y - cy) / fy, torch.ones_like(x)), dim=-1), dim=-1).flatten(0, 1)


def object_patches(masks, side):
    """[image,side^2]: True for patches that show the object. An empty image keeps its middle patch."""
    keep = (F.adaptive_max_pool2d(masks[:, None].float(), side)[:, 0] > 0).flatten(1)
    keep[:, side * side // 2] |= ~keep.any(dim=1)
    return keep


def patch_looks(looks, masks, side):
    """[image,patch,10]: means and spreads of R, G, B and edges in every patch, its strongest edge, and its share of the
    object. looks and masks as in image_maps()."""
    looks = looks.float()
    mean = F.adaptive_avg_pool2d(looks, side)
    spread = (F.adaptive_avg_pool2d(looks * looks, side) - mean * mean).clamp(min=1e-6).sqrt()
    parts = (mean, spread, F.adaptive_max_pool2d(looks[:, 3:], side), F.adaptive_avg_pool2d(masks[:, None].float(), side))
    return torch.cat(parts, dim=1).flatten(2).transpose(1, 2)


def scaling(values):
    return values.mean(dim=0), values.std(dim=0).clamp(min=1e-6)


def scale(values, mean_and_scale):
    return (values - mean_and_scale[0]) / mean_and_scale[1]


class ViewSetData:
    """What both models need. The tokens of all images stay on the device, because every epoch reads all of them."""

    def __init__(self, samples, groups, gains, features, maps, device):
        """groups: rows of the samples for every split. gains: view_gains().
        features, maps: results of cache_image_features() and cache_image_maps()."""
        self.samples, self.device = samples, torch.device(device)
        self.rows = {name: view_sets(samples, rows) for name, rows in groups.items()}
        intrinsics = {k for sample in samples for k in (*sample.context_intrinsics, sample.candidate_intrinsics)}
        if len(intrinsics) != 1:
            raise ValueError("Perceiver14 needs the same intrinsics for all cameras.")
        self.intrinsics, = intrinsics
        cameras = collate_cameras(samples)
        self.gains = gains.to(self.device)
        self.src = cameras["context_poses"].unflatten(-1, (4, 4)).to(self.device)
        self.cand = cameras["candidate_pose"].view(-1, 4, 4).to(self.device)
        self.valid = cameras["mask"].to(self.device)
        self.radius = self.cand[:, :3, 3].norm(dim=1).mean().item()
        self.tests = torch.tensor(TEST_VIEW_DIRECTIONS, device=self.device)

        array, feature_rows = features
        masks, looks, map_rows = maps
        paths = sorted(feature_rows, key=feature_rows.get)  # In the order of the cache, so that reading it is fast
        rows, map_rows = ([table[path] for path in paths] for table in (feature_rows, map_rows))
        self.masks = torch.from_numpy(masks[map_rows])
        self.side, self.feature_dim = array.shape[1], array.shape[-1]
        self.rays = patch_rays(self.intrinsics, self.side, self.device)
        keep = object_patches(self.masks, self.side)
        ends = keep.sum(dim=1).cumsum(0).tolist()
        self.starts = [0, *ends]
        self.cell = keep.nonzero()[:, 1].to(self.device)
        self.tokens = torch.empty(ends[-1], self.feature_dim, dtype=torch.float16, device=self.device)
        self.looks = torch.empty(ends[-1], 10, device=self.device)
        self.area = torch.empty(ends[-1], 1, device=self.device)
        for i in range(0, len(paths), 512):
            part = slice(i, i + 512)
            here, on = slice(self.starts[i], self.starts[min(i + 512, len(paths))]), keep[part].to(self.device)
            mask = self.masks[part].to(self.device)
            self.tokens[here] = torch.from_numpy(array[rows[part]]).to(self.device).flatten(1, 2)[on]
            self.looks[here] = patch_looks(torch.from_numpy(looks[map_rows[part]]).to(self.device), mask, self.side)[on]
            self.area[here] = mask.float().mean(dim=(1, 2))[:, None].expand(-1, on.shape[1])[on][:, None]

        image = {path: i for i, path in enumerate(paths)}
        # Of every view set, by its first row: all its rows, its images, and its tokens with their views
        self.images, self.lists = {}, {}
        self.set_rows = {int(rows[0]): rows.to(self.device) for part in self.rows.values() for rows in part}
        for row in self.set_rows:
            self.images[row] = [image[path] for path in samples[row].image_paths]
            if not (self.src[self.set_rows[row]] == self.src[row]).all():
                raise ValueError("All candidates of a view set must list its images in the same order.")
            parts = [torch.arange(self.starts[i], self.starts[i + 1]) for i in self.images[row]]
            views = [torch.full((len(part),), n) for n, part in enumerate(parts)]
            self.lists[row] = torch.cat(parts).to(self.device), torch.cat(views).to(self.device)

    def scene(self):
        """What a model needs besides its weights to read new images."""
        return {"radius": self.radius, "intrinsics": self.intrinsics}

    def targets(self, rows):
        return self.gains[rows.flatten().to(self.device)]

    def batch(self, rows):
        """rows: [view set, candidate], whole rows of self.rows."""
        lists = [self.lists[row] for row in rows[:, 0].tolist()]
        token = pad_sequence([tokens for tokens, _ in lists], batch_first=True, padding_value=-1)
        pad, token, flat = token < 0, token.clamp(min=0), rows.flatten().to(self.device)
        return {"tokens": self.tokens[token].float(), "view": pad_sequence([views for _, views in lists], batch_first=True),
                "pad": pad, "rays": self.rays[self.cell[token]], "area": self.area[token], "src": self.src[flat],
                "valid": self.valid[flat], "cand": self.cand[flat], "tests": self.tests, "radius": self.radius,
                "token_rows": token}


class Perceiver14Data(ViewSetData):
    """Adds the looks of every token, [S,T,10], and the visual hull with P points of every view set:
    hull_points, hull_normals [S,P,3], hull_valid [S,P], hull_volume [S], and which points the cameras see past the hull,
    hull_context [S,N,P], hull_tests [S,14,P] and hull_candidates [S,M,P]."""

    def __init__(self, *args):
        super().__init__(*args)
        self.looks_scaling = scaling(self.looks)
        self.looks = scale(self.looks, self.looks_scaling)
        start = time.time()
        self.hulls = {row: self._hull(row) for row in self.set_rows}
        print(f"carved {len(self.hulls)} visual hulls in {time.time() - start:.0f}s", flush=True)

    @torch.no_grad()
    def _hull(self, row):
        cameras, extent = self.src[row][self.valid[row]], self.radius * HULL_EXTENT
        filled, points, normals = carve_hull(self.masks[self.images[row]].to(self.device), cameras, self.intrinsics, extent,
                                             HULL_POINTS)
        candidates = self.cand[self.set_rows[row]]
        centers = torch.cat((cameras[:, :3, 3], self.tests * self.radius, candidates[:, :3, 3]))
        sees = F.pad(hull_visibility(filled, points, normals, centers, extent), (0, HULL_POINTS - len(points)))
        context, tests, candidates = sees.split((len(cameras), len(self.tests), len(candidates)))
        missing = (0, 0, 0, HULL_POINTS - len(points))
        return {"hull_points": F.pad(points, missing).half(), "hull_normals": F.pad(normals, missing).half(),
                "hull_valid": torch.arange(HULL_POINTS, device=self.device) < len(points),
                "hull_volume": filled.float().mean(), "hull_tests": tests, "hull_candidates": candidates,
                "hull_context": F.pad(context, (0, 0, 0, self.src.shape[1] - len(cameras)))}

    def scene(self):
        return super().scene() | {"looks_scaling": self.looks_scaling}

    def batch(self, rows):
        batch = super().batch(rows)
        hulls = [self.hulls[row] for row in rows[:, 0].tolist()]
        hulls = {name: torch.stack([hull[name] for hull in hulls]) for name in hulls[0]}
        hulls = {name: values.float() if values.is_floating_point() else values for name, values in hulls.items()}
        return batch | hulls | {"looks": self.looks[batch["token_rows"]]}
