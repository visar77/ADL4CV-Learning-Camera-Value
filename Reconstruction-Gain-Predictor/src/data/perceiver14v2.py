"""Inputs of Perceiver14V2: the tokens as surface points, and what every camera sees of the surface.

SurfaceTokenData holds the part that TwoShapeNet needs as well: point, normal, numbers, by_test and by_candidate.

Added to a batch of src/data/perceiver14.py, for S view sets with M candidates each and T tokens:
    point, normal [S,T,3]   surface point of the token in the world, and its normal
    numbers [S,T,8]         depth, relief, log confidence, share of the patch with depth, how straight its own view sees it,
                            share of the other views that see it, how straight the best of them does, depth disagreement
    decoded [S,T,5]         color, edges and squared brightness, decoded from the DINOv2 features
    by_test [S,T,14], by_candidate [S*M,T]   how straight the test views and the candidate see the token, 0 if they don't
    surface [S*M,14,...]    surface_numbers() and budget_numbers()

All of it is computed once from the depth maps, when the data is loaded. With known cameras, moving a point into another
view by its depth gives the match that a point track would give.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from src.data.perceiver14 import ViewSetData, scale, scaling
from src.data.surface_numbers import (BUDGET_NUMBERS, LOOKS, VIEW_NUMBERS, budget_numbers, decode_looks, fit_decoder,
                                      point_costs, surface_numbers)
from src.utils.geometry import look_at_center
from src.utils.surface import Surface, facing, fuse, project, surface_points, unseen_surface

SAMPLES = 8            # Depth samples along a side of a patch
REACH = 1.5            # Points further from the center are errors of the depth maps: the objects fit into a radius of 1.1.
DECODER_PATCHES = 200000


class SurfaceTokenData(ViewSetData):
    """Puts the tokens on the surface that the depth maps show. A subclass fills self.geometry with _read_tokens() for every
    view set, and then calls _scale_numbers()."""

    def __init__(self, samples, groups, gains, features, maps, device, depth_maps):
        super().__init__(samples, groups, gains, features, maps, device)
        fx, fy, cx, cy = self.intrinsics
        if max(abs(fx - fy), abs(cx - 0.5), abs(cy - 0.5)) > 1e-6:
            raise ValueError("Depth maps need square pixels and a centered image.")
        self.focal, self.depth_maps = fx, depth_maps
        self.scaling, self.geometry = {}, {}

    def read_depth(self, row):
        """Depth and confidence [view,S,S] of the view set with this first row."""
        return self.depth_maps.read(self.samples[row], self.device)

    def _scale_numbers(self):
        training = self.rows["train"][:, 0].tolist()
        self.scaling["numbers"] = scaling(torch.cat([self.geometry[row]["numbers"] for row in training]))
        for geometry in self.geometry.values():
            geometry["numbers"] = scale(geometry["numbers"], self.scaling["numbers"]).half()

    @torch.no_grad()
    def _read_tokens(self, row):
        """Geometry of the tokens of a view set, the surface that its depth maps show, the depth maps without wrong points,
        and the confidence of every point of the surface."""
        depth, confidence = self.read_depth(row)
        context, (tokens, views) = self.src[row][self.valid[row]], self.lists[row]
        K, cells, own = len(context), self.cell[tokens], torch.arange(len(tokens), device=self.device)
        cameras = torch.cat((context, look_at_center(self.tests * self.radius), self.cand[self.set_rows[row]]))
        points, normals, has, smooth = surface_points(depth, context, self.focal)
        wrong = points.norm(dim=-1) > REACH
        depth, has, smooth = depth.masked_fill(wrong, 0), has & ~wrong, smooth & ~wrong

        # One point for every token: the pixel of median depth
        count = self.side * SAMPLES
        at = ((torch.arange(count, device=self.device) + 0.5) / count * depth.shape[-1]).long()

        def patches(values):  # [view,S,S,...] -> [token,SAMPLES^2,...]
            values = values[:, at][:, :, at].unflatten(2, (self.side, SAMPLES)).unflatten(1, (self.side, SAMPLES))
            return values.transpose(2, 3).flatten(3, 4).flatten(1, 2)[views, cells]

        def mean(values, weights):
            return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)

        z, seen = patches(depth), patches(has)
        count = seen.sum(dim=1)
        middle = z.masked_fill(~seen, torch.inf).sort(dim=1).indices
        middle = middle.gather(1, ((count - 1).clamp(min=0) // 2)[:, None])[:, 0]
        # A patch without depth (thin parts, outlines) gets the point where its ray passes the center of the object.
        empty, rays = count == 0, (context[views, :3, :3] @ self.rays[cells][..., None])[..., 0]
        level = torch.where(empty, self.radius * self.rays[cells][:, 2], z[own, middle])
        point = torch.where(empty[:, None], context[views, :3, 3] + self.radius * rays, patches(points)[own, middle])
        normal = mean(patches(normals), patches(smooth)[..., None].float())
        normal = torch.where(normal.norm(dim=-1, keepdim=True) > 1e-3, F.normalize(normal, dim=-1), -rays)
        relief = mean((z - level[:, None]).clamp(-0.3, 0.3).square(), seen.float()).sqrt()

        keep = smooth if smooth.sum() >= 50 else has
        fused, outward, sureness = fuse(points[keep], normals[keep], confidence[keep].clamp(min=1))
        surface = Surface(fused, outward, cameras, self.focal)
        toward = facing(point, normal, cameras)
        straight = toward.clamp(min=0) * surface.sees(point)  # [camera, token]
        others = straight[:K].masked_fill(views == torch.arange(K, device=self.device)[:, None], 0.0)
        index, along, inside = project(point, context, self.focal, depth.shape[-1])
        there = depth.flatten(1).gather(1, index)
        match = inside & (there > 0) & (others > 0)
        gap = ((along - there).abs().clamp(max=0.2) * match).sum(dim=0) / match.sum(dim=0).clamp(min=1)
        numbers = torch.stack((
            level - self.radius, relief, mean(patches(confidence).clamp(min=1).log(), seen.float()), count / seen.shape[1],
            toward[views, own], (others > 0).sum(dim=0) / max(K - 1, 1), others.amax(dim=0), gap), dim=1)
        geometry = {"point": point.half(), "normal": normal.half(), "numbers": numbers,
                    "by_test": straight[K:K + len(self.tests)].T.half(),
                    "by_candidate": straight[K + len(self.tests):].half()}
        return geometry, surface, depth, sureness

    def scene(self):
        return super().scene() | {"scaling": self.scaling}

    def batch(self, rows):
        batch = super().batch(rows)
        sets = [self.geometry[row] for row in rows[:, 0].tolist()]
        for name in ("point", "normal", "numbers", "by_test"):
            batch[name] = pad_sequence([geometry[name] for geometry in sets], batch_first=True).float()
        by_candidate = pad_sequence([geometry["by_candidate"].T for geometry in sets], batch_first=True).float()
        batch["by_candidate"] = by_candidate.transpose(1, 2).flatten(0, 1)
        return batch


class Perceiver14V2Data(SurfaceTokenData):
    def __init__(self, *args):
        super().__init__(*args)
        start = time.time()
        self.decoder = self._fit_decoder()
        del self.looks  # The model gets no color from the images, only what the decoder reads from the features.
        self.decoded = torch.cat([decode_looks(tokens.float(), self.decoder) for tokens in self.tokens.split(200000)])
        self.scaling["decoded"] = scaling(self.decoded)
        self.surface = torch.zeros(len(self.samples), len(self.tests), VIEW_NUMBERS + BUDGET_NUMBERS, device=self.device)
        for row, rows in self.set_rows.items():
            self.geometry[row], self.surface[rows] = self._read(row)

        self._scale_numbers()
        self.scaling["surface"] = scaling(self.surface[self.rows["train"].flatten().to(self.device)].flatten(0, 1))
        self.surface = scale(self.surface, self.scaling["surface"])
        self.surface[..., VIEW_NUMBERS:].clamp_(-8, 8)
        self.decoded = scale(self.decoded, self.scaling["decoded"]).half()
        print(f"surfaces of {len(self.geometry)} view sets in {time.time() - start:.0f}s", flush=True)

    def _fit_decoder(self):
        """Color, edges and squared brightness from the DINOv2 features, on patches that the object fills."""
        images = sorted({i for row in self.rows["train"][:, 0].tolist() for i in self.images[row]})
        patches = torch.cat([torch.arange(self.starts[i], self.starts[i + 1]) for i in images]).to(self.device)
        looks = self.looks[patches]
        full = looks[:, 9] > 0.7
        patches, looks = patches[full], looks[full]
        brightness = (looks[:, :3].square() + looks[:, 4:7].square()).mean(dim=1, keepdim=True)
        some = torch.randperm(len(patches), generator=torch.Generator().manual_seed(0))[:DECODER_PATCHES].to(self.device)
        return fit_decoder(self.tokens[patches[some]].float(), torch.cat((looks[:, :4], brightness), dim=1)[some])

    @torch.no_grad()
    def _read(self, row):
        """Geometry of the tokens of a view set, and the surface numbers [candidate,14,...]."""
        geometry, surface, depth, sureness = self._read_tokens(row)
        context, (tokens, views) = self.src[row][self.valid[row]], self.lists[row]
        fused, cameras = surface.points, surface.cameras
        K, cells = len(context), self.cell[tokens]

        # The budget counts a closed shape: the fused surface, and the surface that no context view has seen
        far, away = unseen_surface(depth, self.masks[self.images[row]].to(self.device), context, self.focal, fused)
        every = torch.cat((fused, far))
        straight = Surface(every, torch.cat((surface.normals, away)), cameras, self.focal).straight[:, :len(every)]
        straight[:K, len(fused):] = 0  # Whatever a context view sees is in its depth map.
        looks = depth.new_zeros(K, self.side ** 2, LOOKS)
        there = torch.zeros(K, self.side ** 2, dtype=torch.bool, device=self.device)
        looks[views, cells], there[views, cells] = self.decoded[tokens], True
        costs = point_costs(every, straight[:K], looks, there, context, self.focal)
        return geometry, torch.cat((surface_numbers(surface, sureness.log(), K),
                                    budget_numbers(every, straight, costs, cameras, K, self.focal)), dim=-1)

    def scene(self):
        return super().scene() | {"decoder": self.decoder}

    def batch(self, rows):
        batch = super().batch(rows)
        batch["decoded"] = self.decoded[batch["token_rows"]].float()
        batch["surface"] = self.surface[rows.flatten().to(self.device)]
        return batch
