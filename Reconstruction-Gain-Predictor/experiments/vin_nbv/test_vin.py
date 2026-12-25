"""python experiments/vin_nbv/test_vin.py: geometry on an analytic sphere, labels, and a tiny resumed training run."""
import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import numpy as np
import torch

import depth
import model as vin
import train

FOCAL, DISTANCE = 1.0722534602547793, 2.72  # the renderer's 50 degree field of view and its framing of R = 1
BALL = .8


def look_at(direction):
    """OpenCV camera at DISTANCE that looks at the origin."""
    forward = -torch.nn.functional.normalize(torch.tensor(direction, dtype=torch.float32), dim=0)
    helper = torch.tensor([0., 0., 1.]) if abs(forward[2]) < .9 else torch.tensor([1., 0., 0.])
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, helper), dim=0)
    pose = torch.eye(4)
    pose[:3, :3] = torch.stack((right, torch.linalg.cross(forward, right), forward), 1)
    pose[:3, 3] = -DISTANCE * forward
    return pose


def sphere(pose, side):
    """Analytic depth and mask of a ball at the origin."""
    axis = ((torch.arange(side) + .5) / side - .5) / FOCAL
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    ray = torch.stack((x, y, torch.ones_like(x)), -1)
    a, b, c = ray.square().sum(-1), -2 * DISTANCE, DISTANCE ** 2 - BALL ** 2
    disc = b * b - 4 * a * c
    return torch.where(disc > 0, (-b - disc.clamp_min(0).sqrt()) / (2 * a), 0.), disc > 0


def ball_cloud(directions, side=252):
    poses = torch.stack([look_at(d) for d in directions])
    z, mask = (torch.stack(v).numpy() for v in zip(*(sphere(p, side) for p in poses)))
    out = dict(depth=z, confidence=np.ones_like(z), masks=mask, poses=poses.numpy())
    return depth.context_cloud(out, [(FOCAL, FOCAL, .5, .5)] * len(poses), "cpu")


K = torch.tensor([[FOCAL, FOCAL, .5, .5]])


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shard = ball_cloud([(1, 0, 0), (1, .5, 0)])
        cls.clouds = vin.Clouds([cls.shard], "cpu")

    def render(self, direction):
        pose = look_at(direction)[None].clone()
        pose[:, :3, 3] /= self.clouds.radius[0]
        return vin.rasterize(*self.clouds.gather(torch.tensor([0])), pose, K)

    def test_cloud_lies_on_the_sphere(self):
        points, normals, count, _ = self.clouds.gather(torch.tensor([0]))
        radius = points.norm(dim=1) * self.shard["radius"]
        self.assertLess((radius - BALL).abs().quantile(.99), .01)
        outward = torch.nn.functional.normalize(points, dim=1)
        self.assertGreater((outward * normals).sum(1).median(), .98)
        self.assertEqual(set(count.tolist()), {1., 2.})
        self.assertEqual(self.shard["dropped"], 0)

    def test_view_counts(self):
        points, _, count, _ = self.clouds.gather(torch.tensor([0]))
        middle = torch.nn.functional.normalize(torch.tensor([1., .25, 0]), dim=0)
        near = torch.nn.functional.normalize(points, dim=1) @ middle > .95
        self.assertGreater((count[near] == 2).float().mean(), .95)

    def test_same_view_reproduces_depth_and_normals(self):
        image, filled = self.render((1, 0, 0))
        truth, mask = sphere(look_at((1, 0, 0)), vin.RENDER)
        both = filled[0] & mask
        self.assertGreater(both.sum() / mask.sum(), .95)
        self.assertLess((image[0, 4][both] - truth[both] / DISTANCE).abs().median(), .01)
        centre = vin.RENDER // 2
        self.assertLess(image[0, 2, centre, centre], -.95)  # the surface faces the camera: -z in its frame
        self.assertTrue((image.permute(0, 2, 3, 1)[~filled] == 0).all())

    def test_frontmost_point_wins(self):
        points = torch.tensor([[0., 0, .5], [0., 0, -.5]])
        pose = look_at((0, 0, 1))[None]
        image, _ = vin.rasterize(points, points, torch.tensor([10., 20.]), torch.zeros(2, dtype=torch.long), pose, K)
        self.assertAlmostEqual(float(image[0, 3].max()), 1., places=5)
        self.assertAlmostEqual(float(image[0, 4].max()), (DISTANCE - .5) / DISTANCE, places=4)

    def test_batches_do_not_mix(self):
        clouds = vin.Clouds([self.shard, ball_cloud([(0, 1, 0), (0, 0, 1), (0, 1, 1)])], "cpu")
        poses, contexts = torch.stack([look_at((1, 0, 1)), look_at((0, 1, .2)), look_at((1, 1, 0))]), torch.tensor([1, 0, 1])
        grid, empty = vin.view_features(clouds, contexts, poses, K.repeat(3, 1))
        self.assertEqual(grid.shape, (3, 10, 256, 256))
        for i in range(3):
            one = vin.view_features(clouds, contexts[i:i + 1], poses[i:i + 1], K)
            torch.testing.assert_close(one[0][0], grid[i])
            torch.testing.assert_close(one[1][0], empty[i])

    def test_emptiness(self):
        filled = torch.zeros(1, 512, 512, dtype=torch.bool)
        filled[:, 128:384, 128:384] = True
        filled[:, 192:320, 192:320] = False
        hole, outside = vin.emptiness(filled)[0].tolist()
        self.assertAlmostEqual(hole, .0625, delta=.002)
        self.assertAlmostEqual(outside, .75, delta=.002)
        self.assertEqual(vin.emptiness(torch.zeros(1, 512, 512, dtype=torch.bool)).tolist(), [[0., 1.]])

    def test_variance(self):
        filled = torch.ones(1, 8, 8, dtype=torch.bool)
        image = torch.arange(8.).repeat(1, 5, 8, 1)
        self.assertAlmostEqual(float(vin.grid_features(image, filled)[0, 0, 1, 1]), 2 / 3, places=5)
        self.assertEqual(float(vin.grid_features(torch.ones(1, 5, 8, 8), filled)[0, :5, 1:3, 1:3].max()), 0)


class Labels(unittest.TestCase):
    def test_classes_are_balanced_per_stage(self):
        views = torch.arange(6000) % 2 * 10 + 2
        gains = torch.randn(6000) * torch.where(views == 2, 5., .1) + torch.where(views == 2, 3., .1)
        classes = vin.RankLabels(gains, views, torch.arange(6000)).classes
        self.assertEqual(torch.bincount(classes).tolist(), [400] * 15)
        for v in (2, 12):
            self.assertGreater(torch.bincount(classes[views == v], minlength=15).min(), 140)
        self.assertGreater(torch.corrcoef(torch.stack((classes[views == 12].float(), gains[views == 12])))[0, 1], .9)

    def test_coral(self):
        labels = torch.tensor([0, 7, 14])
        logits = torch.where(labels[:, None] > torch.arange(14), 20., -20.)
        self.assertLess(vin.coral_loss(logits, labels), 1e-6)
        torch.testing.assert_close(vin.expected_class(logits), labels.float())
        self.assertAlmostEqual(float(vin.coral_loss(torch.zeros(3, 14), labels)), 14 * math.log(2), places=4)


class Training(unittest.TestCase):
    def test_rri_target(self):
        chamfer = torch.tensor([[2., 1.], [1., 1.], [torch.nan, torch.nan], [4., 1.]] * 10, dtype=torch.float64)
        usable = torch.tensor([True, True, False, True] * 10)
        data = lambda rows: dict(identity="x", gains=torch.zeros(40), indices=dict(train=rows))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "labels.pt"
            torch.save(dict(identity="x", chamfer_sampled=chamfer, usable=usable), path)
            ready = data(usable.nonzero()[:, 0])
            train.use_rri(ready, path)
            self.assertEqual(ready["gains"][[0, 1, 3]].tolist(), [.5, 0., .75])
            with self.assertRaises(ValueError):
                train.use_rri(data(torch.arange(40)), path)

    def test_missing_cloud_is_empty(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "shards").mkdir()
            shard = ball_cloud([(1, 0, 0), (0, 1, 0)], 64)
            for i in range(30):
                torch.save(shard,
                           Path(folder) / "shards" / f"{i}.pt")
            clouds = train.load_clouds(Path(folder), [*map(str, range(30)), "none"], "cpu")
            grid, empty = vin.view_features(clouds, torch.tensor([30, 0]), look_at((1, 0, 0)).repeat(2, 1, 1), K.repeat(2, 1))
            self.assertEqual(float(grid[0].abs().max()), 0)
            self.assertEqual(empty[0].tolist(), [0., 1.])
            self.assertGreater(float(grid[1].abs().max()), 0)
            with self.assertRaises(ValueError):
                train.load_clouds(Path(folder), ["none", "0"], "cpu")

    def test_fit_scores_and_resume(self):
        shards = [ball_cloud([(1, 0, 0), (.9, .4, 0)], 64) for _ in range(6)]
        directions = torch.nn.functional.normalize(torch.randn(20, 3, generator=torch.Generator().manual_seed(1)), dim=1)
        rows, lattice = 24, torch.arange(24) % 20
        data = dict(identity="x", context_of=torch.arange(rows) // 4, object_of=torch.arange(rows) // 4,
                    views=torch.full((rows,), 2), gains=1.1 - directions[lattice, 0],
                    poses=torch.stack([look_at(directions[i].tolist()) for i in lattice]), camera_ids=lattice,
                    directions=directions, intrinsics=K.repeat(rows, 1),
                    indices=dict(train=torch.arange(16), validation=torch.arange(16, 20), test=torch.arange(20, 24)))
        data["trainable"] = data["gains"] > 0
        labels, clouds = torch.arange(rows) % 15, vin.Clouds(shards, "cpu")
        real, small = train.atomic_save, lambda: vin.VIN(hidden=32)

        def run(folder, stop=None):
            args = argparse.Namespace(output=Path(folder), epochs=2, objects=2, pose_jitter=.5, device="cpu")

            def save(value, path):
                real(value, path)
                if stop and value.get("epoch") == stop and "optimizer" in value:
                    raise KeyboardInterrupt
            with mock.patch.object(train, "VIN", small), mock.patch.object(train, "atomic_save", save):
                return train.fit(data, clouds, labels, 77, args, {"a": 1})
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            whole = run(a)
            with self.assertRaises(KeyboardInterrupt):
                run(b, stop=1)
            resumed = run(b)
            self.assertEqual([p.name for p in Path(b).iterdir()], ["seed77.pt"])
        self.assertEqual(len(whole["log"]), 2)
        self.assertEqual({k: len(v) for k, v in whole["scores"].items()}, dict(validation=4, test=4))
        for split in ("validation", "test"):
            torch.testing.assert_close(whole["scores"][split], resumed["scores"][split])
        self.assertGreater(whole["scores"]["test"].std(), 0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
