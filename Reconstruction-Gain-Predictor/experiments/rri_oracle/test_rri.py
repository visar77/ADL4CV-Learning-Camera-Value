"""python experiments/rri_oracle/test_rri.py: the rasterizer against analytic depth, and the Chamfer bookkeeping."""
from pathlib import Path
import sys
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import torch

import geometry

FOCAL, DISTANCE, SIDE = 1.0722534602547793, 2.72, 128


def camera(direction):
    forward = -torch.nn.functional.normalize(torch.tensor(direction, dtype=torch.float32), dim=0)
    helper = torch.tensor([0., 0., 1.]) if abs(forward[2]) < .9 else torch.tensor([1., 0., 0.])
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, helper), dim=0)
    pose = torch.eye(4)
    pose[:3, :3] = torch.stack((right, torch.linalg.cross(forward, right), forward), 1)
    pose[:3, 3] = -DISTANCE * forward
    return pose


def box(half):
    """The twelve triangles of an axis-aligned cube."""
    out = []
    for axis in range(3):
        for sign in (-1., 1.):
            corner = torch.zeros(4, 3)
            corner[:, axis] = sign * half
            corner[:, (axis + 1) % 3] = torch.tensor([-1., 1, 1, -1]) * half
            corner[:, (axis + 2) % 3] = torch.tensor([-1., -1, 1, 1]) * half
            out += [corner[[0, 1, 2]], corner[[0, 2, 3]]]
    return torch.stack(out)


def ray_box(pose, half, side):
    """Slab-method depth of the same cube."""
    axis = ((torch.arange(side) + .5) / side - .5) / FOCAL
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    ray = torch.stack((x, y, torch.ones_like(x)), -1) @ pose[:3, :3].T
    one, two = (-half - pose[:3, 3]) / ray, (half - pose[:3, 3]) / ray
    enter, leave = torch.minimum(one, two).amax(-1), torch.maximum(one, two).amin(-1)
    return torch.where(enter < leave, enter, torch.inf)


class Depth(unittest.TestCase):
    def test_matches_ray_casting(self):
        for direction in ((1, .4, .3), (0, 0, 1), (-.2, -1, .7)):
            pose = camera(direction)
            depth, truth = geometry.depth_map(box(.5), pose, FOCAL, SIDE), ray_box(pose, .5, SIDE)
            both = torch.isfinite(depth) & torch.isfinite(truth)
            self.assertLessEqual((torch.isfinite(depth) != torch.isfinite(truth)).sum(), 8)
            self.assertLess((depth - truth)[both].abs().max(), 1e-4)

    def test_chunks_and_occlusion(self):
        pose, both = camera((1, .4, .3)), torch.cat((box(.2), box(.5), box(.1)))
        whole = geometry.depth_map(both, pose, FOCAL, SIDE)
        torch.testing.assert_close(whole, geometry.depth_map(box(.5), pose, FOCAL, SIDE))
        with mock.patch.object(geometry, "PAIRS", 100):
            torch.testing.assert_close(whole, geometry.depth_map(both, pose, FOCAL, SIDE))

    def test_out_of_frame_and_behind(self):
        far = geometry.depth_map(box(.1) + torch.tensor([0., 5, 0]), camera((1, 0, 0)), FOCAL, SIDE)
        self.assertTrue(torch.isinf(far).all())
        with self.assertRaises(ValueError):
            geometry.depth_map(box(3.), camera((1, 0, 0)), FOCAL, SIDE)

    def test_back_projection_is_on_the_surface(self):
        pose = camera((1, .4, .3))
        points = geometry.back_project(geometry.depth_map(box(.5), pose, FOCAL, SIDE), pose, FOCAL)
        self.assertLess((points.abs().amax(1) - .5).abs().max(), 1e-4)


class Chamfer(unittest.TestCase):
    def setUp(self):
        poses = [camera(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
        self.points = [geometry.back_project(geometry.depth_map(box(.5), p, FOCAL, SIDE), p, FOCAL) for p in poses]
        self.reference = geometry.reference_surface(self.points)

    def test_reference(self):
        self.assertLess((self.reference.abs().amax(1) - .5).abs().max(), 1e-4)
        self.assertLessEqual(len(self.reference), geometry.REFERENCE)
        faces = torch.stack([(self.reference[:, a] * s > .499).float().mean() for a in range(3) for s in (-1, 1)])
        self.assertLess(faces.max() / faces.min(), 1.1)

    def test_nearest(self):
        some = self.reference[::7]
        torch.testing.assert_close(geometry.nearest(some, self.points[0]), geometry.nearest_all_pairs(some, self.points[0]))
        self.assertTrue(torch.isinf(geometry.nearest(some, some[:0])).all())

    def test_observed(self):
        for direction, visible in (((1, 0, 0), 1), ((1, .6, .5), 3)):
            pose = camera(direction)
            # The corpus resolution: the slope allowance is meant for its pixel size.
            seen = geometry.observed(self.reference, geometry.depth_map(box(.5), pose, FOCAL, 512), pose, FOCAL)
            truth = torch.zeros(len(self.reference), dtype=torch.bool)
            for axis in range(visible):
                truth |= self.reference[:, axis] > .499
            self.assertGreater((seen == truth).float().mean(), .99)

    def test_improvements(self):
        distance = {i: geometry.nearest(self.reference, p) for i, p in enumerate(self.points)}
        seen_again, opposite, side = geometry.improvements(distance, [([0, 2], 0), ([0, 2], 1), ([0], 2)])
        self.assertEqual(seen_again[0], seen_again[1])
        self.assertLess(opposite[1], opposite[0])
        union = geometry.nearest(self.reference, torch.cat((self.points[0], self.points[2]))).mean()
        self.assertAlmostEqual(float(side[1]), float(union), places=6)
        everything = torch.stack(list(distance.values())).amin(0).mean()
        self.assertLess(everything, .01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
