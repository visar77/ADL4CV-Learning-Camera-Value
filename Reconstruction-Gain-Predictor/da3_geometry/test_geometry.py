import unittest

import numpy as np
import torch

from .backbone import depth_scale
from .geometry import cameras, descriptor, surface_clouds


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.eye(4, dtype=np.float32)
        self.k = (1., 1., .5, .5)

    def test_depth_scale_uses_only_camera_baselines(self):
        known = np.tile(self.pose, (2, 1, 1))
        known[1, 1, 3] = 4.
        estimated = known.copy()
        estimated[:, :3, 3] = estimated[:, :3, 3] / 2 + 5
        self.assertAlmostEqual(depth_scale(np.linalg.inv(estimated), known), 2.)
        with self.assertRaises(ValueError):
            depth_scale(np.stack([self.pose, self.pose]), known)

    def test_visible_surface_counts_distinct_views_and_z_buffers(self):
        # Front upper-left cell. Repeated samples in one source count once.
        def cloud(z):
            return (np.array([[-.25*z, -.25*z, z]] * 2), np.array([[0, 0, -1]] * 2), np.array([3., 3.]))
        out = descriptor([cloud(1), cloud(1.01), cloud(2)], self.pose, self.k, grid=2).reshape(4, 5)
        torch.testing.assert_close(out[0], torch.tensor([0., 0., 1., np.log(4), .01], dtype=torch.float32))
        self.assertTrue(torch.equal(out[1:, 0], torch.ones(3)))
        out = descriptor([cloud(1), cloud(2)], self.pose, self.k, grid=2).reshape(4, 5)
        self.assertEqual(out[0, 1], 1)
        self.assertEqual(out[0, 4], 0)

    def test_alpha_and_backface_do_not_mark_unknown_as_observed(self):
        z = np.ones((1, 8, 8), np.float32)
        mask = np.zeros_like(z, dtype=bool)
        mask[:, :4, :4] = True
        clouds = surface_clouds(z, z, mask, [self.pose], [self.k], stride=1)
        q = descriptor(clouds, self.pose, self.k, grid=2).reshape(4, 5)
        torch.testing.assert_close(q[:, 1], torch.tensor([1., 0., 0., 0.]))
        reverse = self.pose.copy()
        reverse[:3, 3] = [0, 0, 2]
        reverse[:3, :3] = np.diag([-1, 1, -1])
        q = descriptor(clouds, reverse, self.k, grid=2).reshape(4, 5)
        torch.testing.assert_close(q[:, 0], torch.ones(4))

    def test_blender_axes(self):
        opencv = cameras(self.pose.flatten(), "blender")[0]
        np.testing.assert_array_equal(opencv, np.diag([1, -1, -1, 1]))
