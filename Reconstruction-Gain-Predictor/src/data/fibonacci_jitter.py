"""Small camera rotations that stay inside the original Fibonacci cell."""
import json
import math
from pathlib import Path

import torch


class FibonacciJitter:
    def __init__(self, directions, maximum_degrees=1.5, neighbor_fraction=.30):
        if not math.isfinite(maximum_degrees) or maximum_degrees <= 0:
            raise ValueError("A positive finite angular cap is required.")
        if not 0 < neighbor_fraction <= .5:
            raise ValueError("The neighbor fraction must be in (0, .5] to stay inside the lattice cell.")
        directions = torch.as_tensor(directions, dtype=torch.float64)
        if directions.ndim != 2 or directions.shape[1] != 3 or len(directions) < 2:
            raise ValueError("Expected at least two lattice directions shaped [N,3].")
        if not torch.isfinite(directions).all() or not (directions.norm(dim=1) > 0).all():
            raise ValueError("Lattice directions must be finite and nonzero.")
        self.directions = torch.nn.functional.normalize(directions, dim=1)
        pairwise = (self.directions @ self.directions.T).clamp(-1, 1).acos()
        pairwise.fill_diagonal_(torch.inf)
        self.neighbor_angles = pairwise.amin(1)
        if not (self.neighbor_angles > 1e-5).all():
            raise ValueError("Lattice directions must be distinct.")
        self.limits = self.neighbor_angles.mul(neighbor_fraction).clamp_max(math.radians(maximum_degrees))
        z_axis = self.directions.new_tensor([0., 0., 1.])
        x_axis = self.directions.new_tensor([1., 0., 0.])
        reference = torch.where(self.directions[:, 2:].abs() > .999, x_axis, z_axis)
        self.tangent = torch.nn.functional.normalize(torch.linalg.cross(reference, self.directions))
        self.bitangent = torch.linalg.cross(self.directions, self.tangent)

    @staticmethod
    def _lattice_poses(views_root, scene):
        path = Path(views_root) / scene / "global_transforms" / "transforms_train.json"
        frames = json.loads(path.read_text())["frames"]
        by_index = {int(Path(frame["file_path"]).stem): frame["transform_matrix"] for frame in frames}
        if len(by_index) != len(frames) or set(by_index) != set(range(len(frames))):
            raise ValueError(f"{scene!r} does not have a contiguous training-camera inventory.")
        return torch.tensor([by_index[i] for i in range(len(by_index))], dtype=torch.float64)

    @classmethod
    def from_views(cls, views_root, scene_ids, maximum_degrees):
        """Use the stored angular lattice and verify every orbit agrees with it."""
        scenes = sorted(set(scene_ids))
        if not scenes:
            raise ValueError("Pose jitter requires at least one training object.")
        reference = cls._lattice_poses(views_root, scenes[0])
        jitter = cls(reference[:, :3, 2], maximum_degrees)
        return jitter, jitter.centers(views_root, scenes)

    def lattice_ids(self, poses, mask=None):
        """Identify camera centers from the backward OpenCV optical axes."""
        backward = -poses.reshape(*poses.shape[:-1], 4, 4)[..., :3, 2].double()
        backward = torch.nn.functional.normalize(backward, dim=-1)
        scores, indices = (backward @ self.directions.T).max(dim=-1)
        valid = torch.ones_like(scores, dtype=torch.bool) if mask is None else mask
        if not torch.all(scores[valid] > 1 - 1e-7):
            raise ValueError("A used training pose does not match the renderer's Fibonacci lattice.")
        return indices

    def rotations(self, seed, epoch):
        """A uniform spherical-cap draw per index, held fixed throughout an epoch."""
        if epoch < 1:
            raise ValueError("Augmented epochs are numbered from one.")
        generator = torch.Generator().manual_seed(seed * 1000003 + epoch)
        values = torch.rand((2, len(self.directions)), generator=generator, dtype=self.directions.dtype)
        angle = (1 - (1 - self.limits.cos()) * values[0]).acos()
        azimuth = 2 * math.pi * values[1]
        tangent = self.tangent * azimuth.cos()[:, None] + self.bitangent * azimuth.sin()[:, None]
        axis = torch.linalg.cross(self.directions, tangent)
        x, y, z = axis.unbind(1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=1).reshape(-1, 3, 3)
        cosine, sine = angle.cos()[:, None, None], angle.sin()[:, None, None]
        rotation = cosine * torch.eye(3, dtype=axis.dtype)
        rotation = rotation + (1 - cosine) * axis[:, :, None] * axis[:, None, :] + sine * skew

        new_directions = (rotation @ self.directions[..., None]).squeeze(-1)
        distances = (new_directions @ self.directions.T).clamp(-1, 1).acos()
        own_distance, nearest = distances.min(dim=1)
        if not torch.equal(nearest, torch.arange(len(self.directions))):
            raise ValueError("A sampled pose left its source lattice cell.")
        gap = distances.topk(2, largest=False).values[:, 1] - own_distance
        if not (gap >= self.neighbor_angles - 2 * self.limits - 1e-9).all():
            raise ValueError("A sampled pose lost the promised angular margin.")
        return rotation.float(), {"rms_offset_deg": float(angle.square().mean().sqrt().rad2deg()),
                                  "max_offset_deg": float(angle.max().rad2deg()),
                                  "minimum_resolver_gap_deg": float(gap.min().rad2deg())}

    def centers(self, views_root, scene_ids):
        """Fit each orbit center from its immutable canonical training-camera manifest."""
        centers = {}
        for scene in sorted(set(scene_ids)):
            poses = self._lattice_poses(views_root, scene)
            if poses.shape != (len(self.directions), 4, 4):
                raise ValueError(f"{scene!r} does not have a matching Fibonacci camera inventory.")
            positions = poses[:, :3, 3]
            direction_mean = self.directions.mean(0)
            offsets = self.directions - direction_mean
            position_mean = positions.mean(0)
            radius = ((positions - position_mean) * offsets).sum() / offsets.square().sum()
            center = position_mean - radius * direction_mean
            residual = (positions - center - radius * self.directions).norm(dim=1).amax()
            alignment = torch.nn.functional.normalize(poses[:, :3, 2], dim=1)
            if (radius <= 0 or residual > radius * 2e-5
                    or not torch.allclose(alignment, self.directions, atol=2e-5, rtol=0)):
                raise ValueError(f"{scene!r} camera transforms disagree with the centered Fibonacci orbit.")
            centers[scene] = center.float()
        return centers

    @staticmethod
    def apply(poses, ids, centers, rotations, mask=None):
        """Orbit a camera position and rotate its basis by the same rotation."""
        original = poses.reshape(*ids.shape, 4, 4)
        matrix = rotations[ids]
        centers = centers.reshape(len(centers), *([1] * (ids.ndim - 1)), 3)
        moved = original.clone()
        moved[..., :3, :3] = matrix @ original[..., :3, :3]
        displacement = original[..., :3, 3] - centers
        moved[..., :3, 3] = centers + (matrix @ displacement.unsqueeze(-1)).squeeze(-1)
        if mask is not None:
            moved = torch.where(mask[..., None, None], moved, original)
        return moved.reshape_as(poses)
