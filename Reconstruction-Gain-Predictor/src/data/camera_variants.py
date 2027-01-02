"""Jittered copies of a context and its candidates, on which every pose-dependent feature is computed again.

Every training context has variant 0, the true cameras, and further variants in which each camera is rotated about the object
by a random angle, uniform in a spherical cap (fibonacci_jitter.py). Caps are in lattice radii; a radius is half the
angle to the nearest neighbouring camera, about 9.7 degrees. Candidates and context cameras have caps of their own:

  candidate  it has no image, so all features stay consistent with the moved camera; only the label belongs to the true one
  context    its image was taken by the true camera, so moving it is a calibration error that corrupts hull and depth

A redundant view repeats a context camera and moves with it, so that it stays redundant. Validation and test are never jittered.
"""
from dataclasses import replace

import torch

from src.data.fibonacci_jitter import FibonacciJitter
from src.data.records import digest
from src.utils.geometry import to_opencv

CANDIDATE_CAP, CONTEXT_CAP = .5, .5  # lattice radii, the project default; docs in experiments/gain_rules/README.md
VARIANTS = 4  # jittered copies next to the true cameras


def _turn(rotation, pose):
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[:3, :3] = rotation
    return tuple((matrix @ torch.tensor(pose, dtype=torch.float64).reshape(4, 4)).flatten().tolist())


class CameraVariants:
    def __init__(self, directions, candidate_cap=CANDIDATE_CAP, context_cap=CONTEXT_CAP):
        if not 0 <= context_cap <= 1 or not 0 <= candidate_cap <= 1:
            raise ValueError("Jitter caps must be between 0 and 1 lattice radii.")
        self.lattice = FibonacciJitter(directions)
        self.samplers = {name: FibonacciJitter(directions, 90., .5 * cap) if cap else None
                         for name, cap in (("context", context_cap), ("candidate", candidate_cap))}

    def ids(self, poses, convention):
        return self.lattice.lattice_ids(to_opencv(torch.tensor(poses, dtype=torch.float32).reshape(-1, 4, 4), convention).flatten(1)).tolist()

    def apply(self, context, samples, variant):
        """The samples of one context with the cameras of a variant. context: a string that identifies the context."""
        if not variant:
            return list(samples)
        seed = int(digest([context, variant])[:8], 16)
        rotations = {name: s.rotations(seed, 1)[0].double() if s else torch.eye(3, dtype=torch.float64).expand(len(self.lattice.directions), 3, 3)
                     for name, s in self.samplers.items()}
        first = samples[0]
        context_ids = self.ids(first.context_poses, first.camera_convention)
        poses = tuple(_turn(rotations["context"][i], p) for i, p in zip(context_ids, first.context_poses))
        out = []
        for s, i in zip(samples, self.ids([s.candidate_pose for s in samples], first.camera_convention)):
            if s.context_poses != first.context_poses:
                raise ValueError("The samples belong to different contexts.")
            redundant = i in context_ids
            out.append(replace(s, context_poses=poses,
                               candidate_pose=_turn(rotations["context" if redundant else "candidate"][i], s.candidate_pose)))
        return out
