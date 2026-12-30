"""Pose jitter, the default training regularization of every model with camera inputs on this split.

In every training batch, each of the renderer's 100 lattice cameras is rotated about the object by a new random
angle, uniform in a spherical cap (src/data/fibonacci_jitter.py). The cap is DEFAULT lattice radii, where the
radius is half the angle to the nearest neighbouring camera, so a camera never leaves its own cell. A camera
gets the same rotation wherever it occurs in the batch, as context view or as candidate.

Only the pose inputs move. Images, backbone features and labels stay those of the original cameras, and
validation and test are never jittered. Pass --pose-jitter 0 to switch it off.
"""
import json
from pathlib import Path

import torch

from src.data.batches import collate_cameras
from src.data.fibonacci_jitter import FibonacciJitter
from src.utils.geometry import RELATIVE_POSE_DIM, apply_frame, context_frame, relative_camera_poses

DEFAULT = .5
CHUNK = 128


def pose9(poses):
    """[..., 4, 4] -> translation (3) and the first two rotation columns (6), as relative_camera_poses lays them out."""
    return torch.cat((poses[..., :3, 3], poses[..., :3, :2].transpose(-1, -2).flatten(-2)), -1)


def lattice_state(samples, sweep_by_object, hub):
    """Cameras and lattice indices of all actions, and the lattice directions (the same for every object)."""
    scene = samples[0].scene_id
    directions = FibonacciJitter._lattice_poses(Path(hub) / sweep_by_object[scene] / "current/views", scene)[:, :3, 2]
    cameras, lattice = collate_cameras(samples), FibonacciJitter(directions)
    return {"directions": directions, "mask": cameras["mask"],
            "context_poses": cameras["context_poses"].reshape(len(samples), -1, 4, 4),
            "candidate_pose": cameras["candidate_pose"].reshape(-1, 4, 4),
            "context_ids": lattice.lattice_ids(cameras["context_poses"], cameras["mask"]),
            "candidate_ids": lattice.lattice_ids(cameras["candidate_pose"])}


def sampler(state, radius):
    """Draws one rotation per lattice camera with .rotations(seed, step)[0]; None without jitter."""
    if not 0 <= radius <= 1:
        raise ValueError("The pose jitter must be between 0 and 1 lattice radii.")
    return FibonacciJitter(state["directions"].cpu(), 90., .5 * radius) if radius else None


def jittered_cameras(state, rows, rotation=None):
    context, candidate, mask = state["context_poses"][rows], state["candidate_pose"][rows], state["mask"][rows]
    if rotation is not None:
        turn = torch.eye(4, device=context.device).repeat(len(rotation), 1, 1)
        turn[:, :3, :3] = rotation.to(context.device)
        context = torch.where(mask[..., None, None], turn[state["context_ids"][rows]] @ context, context)
        candidate = turn[state["candidate_ids"][rows]] @ candidate
    return context, candidate, mask


def pose_inputs(state, rows, rotation=None):
    """Context views in the candidate frame [B, V, 9], the same views and the candidate in the context frame."""
    context, candidate, mask = jittered_cameras(state, rows, rotation)
    relative = relative_camera_poses(context, candidate, mask)[..., :RELATIVE_POSE_DIM]
    frame, scale = context_frame(context, mask)
    in_context = pose9(apply_frame(context, frame, scale)).masked_fill(~mask[..., None], 0)
    return relative, in_context, pose9(apply_frame(candidate[:, None], frame, scale)[:, 0])


def epoch_inputs(state, features, training, radius, seed):
    """The epoch_inputs hook of train.fit_classifier for features that end with the flat relative poses."""
    jitter = sampler(state, radius)
    if jitter is None:
        return None
    training = torch.as_tensor(training)
    width = state["mask"].shape[1] * (RELATIVE_POSE_DIM + 1)

    def draw(epoch):
        out = features[training].clone()
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(seed * 1000003 + epoch))
        for n, part in enumerate(order.split(CHUNK)):
            cameras = jittered_cameras(state, training[part], jitter.rotations(seed, epoch * 1000 + n)[0])
            out[part, -width:] = relative_camera_poses(*cameras).flatten(1)
        return out, {"cap_radii": radius}
    return draw


def add_option(parser):
    parser.add_argument("--pose-jitter", type=float, default=DEFAULT,
                        help="Cap of the training pose jitter in lattice radii, 0 to 1 (default %(default)s, 0 = off)")


def check_resume(output, radius):
    """Refuse to add fits to a run directory that was trained with another jitter."""
    path = Path(output) / "protocol.json"
    if path.is_file() and (saved := json.loads(path.read_text()).get("pose_jitter", 0.)) != radius:
        raise ValueError(f"{output} was trained with pose jitter {saved:g}, not {radius:g}. Choose another output "
                         f"directory or pass --pose-jitter {saved:g}.")
