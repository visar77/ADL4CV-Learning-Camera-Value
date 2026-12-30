"""Camera inputs of the context-first head."""
import torch

from src.data.batches import collate_cameras
from src.data.pose_jitter import pose9
from src.utils.geometry import RELATIVE_POSE_DIM, apply_frame, context_frame


def context_first_cameras(samples, relative_tokens, first_rows):
    """Candidate-relative view tokens [n, Vmax, 9] with masks, candidate in context frame [n, 9], view poses per context.

    relative_tokens are the flat relative poses of src.utils.scoring.classifier_inputs."""
    cameras = collate_cameras(samples)
    mask = cameras["mask"]
    poses = cameras["context_poses"].reshape(*mask.shape, 4, 4)
    frame, scale = context_frame(poses, mask)
    context_pose = pose9(apply_frame(poses, frame, scale)).masked_fill(~mask[..., None], 0)
    candidate = pose9(apply_frame(cameras["candidate_pose"].reshape(-1, 1, 4, 4), frame, scale)[:, 0])
    relative = relative_tokens.reshape(len(samples), -1, RELATIVE_POSE_DIM + 1)
    if not torch.equal(relative[..., -1].bool(), mask):
        raise ValueError("Relative pose tokens and context cameras disagree on the views.")
    return relative[..., :-1], mask, candidate, context_pose[first_rows]
