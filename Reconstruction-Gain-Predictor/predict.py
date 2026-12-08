"""Rank additional cameras using a trained gain classifier."""
import argparse
import json
from pathlib import Path

import torch

from src.data.batches import _context_images, _intrinsics, _poses
from src.models.classifier import Prediction
from src.utils.file_io import resolve_reference
from src.utils.checkpoints import load_frozen_backbone, load_run
from src.utils.devices import autocast_for, resolve_device
from src.utils.geometry import relative_camera_poses, to_opencv
from src.utils.scoring import classify


class GainEstimator:
    """Predict calibrated gain distributions using context images and cameras."""

    def __init__(self, checkpoint, *, backbone_checkpoint=None, device="auto", candidate_batch_size=1):
        if candidate_batch_size < 1:
            raise ValueError("candidate_batch_size must be positive.")
        self.device = resolve_device(device)
        self.config, self.head = load_run(checkpoint, self.device)
        self.backbone_checkpoint = backbone_checkpoint
        self.candidate_batch_size = candidate_batch_size
        self.backbone = None

    def predict(self, context_images, context_poses, candidate_poses, **camera_options):
        """Return signed posterior expected gain in dB, in candidate order."""
        return self.predict_distribution(context_images, context_poses, candidate_poses,
                                         **camera_options).expected_gain_db

    @torch.inference_mode()
    def predict_distribution(self, context_images, context_poses, candidate_poses, *,
                             context_intrinsics=None, candidate_intrinsics=None,
                             camera_angle_x=None, candidate_image_size=None, camera_convention="blender"):
        context = to_opencv(_poses(context_poses), camera_convention).flatten(1)[None].to(self.device)
        candidates = to_opencv(_poses(candidate_poses), camera_convention).flatten(1).to(self.device)
        mask = torch.ones(context.shape[:2], dtype=torch.bool, device=self.device)
        if self.config["model_kind"] == "pose-only":
            inputs = relative_camera_poses(context.expand(len(candidates), -1, -1), candidates,
                                           mask.expand(len(candidates), -1)).flatten(1)
            return classify(self.head, inputs, self.config)

        images, sizes = _context_images(context_images, self.config["backbone_spec"]["image_size"])
        if len(sizes) != context.shape[1]:
            raise ValueError("Context images and camera poses must have the same count.")
        prope = (self.config["model_kind"] == "dinov2"
                 and self.config.get("pose_encoding") in {"prope", "prope-patches"})
        ck = qk = None
        if self.config["model_kind"] == "lvsm" or prope:
            size = sizes[0] if candidate_image_size is None else candidate_image_size
            if len(size) != 2 or min(size) <= 0:
                raise ValueError("candidate_image_size must be a positive (width, height) pair.")
            ck = _intrinsics(context_intrinsics, sizes, camera_angle_x).to(self.device)
            if candidate_intrinsics is None and camera_angle_x is None:
                if not torch.allclose(ck, ck[:1].expand_as(ck)):
                    raise ValueError("Provide candidate_intrinsics when context camera intrinsics differ.")
                candidate_intrinsics = ck[0].cpu()
            qk = _intrinsics(candidate_intrinsics, [size] * len(candidates), camera_angle_x).to(self.device)
        if self.config["model_kind"] == "dinov2":
            if self.backbone is None:
                self.backbone = load_frozen_backbone(self.config, self.backbone_checkpoint, self.device)
            if self.backbone.feature_dim != self.config["embedding_dim"]:
                raise ValueError("Backbone feature width does not match the classifier checkpoint.")
            if self.config.get("pose_encoding") == "prope-patches":
                embeddings = self.backbone.encode_patches(images[0].to(self.device)).to(torch.float16)
            else:
                embeddings = self.backbone.encode_images(images[0].to(self.device)).float()
            image_indices = torch.arange(context.shape[1], device=self.device)
            predictions = []
            for offset in range(0, len(candidates), self.candidate_batch_size):
                poses = candidates[offset:offset + self.candidate_batch_size]
                count = len(poses)
                inputs = {"embeddings": embeddings, "image_indices": image_indices.expand(count, -1),
                          "context_poses": context.expand(count, -1, -1), "candidate_pose": poses,
                          "mask": mask.expand(count, -1)}
                if prope:
                    inputs.update(context_intrinsics=ck[None].expand(count, -1, -1),
                                  candidate_intrinsics=qk[offset:offset + count])
                predictions.append(classify(self.head, inputs, self.config))
            return Prediction(*(torch.cat(values) for values in zip(*predictions, strict=True)))

        if self.backbone is None:
            self.backbone = load_frozen_backbone(self.config, self.backbone_checkpoint, self.device)
        if self.backbone.feature_dim != self.config["embedding_dim"]:
            raise ValueError("Backbone feature width does not match the classifier checkpoint.")
        predictions = []
        with autocast_for(self.backbone.compute_precision, self.device):
            context_state = self.backbone.encode_context(images.to(self.device), context, mask, ck[None].to(self.device))
            for poses, intrinsics in zip(candidates.split(self.candidate_batch_size),
                                         qk.split(self.candidate_batch_size), strict=True):
                embeddings = self.backbone.decode_candidates(context_state, poses[None],
                                                             intrinsics[None].to(self.device))[0].float()
                with torch.autocast(torch.device(self.device).type, enabled=False):
                    predictions.append(classify(self.head, embeddings, self.config))
        return Prediction(*(torch.cat(values) for values in zip(*predictions, strict=True)))


def predict_request(estimator, path):
    request = json.loads(path.read_text())
    context, candidates = request.get("context", []), request.get("candidates", [])
    if not context or not candidates:
        raise ValueError("Provide nonempty context and candidates lists.")
    ids = [str(camera.get("id", i)) for i, camera in enumerate(candidates)]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique.")

    def pose(camera):
        value = camera.get("pose", camera.get("transform_matrix"))
        if value is None:
            raise ValueError("Each camera needs a camera-to-world pose.")
        return value

    def intrinsics(cameras):
        values = [camera.get("intrinsics", request.get("intrinsics")) for camera in cameras]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError("Supply intrinsics for all cameras in the group or a common camera_angle_x.")
        return values

    images, calibration = None, {}
    if estimator.config["model_kind"] in {"lvsm", "dinov2"}:
        images = [resolve_reference(camera["image"], path.resolve().parent) for camera in context]
    if (estimator.config["model_kind"] == "lvsm"
            or estimator.config.get("pose_encoding") in {"prope", "prope-patches"}):
        calibration = {"context_intrinsics": intrinsics(context), "candidate_intrinsics": intrinsics(candidates),
                       "camera_angle_x": request.get("camera_angle_x"),
                       "candidate_image_size": request.get("candidate_image_size")}
    result = estimator.predict_distribution(
        images, [pose(camera) for camera in context], [pose(camera) for camera in candidates],
        camera_convention=request.get("camera_convention", "blender"), **calibration,
    )
    rows = [
        {"candidate": identifier, "probabilities": probabilities, "tier": tier,
         "expected_tier": expected, "expected_gain_db": gain}
        for identifier, probabilities, tier, expected, gain in zip(
            ids, *(values.tolist() for values in result), strict=True)
    ]
    return sorted(rows, key=lambda row: row["expected_tier"], reverse=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--lvsm-checkpoint", type=Path)
    parser.add_argument("--dinov2-checkpoint", type=Path, help="Local pinned DINOv2 snapshot directory.")
    parser.add_argument("--candidate-batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.lvsm_checkpoint is not None and args.dinov2_checkpoint is not None:
        parser.error("Provide only one backbone checkpoint.")
    estimator = GainEstimator(args.checkpoint, backbone_checkpoint=args.dinov2_checkpoint or args.lvsm_checkpoint,
                              device=args.device,
                              candidate_batch_size=args.candidate_batch_size)
    if args.dinov2_checkpoint is not None and estimator.config["model_kind"] != "dinov2":
        parser.error("--dinov2-checkpoint is only used by DINOv2 classifiers.")
    rows = predict_request(estimator, args.input)
    print(json.dumps(rows, indent=2, allow_nan=False))
    return rows


if __name__ == "__main__":
    main()
