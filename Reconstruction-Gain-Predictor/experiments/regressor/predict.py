"""Predict candidate gains from new inputs or rank records using a trained model."""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import torch

from src.data.batches import _context_images, _intrinsics, _poses
from src.utils.file_io import resolve_reference
from experiments.regressor.checkpoints import load_frozen_backbone, load_run
from src.utils.manifest import load_manifest
from src.data.records import sample_key
from experiments.regressor.splits import select_samples
from src.utils.devices import autocast_for, compute_precision, resolve_device
from src.utils.geometry import geometry_features, to_opencv
from experiments.regressor.models import feature_head_inputs
from experiments.regressor.scoring import normalize_matrix, score_samples


def candidate_utility(predicted_gain: torch.Tensor) -> torch.Tensor:
    """Predicted value when keeping the base is available at zero gain."""
    return predicted_gain.clamp_min(0)


class GainEstimator:
    """Load a trained predictor once and score new candidate cameras.

    RGB loading/resizing, calibration conversion, ray generation and scene
    normalization happen inside predict(). No labels, PSNR, manifest or feature
    extraction command is required. Backbones are loaded lazily and reused.
    """
    def __init__(self, checkpoint, *, backbone_checkpoint=None, device="auto",
                 candidate_batch_size=1, backbone=None):
        if candidate_batch_size < 1:
            raise ValueError("candidate_batch_size must be positive.")
        device = resolve_device(device)
        self.config, self.head = load_run(checkpoint, device)
        self.device = device
        self.backbone_checkpoint = backbone_checkpoint
        self.candidate_batch_size = candidate_batch_size
        self.backbone = backbone.to(device).eval().requires_grad_(False) if backbone is not None else None

    def predict(self, context_images, context_poses, candidate_poses, *, context_intrinsics=None,
                candidate_intrinsics=None, camera_angle_x=None, candidate_image_size=None,
                camera_convention="blender"):
        """Return one gain per candidate, in input order, as a CPU tensor.

        Poses: [N,4,4] and [Q,4,4] camera-to-world matrices (or flattened).
        Intrinsics: normalized fx/W,fy/H,cx/W,cy/H or pixel K matrices. Pixel K
        uses original image sizes; candidate_image_size=(width,height) defaults
        to the first context image's size. A common horizontal FOV in radians is
        convenient when all images use the same camera. No candidate RGB is used.
        """
        images, sizes = _context_images(context_images, self.config["image_size"])
        context = to_opencv(_poses(context_poses, len(sizes)), camera_convention)
        candidates = to_opencv(_poses(candidate_poses), camera_convention)
        count = len(candidates)
        if candidate_image_size is None:
            candidate_image_size = sizes[0]
        if len(candidate_image_size) != 2 or min(candidate_image_size) <= 0:
            raise ValueError("candidate_image_size must be a positive (width,height) pair.")
        kind = self.config["model_type"]
        mask = torch.ones(1, len(sizes), dtype=torch.bool, device=self.device)
        poses = context.flatten(1)[None].to(self.device)
        queries = candidates.flatten(1)[None].to(self.device)
        values = []
        with torch.no_grad():
            if kind in {"cached", "lvsm"}:
                ck = _intrinsics(context_intrinsics, sizes, camera_angle_x)
                if candidate_intrinsics is None and camera_angle_x is None:
                    if not torch.allclose(ck, ck[:1].expand_as(ck)):
                        raise ValueError("Provide candidate_intrinsics when context camera intrinsics differ.")
                    candidate_intrinsics = ck[0]
                qk = _intrinsics(candidate_intrinsics, [candidate_image_size] * count, camera_angle_x)
                if self.backbone is None:
                    self.backbone = load_frozen_backbone(self.config, self.backbone_checkpoint, self.device)
                if self.backbone.feature_dim != self.config.get("embedding_dim", self.config["input_dim"]):
                    raise ValueError("Backbone feature width does not match the trained head.")
                precision = self.config["backbone_spec"].get("precision", "fp32")
                precision = getattr(self.backbone, "compute_precision", None) or compute_precision(precision, self.device)
                with autocast_for(precision, self.device):
                    state = self.backbone.encode_context(images.to(self.device), poses, mask, ck[None].to(self.device))
                    for start in range(0, count, self.candidate_batch_size):
                        q = queries[:, start:start+self.candidate_batch_size]
                        features = self.backbone.decode_candidates(
                            state, q,
                            qk[None, start:start+self.candidate_batch_size].to(self.device))[0].float()
                        # Head weights and cached feature normalization are FP32.
                        with torch.autocast(torch.device(self.device).type, enabled=False):
                            features = feature_head_inputs(self.config.get("head_type", "mlp"), features,
                                                           poses.expand(q.size(1), -1, -1), q[0],
                                                           mask.expand(q.size(1), -1))
                            normalized = normalize_matrix(features.cpu(), self.config).to(self.device)
                            values.append(self.head(normalized).cpu())
            elif kind == "toy":
                for start in range(0, count, self.candidate_batch_size):
                    q = queries[0, start:start+self.candidate_batch_size]
                    values.append(self.head(images.to(self.device).expand(len(q), -1, -1, -1, -1),
                                            poses.expand(len(q), -1, -1), q,
                                            mask.expand(len(q), -1)).cpu())
            else:
                features = geometry_features(poses.expand(count, -1, -1), queries[0], mask.expand(count, -1))
                if kind == "mean":
                    features = torch.zeros(count, 1)
                elif kind == "view-count":
                    features = features[:, :1]
                normalized = normalize_matrix(features.cpu(), self.config).to(self.device)
                values.append(self.head(normalized).cpu())
        normalized = torch.cat(values).flatten()
        result = normalized * self.config["target_std"] + self.config["target_mean"]
        if not torch.isfinite(result).all():
            raise ValueError("Predictor returned a non-finite gain.")
        return result

    def predict_utility(self, context_images, context_poses, candidate_poses, **camera_options):
        """Report nonnegative candidate utilities in the checkpoint's gain units."""
        gains = self.predict(context_images, context_poses, candidate_poses, **camera_options)
        return candidate_utility(gains)


def report_predictions(rows, gains, rank):
    utilities = candidate_utility(gains)
    for row, gain, utility in zip(rows, gains.tolist(), utilities.tolist(), strict=True):
        row.update(predicted_gain=gain, predicted_utility=utility)
        if row.get("target") == "delta-db":
            row["predicted_delta_db"] = gain
    if rank:
        rows.sort(key=lambda row: row["predicted_utility"], reverse=True)
    print(json.dumps(rows, indent=2, allow_nan=False))
    return rows


def predict_request(args):
    request = json.loads(args.input.read_text())
    context = request.get("context", [])
    candidates = request.get("candidates", [])
    if args.candidate_id:
        candidates = [c for c in candidates if str(c.get("id")) == args.candidate_id]
    if args.num_samples is not None:
        if not 1 <= args.num_samples <= len(candidates):
            raise ValueError("--num-samples must be between one and the number of candidates.")
        candidates = candidates[:args.num_samples]
    if not context or not candidates:
        raise ValueError("Direct input needs nonempty context and candidates lists.")
    ids = [str(c.get("id", i)) for i, c in enumerate(candidates)]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique.")
    def pose(camera):
        value = camera.get("pose", camera.get("transform_matrix"))
        if value is None:
            raise ValueError("Each camera needs a pose (4x4 camera-to-world matrix).")
        return value
    def intrinsics(cameras):
        values = [c.get("intrinsics", request.get("intrinsics")) for c in cameras]
        if all(v is None for v in values):
            return None
        if any(v is None for v in values):
            raise ValueError("Supply intrinsics for every camera or a common camera_angle_x.")
        return values
    images = [resolve_reference(c["image"], args.input.resolve().parent) for c in context]
    predictor = GainEstimator(args.checkpoint, backbone_checkpoint=args.lvsm_checkpoint,
                              device=args.device, candidate_batch_size=args.candidate_batch_size)
    values = predictor.predict(images, [pose(c) for c in context], [pose(c) for c in candidates],
                               context_intrinsics=intrinsics(context), candidate_intrinsics=intrinsics(candidates),
                               camera_angle_x=request.get("camera_angle_x"),
                               candidate_image_size=request.get("candidate_image_size"),
                               camera_convention=request.get("camera_convention", "blender"))
    rows = [{"candidate": identifier, "target": predictor.config["target"]} for identifier in ids]
    return report_predictions(rows, values, args.rank)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--dataset", type=Path, help="Offline labelled manifest")
    inputs.add_argument("--input", type=Path, help="Direct JSON request with context images/cameras and candidates")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--lvsm-checkpoint", type=Path)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--scene-id")
    parser.add_argument("--experiment-id")
    parser.add_argument("--candidate-id")
    parser.add_argument("--rank", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--candidate-batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    args.device = resolve_device(args.device)
    if args.input:
        if args.features:
            parser.error("--features is for offline manifests; direct inference prepares features automatically")
        return predict_request(args)
    checkpoint, model = load_run(args.checkpoint, args.device)
    samples = select_samples(load_manifest(args.dataset or Path(checkpoint["dataset_path"])),
                             count=args.num_samples, scene_id=args.scene_id, experiment_id=args.experiment_id,
                             duplicates=checkpoint["duplicates"])
    if args.candidate_id:
        samples = [s for s in samples if s.candidate_id == args.candidate_id or
                   any(source.endswith("\x1f" + args.candidate_id) for source in s.label_sources)]
    if not args.rank:
        if not 0 <= args.sample_index < len(samples):
            raise ValueError("Sample index is outside the selected candidates.")
        samples = [samples[args.sample_index]]
    if not samples:
        raise ValueError("No candidate samples selected.")
    if args.rank:
        from src.data.records import context_key
        if len({context_key(s) for s in samples}) != 1:
            raise ValueError("--rank requires one physical context; select --scene-id and --experiment-id.")
    values = score_samples(checkpoint, model, samples, args.features, args.device, args.lvsm_checkpoint).flatten()
    rows = [{"sample": sample_key(s), "candidate": s.candidate_id,
             "target": checkpoint["target"], "ground_truth_relative_gain": s.psnr_gain}
            for s in samples]
    if checkpoint["target"] == "relative":
        for row, sample, value in zip(rows, samples, values.tolist(), strict=True):
            row["predicted_delta_db"] = (value * abs(sample.base_psnr)
                                         if sample.base_psnr is not None else None)
    return report_predictions(rows, values, args.rank)


if __name__ == "__main__":
    main()
