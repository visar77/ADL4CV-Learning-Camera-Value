"""Fresh, train-only LVSM embeddings from the RGB and each epoch's jittered poses."""
from collections import defaultdict
from pathlib import Path
import time

import torch

from src.data.batches import collate_cameras, collate_gain_samples
from src.data.fibonacci_jitter import FibonacciJitter
from src.data.records import digest
from src.models.backbones.lvsm import LVSM_CHECKPOINT_NAME, LVSMFeatureBackbone
from src.utils.devices import autocast_for, compute_precision, resolve_device
from src.utils.file_io import PROJECT_ROOT, file_sha256


def find_lvsm_weights(store, requested):
    if requested is not None:
        candidates = [requested]
    else:
        candidates = [store.backbone_path, PROJECT_ROOT / "data" / "weights" / LVSM_CHECKPOINT_NAME,
                      PROJECT_ROOT / LVSM_CHECKPOINT_NAME]
    for path in candidates:
        if path is not None and Path(path).is_file():
            return Path(path)
    raise FileNotFoundError(
        "Pose jitter needs the LVSM weights used to build the clean feature cache. "
        "Pass --lvsm-checkpoint with their local path."
    )


class JitteredLVSMFeatures:
    def __init__(self, samples, views_root, spec, checkpoint, *, degrees, seed, device, candidate_batch_size):
        self.device = resolve_device(device)
        self.precision = compute_precision(spec["precision"], self.device)
        if self.precision != spec["precision"]:
            raise ValueError("The live LVSM device must support the clean cache's precision.")
        if file_sha256(checkpoint) != spec["checkpoint_sha256"]:
            raise ValueError("LVSM weights do not match the clean feature cache.")
        self.image_size = spec["image_size"]
        self.candidate_batch_size = candidate_batch_size
        self.seed = seed
        self.sample_count = len(samples)
        self.jitter, centers = FibonacciJitter.from_views(views_root, (s.scene_id for s in samples), degrees)
        self.orbit_identity = digest({"directions": self.jitter.directions.tolist(),
                                      "centers": {scene: value.tolist() for scene, value in centers.items()}})
        self.contexts = self._prepare_contexts(samples, centers)
        self.backbone = LVSMFeatureBackbone(checkpoint, self.image_size, spec["latent_tokens"]).to(self.device).eval()
        self.backbone.requires_grad_(False)

    def _prepare_contexts(self, samples, centers):
        groups = defaultdict(list)
        for i, sample in enumerate(samples):
            # The first camera determines LVSM's context frame, so view order is significant.
            key = (sample.scene_id, sample.camera_convention, sample.context_poses,
                   sample.context_intrinsics, sample.image_paths)
            groups[key].append((i, sample))
        contexts = []
        for rows in groups.values():
            indices, candidates = zip(*rows)
            cameras = collate_cameras(candidates)
            context = cameras["context_poses"][:1]
            mask = cameras["mask"][:1]
            query = cameras["candidate_pose"][None]
            contexts.append({
                "sample": candidates[0], "indices": torch.tensor(indices),
                "context": context, "context_ids": self.jitter.lattice_ids(context, mask),
                "context_intrinsics": cameras["context_intrinsics"][:1], "mask": mask,
                "candidate": query, "candidate_ids": self.jitter.lattice_ids(query),
                "candidate_intrinsics": cameras["candidate_intrinsics"][None],
                "center": centers[candidates[0].scene_id][None],
            })
        return contexts

    @torch.inference_mode()
    def __call__(self, epoch):
        rotations, receipt = self.jitter.rotations(self.seed, epoch)
        features = torch.empty(self.sample_count, self.backbone.feature_dim)
        assigned = torch.zeros(self.sample_count, dtype=torch.bool)
        started = time.monotonic()
        print(f"jitter: encoding epoch {epoch} ({len(self.contexts)} training contexts)", flush=True)
        with autocast_for(self.precision, self.device):
            for number, batch in enumerate(self.contexts, 1):
                images = collate_gain_samples([batch["sample"]], self.image_size)["images"].to(self.device)
                context = self.jitter.apply(batch["context"], batch["context_ids"], batch["center"],
                                            rotations, batch["mask"])
                candidate = self.jitter.apply(batch["candidate"], batch["candidate_ids"],
                                              batch["center"], rotations)
                encoded = self.backbone.encode_context(images, context.to(self.device),
                                                       batch["mask"].to(self.device),
                                                       batch["context_intrinsics"].to(self.device))
                for start in range(0, len(batch["indices"]), self.candidate_batch_size):
                    end = start + self.candidate_batch_size
                    values = self.backbone.decode_candidates(
                        encoded, candidate[:, start:end].to(self.device),
                        batch["candidate_intrinsics"][:, start:end].to(self.device),
                    )[0].float().cpu()
                    indices = batch["indices"][start:end]
                    if values.shape != (len(indices), self.backbone.feature_dim):
                        raise ValueError("LVSM returned the wrong number of jittered embeddings.")
                    features[indices] = values
                    assigned[indices] = True
                if number == len(self.contexts) or number % 100 == 0:
                    print(f"jitter: epoch {epoch} context {number}/{len(self.contexts)}", flush=True)
        if not assigned.all() or not torch.isfinite(features).all():
            raise ValueError("Jittered embeddings are missing or nonfinite.")
        return features, {**receipt, "encode_seconds": time.monotonic() - started}
