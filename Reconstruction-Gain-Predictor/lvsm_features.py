"""Cache frozen LVSM embeddings for later gain-head training."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import json
import time

import torch

from src.data.batches import collate_cameras, collate_gain_samples, device_batch
from src.data.records import digest, require_calibration
from src.models.backbones.lvsm import LVSM_CHECKPOINT_NAME, LVSMFeatureBackbone
from src.utils.file_io import (
    PROJECT_ROOT,
    atomic_save,
    file_sha256,
    image_hashes,
    relative_path,
    resolve_reference,
)
from src.utils.devices import autocast_for, compute_precision, resolve_device
from src.utils.geometry import CAMERA_VERSION
from src.utils.manifest import load_manifest


CACHE_VERSION = 1


def context_identity(sample, hashes):
    # Order matters for the first-camera canonical orientation.
    return digest([sample.camera_convention, sample.context_poses, sample.context_intrinsics,
                   [hashes[str(p)] for p in sample.image_paths]])


def feature_identity(sample, hashes):
    return digest([context_identity(sample, hashes), sample.candidate_pose, sample.candidate_intrinsics])


# Explicit input semantics version; file locations and CLI edits do not change the mathematics.
# Bump this when resizing, camera normalization, tokenization or backbone computation changes.
INPUT_IMPLEMENTATION = "calibrated-rgb-context-only-lvsm-v1"
LEGACY_IMPLEMENTATIONS = {"78f0c62c6de61dd77ab0be5576d547e7aa74cad8c93323e7557c8d7c350afcd0"}


def implementation_identity():
    return digest({"input_implementation": INPUT_IMPLEMENTATION, "camera_version": CAMERA_VERSION})


def compatible_implementation(spec):
    return (spec.get("implementation") in {implementation_identity(), *LEGACY_IMPLEMENTATIONS}
            and spec.get("camera_version") == CAMERA_VERSION)


class FeatureStore:
    def __init__(self, path):
        self.path = Path(path)
        self.bundle = torch.load(self.path, map_location="cpu", weights_only=True)
        if self.bundle.get("format") != "gain_features_v1" or digest(self.bundle["spec"]) != self.bundle["identity"]:
            raise ValueError("Invalid feature-cache format or metadata fingerprint.")
        spec = self.bundle["spec"]
        if not compatible_implementation(spec):
            raise ValueError("Feature cache predates the current input implementation. Re-extract features.")
        self.identity = self.bundle["identity"]
        self.spec = spec

    @property
    def backbone_path(self):
        reference = self.bundle.get("backbone_path")
        return resolve_reference(reference, self.path.resolve().parent) if reference else None

    def matrix(self, samples):
        hashes = image_hashes(samples)
        keys = [feature_identity(s, hashes) for s in samples]
        missing = [k for k in keys if k not in self.bundle["features"]]
        if missing:
            raise ValueError(f"Cache is missing {len(missing)} inputs (images/cameras may have changed). Re-extract features.")
        values = torch.stack([self.bundle["features"][k] for k in keys]).float()
        if values.ndim != 2 or not torch.isfinite(values).all():
            raise ValueError("Cache contains invalid feature tensors.")
        return values


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def extract_features(samples, output, backbone_factory, backbone_spec, image_size=512,
                     candidate_batch_size=1, device="auto", precision="fp32", backbone_checkpoint=None,
                     cache_contexts=True):
    """Encode each context once and reuse completed cache files.

    The factory returns a module with encode_context and decode_candidates methods.
    The spec identifies its checkpoint and configuration. cache_contexts=False skips saving the
    encoded context (several MB each); resuming then re-encodes contexts with pending candidates.
    """
    if candidate_batch_size < 1 or image_size < 1:
        raise ValueError("Image size and candidate batch size must be positive.")
    device = resolve_device(device)
    precision = compute_precision(precision, device)
    overall_start = time.perf_counter()
    require_calibration(samples)
    root = Path(output)
    if root.suffix == ".pt":
        bundle_path, cache_root = root, root.with_suffix("")
    else:
        bundle_path, cache_root = root / "features.pt", root
    print(f"features: hashing source images for {len(samples)} records ({device}, {precision})", flush=True)
    hash_start = time.perf_counter()
    hashes = image_hashes(samples)
    hash_seconds = time.perf_counter() - hash_start
    spec = {**backbone_spec, "image_size": image_size, "precision": precision,
            "camera_version": CAMERA_VERSION, "implementation": implementation_identity(),
            "cache_version": CACHE_VERSION}
    identity = digest(spec)
    namespace = cache_root / identity
    groups = defaultdict(dict)
    for sample in samples:
        groups[context_identity(sample, hashes)][feature_identity(sample, hashes)] = sample
    backbone = None
    features = {}
    timing = {"load_seconds": 0., "encode_seconds": 0., "decode_seconds": 0.,
              "encoded_contexts": 0, "decoded_candidates": 0, "reused_candidates": 0,
              "hash_seconds": hash_seconds, "backbone_init_seconds": 0.}
    for number, (context_id, candidates) in enumerate(groups.items(), 1):
        pending = []
        for key, sample in candidates.items():
            path = namespace / "candidates" / f"{key}.pt"
            if path.is_file():
                features[key] = torch.load(path, map_location="cpu", weights_only=True)
                timing["reused_candidates"] += 1
            else:
                pending.append((key, sample))
        if not pending:
            continue
        if backbone is None:
            print("features: loading frozen backbone weights (once)", flush=True)
            init_start = time.perf_counter()
            backbone = backbone_factory().to(device).eval().requires_grad_(False)
            _sync(device)
            timing["backbone_init_seconds"] += time.perf_counter() - init_start
        context_path = namespace / "contexts" / f"{context_id}.pt"
        with torch.inference_mode(), autocast_for(precision, device):
            if context_path.is_file():
                context = device_batch(torch.load(context_path, map_location="cpu", weights_only=True), device)
            else:
                start = time.perf_counter()
                batch = device_batch(collate_gain_samples([pending[0][1]], image_size), device)
                _sync(device)
                timing["load_seconds"] += time.perf_counter() - start
                views = len(pending[0][1].context_poses)
                detail = (f"; {backbone_spec['latent_tokens'] + views*(image_size//8)**2:,} encoder tokens"
                          if backbone_spec.get("name") == "lvsm" else "")
                print(f"features: encoding context {number}/{len(groups)} ({views} views{detail})", flush=True)
                start = time.perf_counter()
                context = backbone.encode_context(batch["images"], batch["context_poses"],
                                                  batch["mask"], batch["context_intrinsics"])
                _sync(device)
                timing["encode_seconds"] += time.perf_counter() - start
                timing["encoded_contexts"] += 1
                if cache_contexts:
                    atomic_save({k: v.detach().cpu() for k, v in context.items()}, context_path)
            print(f"features: decoding {len(pending)} uncached candidates for context {number}/{len(groups)} "
                  f"(batch size {candidate_batch_size})", flush=True)
            for offset in range(0, len(pending), candidate_batch_size):
                chunk = pending[offset:offset + candidate_batch_size]
                cameras = device_batch(collate_cameras([s for _, s in chunk]), device)
                start = time.perf_counter()
                values = backbone.decode_candidates(context, cameras["candidate_pose"][None],
                                                      cameras["candidate_intrinsics"][None])[0]
                _sync(device)
                timing["decode_seconds"] += time.perf_counter() - start
                if values.ndim != 2 or len(values) != len(chunk) or not torch.isfinite(values).all():
                    raise ValueError("Backbone must return finite features [B,Q,D].")
                for (key, _), value in zip(chunk, values):
                    features[key] = value.detach().float().cpu()
                    atomic_save(features[key], namespace / "candidates" / f"{key}.pt")
                timing["decoded_candidates"] += len(chunk)
        print(f"features: context {number}/{len(groups)}, {len(features)} candidates", flush=True)
    if not features:
        raise ValueError("No feature samples selected.")
    timing["total_seconds"] = time.perf_counter() - overall_start
    print(f"features: finished in {timing['total_seconds']:.1f}s; "
          f"{timing['encoded_contexts']} contexts encoded, {timing['decoded_candidates']} candidates decoded, "
          f"{timing['reused_candidates']} candidates reused", flush=True)
    bundle = {"format": "gain_features_v1", "identity": identity, "spec": spec,
              "features": features, "timing": timing}
    if backbone_checkpoint is not None:
        bundle["backbone_path"] = relative_path(backbone_checkpoint, bundle_path.parent)
    atomic_save(bundle, bundle_path)
    bundle_path.with_suffix(".timing.json").write_text(json.dumps(timing, indent=2))
    return bundle_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--lvsm-checkpoint", type=Path, default=PROJECT_ROOT / LVSM_CHECKPOINT_NAME)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--lvsm-latent-tokens", type=int, default=3072)
    parser.add_argument("--candidate-batch-size", type=int, default=1)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-context-cache", action="store_true",
                        help="Do not save encoded contexts (saves disk; resume re-encodes)")
    args = parser.parse_args(argv)
    samples = load_manifest(args.dataset, views_root=args.views_root)

    def factory():
        return LVSMFeatureBackbone(args.lvsm_checkpoint, args.image_size, args.lvsm_latent_tokens)

    args.device = resolve_device(args.device)
    print("features: checking/hashing backbone checkpoint", flush=True)
    output_bundle = args.output if args.output.suffix == ".pt" else args.output / "features.pt"
    initialized = None
    cached_sha = None
    if not args.lvsm_checkpoint.is_file() and output_bundle.is_file():
        existing = FeatureStore(output_bundle)
        if (existing.backbone_path is not None
                and existing.backbone_path.resolve() == args.lvsm_checkpoint.resolve()
                and existing.spec.get("name") == "lvsm"):
            cached_sha = existing.spec.get("checkpoint_sha256")
    if args.lvsm_checkpoint.is_file():
        checkpoint_sha = file_sha256(args.lvsm_checkpoint)
    elif cached_sha:
        # Complete feature caches are useful even when backbone weights are not deployed.
        checkpoint_sha = cached_sha
    else:
        initialized = factory()  # Downloads only when neither weights nor usable cache metadata exist.
        checkpoint_sha = file_sha256(args.lvsm_checkpoint)
    spec = {"name": "lvsm", "checkpoint_sha256": checkpoint_sha,
            "latent_tokens": args.lvsm_latent_tokens}
    def checked_factory():
        backbone = initialized if initialized is not None else factory()
        if file_sha256(args.lvsm_checkpoint) != checkpoint_sha:
            raise ValueError("Backbone weights do not match the resumed feature cache.")
        return backbone
    path = extract_features(samples, args.output, checked_factory,
                            spec, args.image_size, args.candidate_batch_size, args.device, args.precision, args.lvsm_checkpoint,
                            cache_contexts=not args.no_context_cache)
    print(f"Saved features to {path}")


if __name__ == "__main__":
    main()
