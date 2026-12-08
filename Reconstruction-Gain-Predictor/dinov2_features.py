"""Cache frozen DINOv2 global or patch embeddings per distinct context image."""
from pathlib import Path
import argparse

import numpy as np
import torch

from src.data.batches import _context_images
from src.data.records import digest
from src.models.dinov2 import (
    DINO_FEATURE_DIM,
    DINO_IMAGE_SIZE,
    DINO_PATCH_GRID,
    DINOv2FeatureBackbone,
    dinov2_spec,
    resolve_dinov2_snapshot,
)
from src.utils.devices import resolve_device
from src.utils.file_io import atomic_save, image_hashes
from src.utils.manifest import load_manifest

PATCH_CACHE_FORMAT = "dinov2_patch_features_v1"


def _patch_metadata(path):
    metadata = torch.load(Path(path) / "index.pt", map_location="cpu", weights_only=True)
    images = metadata.get("images")
    if (metadata.get("format") != PATCH_CACHE_FORMAT
            or metadata.get("spec") != dinov2_spec("patches")
            or digest(metadata["spec"]) != metadata.get("identity")
            or not isinstance(images, list) or not all(isinstance(key, str) for key in images)
            or len(set(images)) != len(images)):
        raise ValueError("Invalid or incompatible DINOv2 patch cache metadata.")
    return metadata


class DINOv2FeatureStore:
    def __init__(self, path):
        self.path = Path(path)
        self.bundle = torch.load(self.path, map_location="cpu", weights_only=True)
        if (self.bundle.get("format") != "dinov2_features_v1"
                or self.bundle.get("spec") != dinov2_spec()
                or digest(self.bundle["spec"]) != self.bundle.get("identity")
                or not isinstance(self.bundle.get("features"), dict)):
            raise ValueError("Invalid or incompatible DINOv2 feature cache.")
        self.spec = self.bundle["spec"]
        self.identity = self.bundle["identity"]

    def view_tensors(self, samples):
        hashes = image_hashes(samples)
        keys = sorted(set(hashes.values()))
        features = self.bundle["features"]
        missing = [key for key in keys if key not in features]
        if missing:
            raise ValueError(
                f"DINOv2 cache is missing {len(missing)} images. "
                "Run dinov2_features.py on the current manifest."
            )
        values = [features[key] for key in keys]
        if any(not isinstance(value, torch.Tensor) or value.shape != (DINO_FEATURE_DIM,)
               or not torch.isfinite(value).all() for value in values):
            raise ValueError("DINOv2 cache contains invalid image embeddings.")
        lookup = {key: index for index, key in enumerate(keys)}
        indices = torch.zeros(len(samples), max(len(s.image_paths) for s in samples), dtype=torch.long)
        for i, sample in enumerate(samples):
            indices[i, :len(sample.image_paths)] = torch.tensor(
                [lookup[hashes[str(path)]] for path in sample.image_paths], dtype=torch.long,
            )
        return torch.stack(values).float(), indices


class DINOv2PatchFeatureStore:
    def __init__(self, path, *, writable=False):
        self.path = Path(path)
        if not self.path.is_dir():
            raise ValueError(f"DINOv2 patch cache must be a directory: {self.path}")
        metadata = _patch_metadata(self.path)
        self.spec = metadata["spec"]
        self.identity = metadata["identity"]
        self.indices = {key: index for index, key in enumerate(metadata["images"])}
        mode = "r+" if writable else "c"
        self.values = np.load(self.path / "patches.npy", mmap_mode=mode, allow_pickle=False)
        self.completed = np.load(self.path / "completed.npy", mmap_mode=mode, allow_pickle=False)
        expected = (len(self.indices), DINO_PATCH_GRID ** 2, DINO_FEATURE_DIM)
        if (self.values.shape != expected or self.values.dtype != np.float16
                or self.completed.shape != (len(self.indices),) or self.completed.dtype != np.bool_):
            raise ValueError("Invalid DINOv2 patch cache array shape or dtype.")

    def view_tensors(self, samples):
        hashes = image_hashes(samples)
        missing = sorted(set(hashes.values()) - self.indices.keys())
        if missing:
            raise ValueError(f"DINOv2 patch cache is missing {len(missing)} images. "
                             "Create a patch cache for this manifest.")
        required = sorted({self.indices[key] for key in hashes.values()})
        incomplete = sum(not self.completed[index] for index in required)
        if incomplete:
            raise ValueError(f"DINOv2 patch cache has {incomplete} incomplete images. Resume extraction.")
        for offset in range(0, len(required), 16):
            if not np.isfinite(self.values[required[offset:offset + 16]]).all():
                raise ValueError("DINOv2 patch cache contains nonfinite embeddings.")
        indices = torch.zeros(len(samples), max(len(s.image_paths) for s in samples), dtype=torch.long)
        for i, sample in enumerate(samples):
            indices[i, :len(sample.image_paths)] = torch.tensor(
                [self.indices[hashes[str(path)]] for path in sample.image_paths], dtype=torch.long,
            )
        return torch.from_numpy(self.values), indices


def extract_patch_features(samples, output, *, batch_size=32, device="auto", snapshot=None):
    if batch_size < 1:
        raise ValueError("DINOv2 extraction batch size must be positive.")
    root = Path(output)
    if root.suffix == ".pt":
        raise ValueError("The patch-cache output must be a separate directory, not a .pt file.")
    root.mkdir(parents=True, exist_ok=True)
    hashes = image_hashes(samples)
    paths_by_hash = {key: path for path, key in hashes.items()}
    keys = sorted(paths_by_hash)
    index_path = root / "index.pt"
    values_path = root / "patches.npy"
    completed_path = root / "completed.npy"
    if not index_path.exists():
        if any(root.iterdir()):
            raise ValueError("Patch cache output must be a new or empty directory.")
        spec = dinov2_spec("patches")
        atomic_save({"format": PATCH_CACHE_FORMAT, "spec": spec, "identity": digest(spec),
                     "images": keys}, index_path)
    metadata = _patch_metadata(root)
    missing = set(keys) - set(metadata["images"])
    if missing:
        raise ValueError(f"Patch cache was created for a different image set; {len(missing)} images are missing. "
                         "Use a new output directory.")
    shape = (len(metadata["images"]), DINO_PATCH_GRID ** 2, DINO_FEATURE_DIM)
    if not values_path.exists():
        if completed_path.exists():
            completed = np.load(completed_path, mmap_mode="r", allow_pickle=False)
            if (completed.shape != (shape[0],) or completed.dtype != np.bool_ or completed.any()):
                raise ValueError("Patch cache has completed entries but no patch array; use a new directory.")
        values = np.lib.format.open_memmap(
            values_path, mode="w+", dtype=np.float16, shape=shape,
        )
        values.flush()
        del values
    if not completed_path.exists():
        values = np.load(values_path, mmap_mode="r", allow_pickle=False)
        if values.shape != shape or values.dtype != np.float16:
            raise ValueError("Invalid DINOv2 patch cache array shape or dtype.")
        completed = np.lib.format.open_memmap(
            completed_path, mode="w+", dtype=np.bool_, shape=(shape[0],),
        )
        completed[:] = False
        completed.flush()
        del values, completed

    store = DINOv2PatchFeatureStore(root, writable=True)
    needed = [key for key in keys if not store.completed[store.indices[key]]]
    print(f"DINOv2 patches: {len(keys)} distinct images, {len(needed)} not yet cached", flush=True)
    if not needed:
        store.view_tensors(samples)
        return root

    device = resolve_device(device)
    model = DINOv2FeatureBackbone(resolve_dinov2_snapshot(snapshot)).to(device).eval()
    pending = []
    with torch.inference_mode():
        for batch, offset in enumerate(range(0, len(needed), batch_size), 1):
            chunk = needed[offset:offset + batch_size]
            images, _ = _context_images([paths_by_hash[key] for key in chunk], DINO_IMAGE_SIZE)
            values = model.encode_patches(images[0].to(device)).to(torch.float16).cpu()
            if (values.shape != (len(chunk), DINO_PATCH_GRID ** 2, DINO_FEATURE_DIM)
                    or not torch.isfinite(values).all()):
                raise ValueError("DINOv2 returned invalid patch embeddings.")
            positions = [store.indices[key] for key in chunk]
            store.values[positions] = values.numpy()
            pending.extend(positions)
            if batch % 10 == 0 or offset + len(chunk) == len(needed):
                store.values.flush()
                store.completed[pending] = True
                store.completed.flush()
                pending.clear()
                print(f"DINOv2 patches: cached {offset + len(chunk)}/{len(needed)} new images", flush=True)
    return root


def extract_features(samples, output, *, batch_size=32, device="auto", snapshot=None):
    if batch_size < 1:
        raise ValueError("DINOv2 extraction batch size must be positive.")
    output = Path(output)
    if output.suffix != ".pt":
        output = output / "features.pt"
    store = DINOv2FeatureStore(output) if output.is_file() else None
    features = dict(store.bundle["features"]) if store is not None else {}
    hashes = image_hashes(samples)
    paths_by_hash = {key: path for path, key in hashes.items()}
    needed = sorted(paths_by_hash.keys() - features.keys())
    print(f"DINOv2: {len(paths_by_hash)} distinct images, {len(needed)} not yet cached", flush=True)
    if not needed:
        store.view_tensors(samples)
        return output

    device = resolve_device(device)
    model = DINOv2FeatureBackbone(resolve_dinov2_snapshot(snapshot)).to(device).eval()
    bundle = {"format": "dinov2_features_v1", "spec": dinov2_spec(),
              "identity": digest(dinov2_spec()), "features": features}
    with torch.inference_mode():
        for batch, offset in enumerate(range(0, len(needed), batch_size), 1):
            keys = needed[offset:offset + batch_size]
            images, _ = _context_images([paths_by_hash[key] for key in keys], DINO_IMAGE_SIZE)
            values = model.encode_images(images[0].to(device)).float().cpu()
            if values.shape != (len(keys), DINO_FEATURE_DIM) or not torch.isfinite(values).all():
                raise ValueError("DINOv2 returned invalid image embeddings.")
            features.update(zip(keys, values, strict=True))
            if batch % 10 == 0 or offset + len(keys) == len(needed):
                atomic_save(bundle, output)
                print(f"DINOv2: cached {offset + len(keys)}/{len(needed)} new images", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views-root", type=Path)
    parser.add_argument("--dinov2-checkpoint", type=Path, help="Local pinned model snapshot directory.")
    parser.add_argument("--feature-type", choices=("global", "patches"), default="global")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    samples = load_manifest(args.dataset, views_root=args.views_root)
    extractor = extract_patch_features if args.feature_type == "patches" else extract_features
    output = extractor(samples, args.output, batch_size=args.batch_size,
                       device=args.device, snapshot=args.dinov2_checkpoint)
    print(f"Saved features to {output}")


if __name__ == "__main__":
    main()
