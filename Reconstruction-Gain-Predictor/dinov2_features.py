"""Cache one frozen DINOv2 global embedding per distinct context image."""
from pathlib import Path
import argparse

import torch

from src.data.batches import _context_images
from src.data.records import digest
from src.models.dinov2 import (
    DINO_FEATURE_DIM,
    DINO_IMAGE_SIZE,
    DINOv2FeatureBackbone,
    dinov2_spec,
    resolve_dinov2_snapshot,
)
from src.utils.devices import resolve_device
from src.utils.file_io import atomic_save, image_hashes
from src.utils.manifest import load_manifest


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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    samples = load_manifest(args.dataset, views_root=args.views_root)
    output = extract_features(samples, args.output, batch_size=args.batch_size,
                              device=args.device, snapshot=args.dinov2_checkpoint)
    print(f"Saved features to {output}")


if __name__ == "__main__":
    main()
