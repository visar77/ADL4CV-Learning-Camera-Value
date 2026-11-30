"""Upgrade calibration and paths in archived manifests."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import math
import shutil

from PIL import Image
import numpy as np
import torch

from dataset import _intrinsics
from src.data.records import audit_samples, require_calibration, sample_key
from src.utils.file_io import relative_path, resolve_reference
from src.utils.geometry import to_opencv
from src.utils.manifest import load_manifest


def relativize_manifest(path: Path):
    """Migrate paths in place, preserving labels, observations and provenance IDs."""
    samples = load_manifest(path)
    migrated = []
    for sample in samples:
        for image in sample.image_paths:
            if not image.is_file():
                raise FileNotFoundError(f"Cannot migrate missing image {image}. Regenerate from local renderer data.")
        source = resolve_reference(sample.source_results, sample.path_root)
        migrated.append(replace(sample,
                                context_image_paths=tuple(relative_path(p, path.parent) for p in sample.image_paths),
                                source_results=relative_path(source, path.parent),
                                path_base="manifest", path_root=path.resolve().parent))
    temporary = path.with_name(path.name + ".part")
    temporary.write_text("".join(json.dumps(s.to_json()) + "\n" for s in migrated))
    temporary.replace(path)
    path.with_suffix(".audit.json").write_text(json.dumps(audit_samples(migrated), indent=2))
    return migrated


def _transform_paths(root):
    paths = []
    for name in ("transforms_train.json", "transforms_test.json"):
        global_path = root / "global_transforms" / name
        candidate = global_path if global_path.is_file() else root / name
        if candidate.is_file():
            paths.append(candidate)
    return paths


def _calibration_root(sample, views_root):
    if views_root is not None:
        root = Path(views_root) / sample.scene_id
        if _transform_paths(root):
            return root
        raise ValueError(f"No camera transform JSON found under {root}.")
    # Locate metadata from the existing image, not a reconstruction-results directory.
    image = sample.image_paths[0]
    for location in (image.absolute(), image.resolve()):
        for ancestor in location.parents:
            if _transform_paths(ancestor):
                return ancestor
    raise ValueError(f"Cannot find camera transforms beside {sample.image_paths[0]}. "
                     "Supply --views-root pointing to the existing directory containing scene folders. "
                     "Calibration cannot be inferred from RGB/poses alone; no default FOV is assumed.")


def upgrade_manifest(path: Path, *, views_root=None):
    """Fill legacy calibration from existing camera JSONs, without rebuilding labels.

    No result scores, reconstruction files, GPU, or candidate RGB are required.
    Match context images and poses, and match candidate poses against the global
    camera catalogue. Validate every record before writing or creating a backup.
    """
    samples = load_manifest(path)
    catalogues = {}
    migrated = []
    for sample in samples:
        image_sizes = []
        for image_path in sample.image_paths:
            with Image.open(image_path) as image:
                image_sizes.append(image.size)
        context_intrinsics = sample.context_intrinsics
        candidate_intrinsics = sample.candidate_intrinsics
        if not context_intrinsics or candidate_intrinsics is None:
            root = _calibration_root(sample, views_root)
            if root not in catalogues:
                frames = []
                for transform in _transform_paths(root):
                    payload = json.loads(transform.read_text())
                    convention = payload.get("camera_convention", "blender")
                    for frame in payload["frames"]:
                        image = root / frame["file_path"]
                        if not image.suffix:
                            image = image.with_suffix(".png")
                        pose = to_opencv(torch.tensor(frame["transform_matrix"], dtype=torch.float64), convention).numpy()
                        frames.append((payload, frame, image.resolve(), pose))
                catalogues[root] = frames
            catalogue = catalogues[root]
            def calibrated(pose_values, image_path=None, fallback_size=None):
                pose = to_opencv(torch.tensor(pose_values, dtype=torch.float64).reshape(4, 4),
                                 sample.camera_convention).numpy()
                matches = [entry for entry in catalogue if np.allclose(entry[3], pose, rtol=0, atol=1e-5)]
                if image_path is not None:
                    by_path = [entry for entry in catalogue if entry[2] == image_path.resolve()]
                    if by_path:
                        matches = [entry for entry in by_path if np.allclose(entry[3], pose, rtol=0, atol=1e-5)]
                if not matches:
                    raise ValueError(f"Camera pose for {sample_key(sample)} is absent from {root}; "
                                     "verify that its existing images and transforms belong to the same corpus.")
                values = []
                for payload, frame, image, _ in matches:
                    info = {**payload, **frame}
                    size = (info["w"], info["h"]) if "w" in info and "h" in info else None
                    if size is None and image.is_file():
                        with Image.open(image) as source:
                            size = source.size
                    if size is None:
                        size = fallback_size
                    if size is None:
                        raise ValueError(f"Image dimensions are required for candidate calibration in {root}; "
                                         "store w/h in its camera metadata when image sizes differ.")
                    value = _intrinsics(payload, frame, image_size=size)
                    if not all(math.isfinite(x) for x in value) or min(value[:2]) <= 0:
                        raise ValueError(f"Invalid calibration in {root}.")
                    values.append(value)
                if any(not np.allclose(values[0], value, rtol=0, atol=1e-7) for value in values[1:]):
                    raise ValueError(f"Ambiguous candidate calibration for {sample_key(sample)} in {root}.")
                return values[0]
            if not context_intrinsics:
                context_intrinsics = tuple(calibrated(pose, image, size) for pose, image, size in
                                           zip(sample.context_poses, sample.image_paths, image_sizes))
            if candidate_intrinsics is None:
                # Shared-size rendered corpora need no candidate RGB for FOV calibration.
                common_size = image_sizes[0] if len(set(image_sizes)) == 1 else None
                candidate_intrinsics = calibrated(sample.candidate_pose, fallback_size=common_size)
        source = resolve_reference(sample.source_results, sample.path_root)
        migrated.append(replace(sample, context_intrinsics=context_intrinsics,
                                candidate_intrinsics=candidate_intrinsics,
                                context_image_paths=tuple(relative_path(p, path.parent) for p in sample.image_paths),
                                source_results=relative_path(source, path.parent),
                                path_base="manifest", path_root=path.resolve().parent))
    require_calibration(migrated, path)
    content = "".join(json.dumps(s.to_json()) + "\n" for s in migrated)
    if content != path.read_text():
        backup = path.with_name(path.name + ".bak")
        if backup.exists():
            # Never replace a previous backup with a different original dataset.
            index = 1
            while backup.with_name(backup.name + f".{index}").exists():
                index += 1
            backup = backup.with_name(backup.name + f".{index}")
        shutil.copy2(path, backup)
        temporary = path.with_name(path.name + ".part")
        temporary.write_text(content)
        temporary.replace(path)
    path.with_suffix(".audit.json").write_text(json.dumps(audit_samples(migrated), indent=2))
    return migrated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--upgrade", type=Path)
    operation.add_argument("--relativize", type=Path)
    parser.add_argument("--views-root", type=Path)
    args = parser.parse_args(argv)
    target = args.upgrade or args.relativize
    if not target.is_file():
        existing = sorted(target.parent.glob("*.jsonl"))
        parser.error(f"Manifest not found: {target}. New manifests need no migration. Available: {existing}")
    try:
        samples = (upgrade_manifest(target, views_root=args.views_root) if args.upgrade
                   else relativize_manifest(target))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Migrated {len(samples)} records in {target}.")


if __name__ == "__main__":
    main()
