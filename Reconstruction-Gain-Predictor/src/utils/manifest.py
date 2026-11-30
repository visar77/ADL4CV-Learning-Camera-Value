"""Read and validate labelled JSONL manifests."""
from __future__ import annotations

from pathlib import Path
import json
import math

from src.data.records import GainSample, sample_key
from src.utils.file_io import PROJECT_ROOT


def _rebase_image(path, scene, views_root):
    parts = Path(path).parts
    for index in range(len(parts) - 2, -1, -1):
        if parts[index:index + 2] == ("views", scene):
            suffix = parts[index + 1:]
            if ".." not in suffix and len(suffix) > 1:
                return str(views_root.joinpath(*suffix))
    raise ValueError(f"Cannot rebase image {path!r} under --views-root for scene {scene!r}")


def load_manifest(path: Path, *, views_root=None) -> list[GainSample]:
    path = Path(path)
    if views_root is not None:
        views_root = Path(views_root).resolve()
    samples = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            aliases = ("metric", "base_metric", "candidate_metric")
            if any(key in raw for key in aliases):
                if tuple(raw.pop(key) for key in aliases) != ("PSNR", raw["base_psnr"], raw["candidate_psnr"]):
                    raise ValueError("Exported PSNR aliases disagree with the canonical labels")
            if views_root is not None:
                raw["context_image_paths"] = [
                    _rebase_image(image, raw["scene_id"], views_root) for image in raw["context_image_paths"]
                ]
            for key in ("context_poses", "context_intrinsics"):
                if key in raw:
                    raw[key] = tuple(tuple(float(v) for v in row) for row in raw[key])
            for key in ("candidate_pose", "candidate_intrinsics", "context_image_paths",
                        "label_sources", "observed_gains"):
                if raw.get(key) is not None:
                    raw[key] = tuple(raw[key])
            root = path.resolve().parent if raw.get("path_base") == "manifest" else PROJECT_ROOT
            sample = GainSample(**raw, path_root=root)
            if sample.path_base not in {None, "manifest"}:
                raise ValueError("path_base must be manifest")
            if not sample.context_poses or len(sample.context_image_paths) != len(sample.context_poses):
                raise ValueError("context image/pose lengths differ")
            poses = (*sample.context_poses, sample.candidate_pose)
            if any(len(p) != 16 or not all(math.isfinite(v) for v in p) for p in poses):
                raise ValueError("poses must be finite flattened 4x4 matrices")
            if sample.camera_convention not in {"blender", "opencv"}:
                raise ValueError("camera_convention must be blender or opencv")
            if sample.context_intrinsics and len(sample.context_intrinsics) != len(sample.context_poses):
                raise ValueError("context intrinsics/pose lengths differ")
            intrinsics = (*sample.context_intrinsics, *((sample.candidate_intrinsics,) if sample.candidate_intrinsics else ()))
            if any(len(k) != 4 or not all(math.isfinite(v) for v in k) or min(k[:2]) <= 0 for k in intrinsics):
                raise ValueError("intrinsics must contain finite fx,fy,cx,cy with positive focal lengths")
            values = (sample.psnr_gain, *sample.observed_gains,
                      *((sample.base_psnr,) if sample.base_psnr is not None else ()),
                      *((sample.candidate_psnr,) if sample.candidate_psnr is not None else ()))
            if not all(math.isfinite(v) for v in values):
                raise ValueError("labels must be finite")
            samples.append(sample)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid manifest record at line {line_number}: {error}") from error
    if not samples:
        raise ValueError(f"No records found in {path}")
    if len({sample_key(s) for s in samples}) != len(samples):
        raise ValueError("Manifest contains duplicate sample IDs.")
    return samples
