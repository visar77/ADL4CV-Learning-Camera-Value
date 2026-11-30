"""Manifest records, physical camera identities, labels, and duplicate audits."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any
import hashlib
import json

import numpy as np
import torch

from src.utils.file_io import resolve_reference


@dataclass(frozen=True)
class GainSample:
    scene_id: str
    experiment_id: str
    candidate_id: str
    context_image_paths: tuple[str, ...]
    context_poses: tuple[tuple[float, ...], ...]
    candidate_pose: tuple[float, ...]
    psnr_gain: float
    source_results: str
    base_psnr: float | None = None
    candidate_psnr: float | None = None
    context_intrinsics: tuple[tuple[float, ...], ...] = ()
    candidate_intrinsics: tuple[float, ...] | None = None
    camera_convention: str = "blender"
    label_kind: str = "retrained"
    label_sources: tuple[str, ...] = ()
    observed_gains: tuple[float, ...] = ()
    path_base: str | None = None
    path_root: Path | None = field(default=None, compare=False, repr=False)

    @property
    def image_paths(self) -> tuple[Path, ...]:
        root = self.path_root or Path.cwd()
        return tuple(resolve_reference(path, root) for path in self.context_image_paths)

    def to_json(self) -> dict[str, Any]:
        record = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "path_root"}
        if self.path_base is None:
            record.pop("path_base")  # Preserve signatures of legacy records.
        return record


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sample_key(sample: GainSample) -> str:
    return f"{sample.scene_id}\x1f{sample.experiment_id}\x1f{sample.candidate_id}"


def context_key(sample: GainSample) -> str:
    """Physical context group, independent of experiment alias and view order."""
    intrinsics = sample.context_intrinsics or (None,) * len(sample.context_poses)
    views = sorted(zip(sample.context_image_paths, sample.context_poses, intrinsics))
    return digest([sample.scene_id, sample.camera_convention, views])


def input_key(sample: GainSample) -> str:
    return digest([context_key(sample), sample.candidate_pose, sample.candidate_intrinsics])


def audit_samples(samples: list[GainSample]) -> dict:
    groups = defaultdict(list)
    for sample in samples:
        groups[input_key(sample)].append(sample)
    duplicates = []
    for key, group in groups.items():
        observations = [v for s in group for v in (s.observed_gains or (s.psnr_gain,))]
        if len(observations) > 1:
            duplicates.append({"input_key": key, "sample_ids": [sample_key(s) for s in group],
                               "observations": len(observations),
                               "gain_range": max(observations) - min(observations),
                               "gain_std": float(np.std(observations))})
    return {"records": len(samples), "scenes": len({s.scene_id for s in samples}),
            "contexts": len({context_key(s) for s in samples}), "unique_inputs": len(groups),
            "redundancy_records": sum(s.label_kind == "redundancy_control" for s in samples),
            "negative_gains": sum(s.psnr_gain < 0 for s in samples), "duplicates": duplicates}


def deduplicate_samples(samples: list[GainSample], *, average_base=False) -> list[GainSample]:
    """Average repeated observations, retaining their labels and provenance."""
    groups = defaultdict(list)
    for sample in samples:
        groups[input_key(sample)].append(sample)
    result = []
    for group in groups.values():
        observations = tuple(v for s in group for v in (s.observed_gains or (s.psnr_gain,)))
        sources = tuple(v for s in group for v in (s.label_sources or (sample_key(s),)))
        candidate_values = [s.candidate_psnr for s in group]
        candidate = (sum(candidate_values) / len(candidate_values)
                     if all(v is not None for v in candidate_values) else None)
        base = group[0].base_psnr
        if average_base:
            base = sum(s.base_psnr for s in group) / len(group)
        result.append(replace(group[0], psnr_gain=sum(observations) / len(observations), base_psnr=base,
                              candidate_psnr=candidate, label_sources=sources,
                              observed_gains=observations))
    return result


def require_calibration(samples, manifest=None):
    missing = sum(not s.context_intrinsics or s.candidate_intrinsics is None for s in samples)
    if missing:
        name = str(manifest) if manifest is not None else "<existing-manifest.jsonl>"
        raise ValueError(
            f"{missing}/{len(samples)} records lack calibrated intrinsics. "
            f"Upgrade the existing manifest with: python -m experiments.regressor.manifest_migration --upgrade {name}. "
            "This uses the camera metadata beside its existing images and preserves labels; "
            "--relativize only changes paths. Use --views-root to specify another existing camera-metadata root."
        )


def signed_gains(samples):
    """Measured candidate PSNR minus base PSNR, in dB."""
    return torch.tensor([s.candidate_psnr - s.base_psnr for s in samples], dtype=torch.float32)
