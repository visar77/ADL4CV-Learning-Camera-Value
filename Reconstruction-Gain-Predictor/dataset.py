"""Build labelled manifests from renderer scores and camera/image metadata."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math

from PIL import Image

from src.utils.file_io import relative_path
from src.data.records import GainSample, audit_samples


def _records(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "results" in payload:
        payload = payload["results"]
    return payload if isinstance(payload, list) else [payload]


def _intrinsics(payload, frame, image_path=None, *, image_size=None):
    if image_size is None:
        with Image.open(image_path) as image:
            image_size = image.size
    width, height = image_size
    values = {**payload, **frame}
    if "fl_x" in values:
        fx = float(values["fl_x"])
        fy = float(values.get("fl_y", fx))
    elif "camera_angle_x" in values:
        fx = width / (2 * math.tan(float(values["camera_angle_x"]) / 2))
        fy = (height / (2 * math.tan(float(values["camera_angle_y"]) / 2))
              if "camera_angle_y" in values else fx)
    else:
        raise ValueError(f"Missing calibrated intrinsics for {image_path}")
    return (fx / width, fy / height, float(values.get("cx", width / 2)) / width,
            float(values.get("cy", height / 2)) / height)


def build_manifest(results_root: Path, views_root: Path, output: Path,
                   metrics_key: str = "metrics") -> list[GainSample]:
    """metrics_key selects the score block: "metrics" (8 corner test views) or "metrics_14view"."""
    samples = []
    skipped_experiments = []
    approximated_redundancy_candidates = []
    result_files = sorted(results_root.rglob("results.json"))
    if not result_files:
        raise ValueError(
            f"No results.json files found under {results_root.resolve()}. "
            "Specify --results-root and --views-root for your renderer outputs."
        )
    for results_path in result_files:
        for raw in _records(results_path):
            scene_id = str(raw["object_id"])
            experiment_id = str(raw["experiment_id"])
            source = relative_path(results_path, output.parent)
            view_dir = views_root / scene_id
            reconstructions = raw.get("reconstructions", {})
            base_reconstruction = reconstructions.get("base", {})
            metrics = raw.get(metrics_key) or {}
            base_metrics = metrics.get("base") or {}
            base_psnr = (base_metrics.get("averages") or {}).get("PSNR")
            status = raw.get("status")
            base_status = base_reconstruction.get("status")
            evaluation_status = base_reconstruction.get("evaluation_status")
            if status in {"skipped", "failed"}:
                reason = raw.get("skip_reason") or raw.get("error") or f"Experiment {status}"
            elif base_status in {"skipped", "failed", "running"}:
                reason = base_reconstruction.get("error") or f"Base reconstruction status is {base_status}"
            elif evaluation_status in {"failed", "running"}:
                reason = base_reconstruction.get("evaluation_error") or f"Base evaluation status is {evaluation_status}"
            elif base_psnr is None:
                reason = "Missing base PSNR"
            else:
                reason = None
            if reason is not None:
                skipped_experiments.append({"source_results": source, "object_id": scene_id,
                                            "experiment_id": experiment_id, "reason": reason})
                continue
            base = float(base_psnr)
            if not math.isfinite(base) or abs(base) < 1e-6:
                raise ValueError(f"Invalid base PSNR in {results_path}")
            context_indices = raw.get("train_lattice_indices")
            if context_indices is None:
                context_indices = base_reconstruction.get("train_lattice_indices")
            if context_indices is None:
                raise ValueError(f"Missing base training camera indices in {results_path}")
            if not context_indices:
                raise ValueError(f"Base training camera indices are empty in {results_path}")
            redundancy_ids = sorted(
                candidate_id for candidate_id, candidate in reconstructions.items()
                if candidate_id != "base" and candidate.get("status") == "redundant"
            )
            redundancy_camera_indices = {
                candidate_id: context_indices[index % len(context_indices)]
                for index, candidate_id in enumerate(redundancy_ids)
            }
            # Lattice indices always refer to the global manifest, never a temporary subset.
            transforms_path = view_dir / "global_transforms" / "transforms_train.json"
            if not transforms_path.is_file():
                transforms_path = view_dir / "transforms_train.json"
            payload = json.loads(transforms_path.read_text())
            frames = payload["frames"]
            def camera(index):
                frame = frames[int(index)]
                image_path = view_dir / frame["file_path"]
                if not image_path.suffix:
                    image_path = image_path.with_suffix(".png")
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                pose = tuple(float(v) for row in frame["transform_matrix"] for v in row)
                return relative_path(image_path, output.parent), pose, _intrinsics(payload, frame, image_path)
            context = [camera(i) for i in context_indices]
            for candidate_id, candidate in reconstructions.items():
                if candidate_id == "base" or candidate.get("status") not in {"complete", "redundant"}:
                    continue
                metric = metrics.get(candidate_id, {}).get("averages", {})
                is_redundant = candidate.get("status") == "redundant"
                # A redundant candidate has the scores of the base, which some results.json files don't repeat.
                if "PSNR" not in metric and not is_redundant:
                    continue
                index = candidate.get("candidate_lattice_index")
                candidate_indices = candidate.get("train_lattice_indices")
                if index is None and candidate_indices is not None:
                    added_indices = set(map(int, candidate_indices)) - set(map(int, context_indices))
                    if len(added_indices) == 1:
                        index = added_indices.pop()
                    elif added_indices or not is_redundant:
                        raise ValueError(f"Expected one added camera for {candidate_id} in {results_path}; "
                                         f"found {len(added_indices)}.")
                if index is None and is_redundant:
                    index = redundancy_camera_indices[candidate_id]
                    approximated_redundancy_candidates.append({
                        "source_results": source,
                        "candidate_id": str(candidate_id),
                        "candidate_lattice_index": int(index),
                        "reason": "candidate index missing; assigned a context camera as its redundant pose",
                    })
                if index is None:
                    raise ValueError(f"Missing candidate camera index for {candidate_id} in {results_path}")
                _, pose, intrinsics = camera(index)
                value = base if is_redundant else float(metric["PSNR"])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite candidate PSNR in {results_path}")
                gain = 0.0 if is_redundant else (value - base) / abs(base)
                candidate_psnr = base if is_redundant else value
                sample = GainSample(scene_id, experiment_id, str(candidate_id),
                                    tuple(c[0] for c in context), tuple(c[1] for c in context),
                                    pose, gain, source,
                                    base, candidate_psnr, tuple(c[2] for c in context), intrinsics,
                                    payload.get("camera_convention", "blender"),
                                    "redundancy_control" if is_redundant else "retrained",
                                    observed_gains=(0.0,) if is_redundant else (),
                                    path_base="manifest", path_root=output.resolve().parent)
                samples.append(sample)
    if not samples:
        raise ValueError(f"No complete PSNR candidate samples found in {len(result_files)} results.json files "
                         f"under {results_root.resolve()} after skipping {len(skipped_experiments)} experiments. "
                         "Check candidate statuses and PSNR metrics.")
    report = audit_samples(samples)
    report["skipped_experiments"] = skipped_experiments
    report["skipped_candidates"] = []  # Retain the legacy audit field.
    report["approximated_redundancy_candidates"] = approximated_redundancy_candidates
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(s.to_json()) + "\n" for s in samples))
    report["written_records"] = len(samples)
    output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2))
    return samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--views-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-key", default="metrics_14view", choices=("metrics", "metrics_14view"),
                        help="Score block: all 14 test views (default) or only the 8 corner test views")
    args = parser.parse_args(argv)
    try:
        samples = build_manifest(args.results_root, args.views_root, args.output, args.metrics_key)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Saved {len(samples)} samples to {args.output}")
    print(f"Audit: {args.output.with_suffix('.audit.json')}")


if __name__ == "__main__":
    main()
