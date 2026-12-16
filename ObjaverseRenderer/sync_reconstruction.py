"""Stage, publish, and restore FastGS views and completed scores."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile

from face_views import update_combined
from gaussian_initialization import sha256


METRICS = ("PSNR", "SSIM")
KINDS = ("views", "results")
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"


@contextmanager
def exclusive_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process holds {path}; retry once it finishes.") from error
        yield


def run_lock(run_root):
    return exclusive_lock(run_root / ".fastgs-sync" / "run.lock")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(path.read_bytes())


def write_index(path, index):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(json_bytes(index))
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def dataset_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError(f"Invalid dataset ID {value!r}. Use letters, digits, hyphens or underscores.")
    return value


def safe_path(value):
    if not isinstance(value, str) or "\\" in value or "\0" in value:
        raise ValueError(f"Invalid relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid relative path: {value!r}")
    return path


def object_archive(object_id, kind):
    if safe_path(object_id).parts != (object_id,) or kind not in KINDS:
        raise ValueError(f"Invalid archive group: {object_id!r}, {kind!r}")
    key = hashlib.sha256(object_id.encode()).hexdigest()
    return f"objects/{key}/{kind}.tar.zst"


def check_index(index, name):
    if index["version"] != 1 or index["dataset_id"] != name:
        raise ValueError(f"Unsupported or mismatched index for {name}")
    for path, entry in index["archives"].items():
        if path != object_archive(entry["object_id"], entry["kind"]):
            raise ValueError(f"Unexpected archive path: {path}")
        for field in ("content_sha256", "sha256"):
            if not HEX_DIGEST.fullmatch(entry[field]):
                raise ValueError(f"Invalid {field} for {path}")
        if type(entry["size_bytes"]) is not int or entry["size_bytes"] <= 0:
            raise ValueError(f"Invalid size for {path}")
    return index


def check_png(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or linked PNG: {path}")
    with path.open("rb") as stream:
        if stream.read(len(PNG_SIGNATURE)) == PNG_SIGNATURE:
            stream.seek(-len(PNG_END), os.SEEK_END)
            if stream.read() == PNG_END:
                return
    raise ValueError(f"Incomplete PNG: {path}")


def collect_views(directory):
    files = {}
    train_count = 0
    for split in ("train", "test"):
        filename = f"global_transforms/transforms_{split}.json"
        manifest_path = directory / filename
        if manifest_path.resolve() != manifest_path:
            raise ValueError(f"Symlink in camera manifest path: {manifest_path}")
        manifest = read_json(manifest_path)
        frames = manifest["frames"]
        if not frames:
            raise ValueError(f"Empty camera manifest: {manifest_path}")
        files[filename] = manifest_path
        for frame in frames:
            image = safe_path(frame["file_path"])
            if not image.suffix:
                image = image.with_suffix(".png")
            if image.parts[:2] != ("images", split) or image.suffix != ".png":
                raise ValueError(f"Unexpected image path in {manifest_path}: {image}")
            source = directory / image
            check_png(source)
            files[image.as_posix()] = source
        if split == "train":
            train_count = len(frames)

    metadata_path = directory / "metadata.json"
    if metadata_path.is_file():
        if metadata_path.is_symlink():
            raise ValueError(f"Symlink in scene metadata path: {metadata_path}")
        metadata = read_json(metadata_path)
        metadata.pop("glb_path", None)
        files["metadata.json"] = json_bytes(metadata)
    return files, train_count


def finite_score(value):
    return type(value) in (int, float) and math.isfinite(value)


def complete_scores(record, metrics, provenance, test_hash):
    if record.get("status") not in (None, "complete"):
        return False
    if record.get("evaluation_status") not in (None, "complete"):
        return False
    if provenance.get("test_data_sha256", test_hash) != test_hash:
        return False
    averages = metrics.get("averages", {})
    per_view = metrics.get("per_view", {})
    return (
        all(finite_score(averages.get(metric)) for metric in METRICS)
        and abs(averages["PSNR"]) >= 1e-6
        and bool(per_view)
        and all(all(finite_score(scores.get(metric)) for metric in METRICS)
                for scores in per_view.values())
    )


def valid_indices(indices, count):
    return bool(indices) and all(type(index) is int and 0 <= index < count for index in indices)


def export_face_scores(result, names, face_hash):
    """Keep supplementary cube-face scores that match the current face views."""
    metrics = result.get("face_metrics", {})
    provenance = result.get("face_metrics_provenance", {})
    kept = [name for name in names
            if face_hash is not None and isinstance(provenance.get(name), dict)
            and provenance[name].get("face_data_sha256") == face_hash
            and complete_scores({}, metrics.get(name, {}), {}, None)]
    return ({name: metrics[name] for name in kept}, {name: provenance[name] for name in kept})


def export_result(result, object_id, experiment_id, train_count, test_hash, face_hash=None):
    if (result.get("object_id"), result.get("experiment_id")) != (object_id, experiment_id):
        raise ValueError("Result IDs differ from their directory names")
    metrics = result.get("metrics", {})
    if "averages" in metrics and "per_view" in metrics:
        metrics = {"base": metrics}
    provenance = result.get("metrics_provenance", {})
    records = result.get("reconstructions", {})
    base = records.get("base", {"train_lattice_indices": result.get("train_lattice_indices")})
    context = base.get("train_lattice_indices")
    if not valid_indices(context, train_count) or not complete_scores(
        base, metrics.get("base", {}), provenance.get("base", {}), test_hash
    ):
        return None

    exported = {"base": base}
    scored = {"base": metrics["base"]}
    for name, record in records.items():
        if name == "base":
            continue
        index = record.get("candidate_lattice_index")
        if index is not None and not valid_indices([index], train_count):
            continue
        if record.get("status") == "redundant":
            exported[name] = record
            if complete_scores({}, metrics.get(name, {}), provenance.get(name, {}), test_hash):
                scored[name] = metrics[name]
            continue
        if not complete_scores(record, metrics.get(name, {}), provenance.get(name, {}), test_hash):
            continue
        if index is None:
            indices = record.get("train_lattice_indices")
            if not valid_indices(indices, train_count) or len(set(indices) - set(context)) != 1:
                continue
        exported[name] = {**record, "status": "complete"}
        scored[name] = metrics[name]

    exported_result = {
        "object_id": object_id,
        "experiment_id": experiment_id,
        "dataset_path": f"views/{object_id}",
        "reconstructions": {
            name: {key: value for key, value in record.items()
                   if key not in ("reconstruction_path", "checkpoint_path")}
            for name, record in exported.items()
        },
        "metrics": scored,
        "metrics_provenance": {name: provenance[name] for name in scored if name in provenance},
        "metrics_iterations": {
            name: iteration for name, iteration in result.get("metrics_iterations", {}).items() if name in scored
        },
    }
    face_metrics, face_provenance = export_face_scores(result, scored, face_hash)
    if face_metrics:
        exported_result.update(face_metrics=face_metrics, face_metrics_provenance=face_provenance)
        # Recompute from the exported scores, so the 14-view averages always match them.
        update_combined(exported_result)
    return exported_result


def collect_results(directory, object_id, train_count, test_hash, experiment_ids=None, face_hash=None):
    files = {}
    for path in sorted(directory.glob("*/results.json")):
        if experiment_ids is not None and path.parent.name not in experiment_ids:
            continue
        try:
            if path.resolve() != path:
                raise ValueError("Symlink in result path")
            result = export_result(read_json(path), object_id, path.parent.name, train_count, test_hash,
                                   face_hash)
            if result is not None:
                files[f"{path.parent.name}/results.json"] = json_bytes(result)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
    return files


def pack(files, target):
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        output = Path(directory) / target.name
        with output.open("wb") as stream, subprocess.Popen(
            ["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=stream
        ) as compressor:
            with compressor.stdin, tarfile.open(fileobj=compressor.stdin, mode="w|") as archive:
                for name, source in sorted(files.items()):
                    member = tarfile.TarInfo(name)
                    if isinstance(source, Path):
                        member.size = source.stat().st_size
                        with source.open("rb") as data:
                            archive.addfile(member, data)
                    else:
                        member.size = len(source)
                        archive.addfile(member, io.BytesIO(source))
            if compressor.wait():
                raise RuntimeError(f"zstd failed to create {target.name}")
        output.replace(target)


def payload_path(staging_dir, entry):
    return staging_dir / "archives" / f"{entry['content_sha256']}.tar.zst"


def stage_archive(staging_dir, kind, object_id, files, previous):
    prefix = f"{kind}/{object_id}"
    files = {f"{prefix}/{name}": source for name, source in files.items()}
    content = {name: sha256(source) if isinstance(source, Path) else hashlib.sha256(source).hexdigest()
               for name, source in files.items()}
    entry = {"object_id": object_id, "kind": kind,
             "content_sha256": hashlib.sha256(json_bytes(content)).hexdigest()}
    target = payload_path(staging_dir, entry)
    if (previous and previous["content_sha256"] == entry["content_sha256"]
            and target.is_file() and sha256(target) == previous["sha256"]):
        return previous
    pack(files, target)
    return {**entry, "sha256": sha256(target), "size_bytes": target.stat().st_size}


def stage(args):
    from evaluate_metrics import evaluation_fingerprint
    from face_views import face_fingerprint, faces_complete

    index_path = args.staging_dir / "index.json"
    with run_lock(args.run_root), exclusive_lock(args.staging_dir / "stage.lock"):
        previous = (check_index(read_json(index_path), args.dataset_id)["archives"]
                    if index_path.exists() else {})
        manifest_path = args.run_root / "run_manifest.json"
        assignments = read_json(manifest_path).get("experiments_by_object") if manifest_path.is_file() else None
        (args.staging_dir / "archives").mkdir(exist_ok=True)
        archives = {}
        for directory in sorted(args.views_root.iterdir()) if args.views_root.is_dir() else ():
            if directory.is_symlink() or not directory.is_dir():
                continue
            object_id = directory.name
            if assignments is not None and object_id not in assignments:
                continue
            try:
                view_files, train_count = collect_views(directory)
                test_hash = evaluation_fingerprint(directory)
                face_hash = face_fingerprint(directory) if faces_complete(directory) else None
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                print(f"Skipping views for {object_id}: {error}", file=sys.stderr)
                continue
            experiment_ids = assignments[object_id] if assignments is not None else None
            result_files = collect_results(
                args.results_root / object_id, object_id, train_count, test_hash, experiment_ids, face_hash
            )
            for kind, files in (("views", view_files), ("results", result_files)):
                if files:
                    key = object_archive(object_id, kind)
                    archives[key] = stage_archive(args.staging_dir, kind, object_id, files, previous.get(key))

        if not archives:
            print(f"GPU job {args.job_id}: no complete views to stage in {args.views_root}")
            return False
        index = {"version": 1, "dataset_id": args.dataset_id, "gpu_job_id": args.job_id, "archives": archives}
        write_index(index_path, index)
        active = {payload_path(args.staging_dir, entry) for entry in archives.values()}
        for old in (args.staging_dir / "archives").glob("*.tar.zst"):
            if old not in active:
                old.unlink()
        changed = sum(previous.get(path) != entry for path, entry in archives.items())
        print(f"GPU job {args.job_id}: staged {len(archives)} archives ({changed} changed) in {args.staging_dir}")
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("stage", "sync", "publish", "pull"):
        sub = commands.add_parser(command)
        if command in ("stage", "sync"):
            for root in ("run", "views", "results"):
                sub.add_argument(f"--{root}-root", required=True, type=Path)
            sub.add_argument("--job-id", required=True)
        if command in ("stage", "sync", "publish"):
            sub.add_argument("--staging-dir", required=True, type=Path)
        if command != "stage":
            sub.add_argument("--repo", required=True, help="Private dataset repository (ORG/NAME)")
        if command == "pull":
            sub.add_argument("--destination", type=Path, required=True)
            sub.add_argument("--revision", default="main")
        if command != "publish":
            sub.add_argument("--dataset-id", required=True)
    args = parser.parse_args(argv)
    try:
        for field, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, field, value.expanduser().resolve())
        if args.command != "publish":
            dataset_id(args.dataset_id)
        if args.command in ("stage", "sync"):
            if not stage(args) or args.command == "stage":
                return 0
        from sync_reconstruction_hub import publish, pull

        if args.command == "pull":
            pull(args.repo, args.dataset_id, args.revision, args.destination)
        else:
            publish(args.repo, args.staging_dir)
    except Exception as error:
        print(f"FastGS sync failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
