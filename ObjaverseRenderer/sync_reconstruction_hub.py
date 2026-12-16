"""Publish staged FastGS archives and restore a pinned dataset revision."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

try:
    from httpx import TransportError
    NETWORK_ERRORS = (TransportError,)
except ImportError:
    from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout as RequestsTimeout
    NETWORK_ERRORS = (RequestsConnectionError, RequestsTimeout)

from sync_reconstruction import (
    KINDS,
    check_index,
    dataset_id,
    exclusive_lock,
    json_bytes,
    payload_path,
    read_json,
    safe_path,
    sha256,
)


def hub_index(api, repo, prefix, revision, *, missing_ok=False):
    try:
        path = api.hf_hub_download(repo, f"{prefix}/index.json", repo_type="dataset", revision=revision)
    except EntryNotFoundError as error:
        if missing_ok and getattr(getattr(error, "response", None), "status_code", None) == 404:
            return {"archives": {}}
        raise
    return check_index(read_json(Path(path)), prefix.rsplit("/", 1)[-1])


def publish(repo, staging_dir):
    api = HfApi()
    with exclusive_lock(staging_dir / "stage.lock"):
        index_path = staging_dir / "index.json"
        index = read_json(index_path)
        prefix = f"runs/{dataset_id(index['dataset_id'])}"
        archives = check_index(index, index["dataset_id"])["archives"]
        original = None
        for attempt in range(3):
            try:
                info = api.repo_info(repo, repo_type="dataset", revision="main")
                if not info.private:
                    raise ValueError(f"Create {repo} as a private Hugging Face dataset before uploading.")
                remote = hub_index(api, repo, prefix, info.sha, missing_ok=True)["archives"]
                candidate = {}
                for path, entry in archives.items():
                    existing = remote.get(path, {})
                    candidate[path] = existing if existing.get("content_sha256") == entry["content_sha256"] else entry
                if candidate == remote:
                    print(f"GPU job {index['gpu_job_id']}: up to date at {repo}@{info.sha}")
                    return
                if original is not None and remote != original:
                    raise RuntimeError(f"{prefix} changed during upload; inspect the latest revision before retrying.")
                original = remote
                changed = {path: entry for path, entry in candidate.items() if remote.get(path) != entry}
                operations = []
                for path, entry in changed.items():
                    local = payload_path(staging_dir, entry)
                    verify_archive(local, entry)
                    operations.append(CommitOperationAdd(f"{prefix}/{path}", local))
                operations.append(CommitOperationAdd(f"{prefix}/index.json", json_bytes({**index, "archives": candidate})))
                commit = api.create_commit(
                    repo, operations=operations, repo_type="dataset", revision="main", parent_commit=info.sha,
                    commit_message=f"Sync {index['dataset_id']} after GPU job {index['gpu_job_id']}",
                )
                total_bytes = sum(entry["size_bytes"] for entry in changed.values())
                print(f"GPU job {index['gpu_job_id']}: published {len(changed)} archives "
                      f"({total_bytes} bytes submitted) at {repo}@{commit.oid}")
                return
            except (HfHubHTTPError, LocalEntryNotFoundError, TimeoutError, ConnectionError, *NETWORK_ERRORS) as error:
                if isinstance(error, HfHubHTTPError) and not isinstance(error, LocalEntryNotFoundError):
                    status = getattr(error.response, "status_code", None)
                    if status not in (408, 409, 412, 429) and not (status is not None and 500 <= status < 600):
                        raise
                if attempt == 2:
                    raise
                print(f"Upload attempt {attempt + 1} failed. Retrying in {2 ** (attempt + 1)} seconds.", flush=True)
                time.sleep(2 ** (attempt + 1))


def verify_archive(path, entry):
    if path.stat().st_size != entry["size_bytes"] or sha256(path) != entry["sha256"]:
        raise ValueError(f"Archive checksum mismatch: {path}")


def extract_archive(path, destination, entry):
    group = (entry["kind"], entry["object_id"])
    # Hub downloads can be symlinks into the cache blob directory.
    with path.open("rb") as compressed, subprocess.Popen(
        ["zstd", "-q", "-d", "-c"], stdin=compressed, stdout=subprocess.PIPE
    ) as unpacker:
        with unpacker.stdout, tarfile.open(fileobj=unpacker.stdout, mode="r|") as archive:
            for member in archive:
                name = safe_path(member.name)
                if not member.isfile() or name.parts[:2] != group or len(name.parts) < 3:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o444)
            # Tar can stop at its end marker while zstd still has padded bytes to write.
            while unpacker.stdout.read(64 * 1024):
                pass
        if unpacker.wait():
            raise RuntimeError(f"zstd failed to extract {path}")
    if not (destination / Path(*group)).is_dir():
        raise ValueError(f"Empty archive: {path}")


def pull(repo, name, revision, destination):
    api = HfApi()
    prefix = f"runs/{name}"
    commit = api.repo_info(repo, repo_type="dataset", revision=revision).sha
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Invalid Hub revision: {commit}")
    current = destination / "current"
    revisions = destination / "revisions"
    snapshot = revisions / commit
    with exclusive_lock(destination / ".pull.lock"):
        revisions.mkdir(exist_ok=True)
        previous_path = None
        previous = {}
        if current.is_symlink():
            previous_path = current.resolve()
            if previous_path.parent != revisions or not re.fullmatch(r"[0-9a-f]{40}", previous_path.name):
                raise ValueError(f"{current} must point to a revision in {revisions}")
            previous = check_index(read_json(previous_path / "index.json"), name)["archives"]
        elif current.exists():
            raise ValueError(f"{current} exists and is managed by another process or user")

        if not snapshot.is_dir():
            index = hub_index(api, repo, prefix, commit)
            with tempfile.TemporaryDirectory(dir=revisions) as directory:
                pending = Path(directory) / "snapshot"
                for kind in KINDS:
                    (pending / kind).mkdir(parents=True)
                for remote, entry in index["archives"].items():
                    group = Path(entry["kind"]) / entry["object_id"]
                    if previous_path is not None and previous.get(remote) == entry and (previous_path / group).is_dir():
                        shutil.copytree(previous_path / group, pending / group, copy_function=os.link)
                        continue
                    archive = Path(api.hf_hub_download(
                        repo, f"{prefix}/{remote}", repo_type="dataset", revision=commit,
                    ))
                    verify_archive(archive, entry)
                    extract_archive(archive, pending, entry)
                (pending / "index.json").write_bytes(json_bytes(index))
                pending.replace(snapshot)
        else:
            check_index(read_json(snapshot / "index.json"), name)

        with tempfile.TemporaryDirectory(dir=destination) as directory:
            link = Path(directory) / "link"
            link.symlink_to(snapshot.relative_to(destination), target_is_directory=True)
            link.replace(current)
    print(f"Restored {repo}@{commit} to {current}")
