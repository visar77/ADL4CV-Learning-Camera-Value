"""Select new disjoint FastGS object cohorts with the production screening.

Reproduces the procedure that built cohorts A-L:

1. Build the eligible pool from the pinned Objaverse++ annotations and the
   G-buffer Objaverse index-to-Objaverse mapping (both SHA-256 checked).
2. Remove every asset already in a prior roster (source ID or Objaverse UID).
3. Shuffle the remaining source IDs with the seed.
4. Walk the shuffled order and screen each candidate on Objaverse metadata
   (name, animation count, face count) and on the remote GLB (size, SHA-256,
   self-contained buffers/images, no animations) without downloading it:
   size and hash come from the Hub's LFS HEAD headers, and the GLB header and
   JSON chunk are read with HTTP range requests.
5. Reject names and hashes that repeat a prior roster or an earlier pick.
6. Split the accepted sequence into consecutive per-cohort ranges and write one
   roster per cohort, optionally with its named sweep config.

Example, for two new 100-object cohorts M and N:

    python select_cohort.py --cohorts m n --seed 20261214 --write-sweeps
"""

import argparse
import gzip
import hashlib
import json
import random
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from download_gbuffer_objaverse import (
    GLB_BASE_URL,
    MAPPING_URL,
    METADATA_BASE_URL,
    safe_object_name,
)

ROOT = Path(__file__).resolve().parent
ANNOTATION_URL = (
    "https://huggingface.co/datasets/cindyxl/ObjaversePlusPlus/resolve/main/"
    "annotated_800k.json"
)
ANNOTATION_SHA256 = "c166c93556d3b42550c048942a80d686153692196b9ea37261ed2c4c70a86669"
MAPPING_SHA256 = "8367944b32bba1e1971036701b04299a84bf705a3cb7045f06ee5d56a73a4c73"
SCREENING = {
    "required_score": 3,
    "accepted_styles": ["realistic", "cartoon", "stylized"],
    "excluded_annotations": [
        "is_multi_object",
        "is_scene",
        "is_transparent",
        "is_single_color",
    ],
    "face_count_range": [120, 350000],
    "max_glb_size_bytes": 30_000_000,
    "animations_allowed": False,
    "self_contained_glb": True,
}
# Files in objects/ that are dataset indexes, not rosters of selected assets.
NON_ROSTER_FILES = {"gobjaverse_280k.json"}
USER_AGENT = {"User-Agent": "ObjaverseRenderer downloader"}
MAX_JSON_CHUNK_BYTES = 16_000_000


# --------------------------------------------------------------------------
# Pinned inputs


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, destination, retries=4):
    destination = Path(destination)
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers=USER_AGENT), timeout=180) as response:
                with partial.open("wb") as file:
                    while chunk := response.read(1 << 20):
                        file.write(chunk)
            partial.replace(destination)
            return destination
        except OSError as error:
            if attempt == retries - 1:
                raise RuntimeError(f"Could not download {url}: {error}") from error
            time.sleep(2 * (attempt + 1))
    return destination


def fetch_pinned(url, destination, expected_sha256):
    path = fetch(url, destination)
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(
            f"{path} has SHA-256 {actual}, expected the pinned {expected_sha256}. "
            "Delete it to redownload, or update the pin deliberately."
        )
    return path


# --------------------------------------------------------------------------
# Eligible pool and prior rosters


def is_eligible(annotation, screening=SCREENING):
    return (
        annotation.get("score") == screening["required_score"]
        and annotation.get("style") in screening["accepted_styles"]
        and all(annotation.get(flag) == "false" for flag in screening["excluded_annotations"])
    )


def build_pool(annotations, mapping, screening=SCREENING):
    """Map eligible source IDs to (mapped_path, uid, annotation)."""
    by_uid = {record["UID"]: record for record in annotations}
    pool = {}
    for source_id, mapped_path in mapping.items():
        if not isinstance(mapped_path, str):
            continue
        uid = Path(mapped_path).stem
        record = by_uid.get(uid)
        if record is not None and is_eligible(record, screening):
            pool[source_id] = (mapped_path, uid, record)
    return pool


def default_prior_rosters(objects_dir):
    return sorted(
        path
        for path in Path(objects_dir).glob("*.json")
        if path.name not in NON_ROSTER_FILES
    )


def load_priors(roster_paths, mapping):
    """Collect source IDs, UIDs, case-folded names and SHA-256 hashes to exclude."""
    priors = {"source_ids": set(), "uids": set(), "names": set(), "sha256": set()}
    for path in roster_paths:
        roster = json.loads(Path(path).read_text())
        if isinstance(roster, list):  # plain list of source IDs (original 20)
            priors["source_ids"].update(roster)
            continue
        for item in roster["objects"]:
            priors["source_ids"].add(item["source_id"])
            priors["uids"].add(item["uid"])
            priors["names"].add(item["object_id"].casefold())
            priors["sha256"].add(item["sha256"])
    for source_id in priors["source_ids"]:
        mapped_path = mapping.get(source_id)
        if isinstance(mapped_path, str):
            priors["uids"].add(Path(mapped_path).stem)
    return priors


def eligible_candidates(pool, priors, seed):
    candidates = sorted(
        source_id
        for source_id, (_, uid, _) in pool.items()
        if source_id not in priors["source_ids"] and uid not in priors["uids"]
    )
    eligible_count = len(candidates)
    random.Random(seed).shuffle(candidates)
    return candidates, eligible_count


# --------------------------------------------------------------------------
# Remote screening


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_NO_REDIRECT = build_opener(_NoRedirect)


def remote_info(url):
    """Return (size, sha256, cdn_url) from the Hub's LFS headers without the body."""
    request = Request(url, headers=USER_AGENT, method="HEAD")
    try:
        response = _NO_REDIRECT.open(request, timeout=60)
    except HTTPError as error:  # the unfollowed 302 surfaces as an HTTPError
        response = error
    headers = response.headers
    size, etag = headers.get("X-Linked-Size"), headers.get("X-Linked-ETag")
    if size is None or etag is None:
        raise RuntimeError(f"no LFS headers (HTTP {response.status})")
    return int(size), etag.strip('"'), headers.get("Location") or url


def read_range(url, start, stop):
    request = Request(url, headers={**USER_AGENT, "Range": f"bytes={start}-{stop - 1}"})
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise RuntimeError("range request not honoured")
        return response.read()


def glb_problem(url, size, read=read_range):
    """Read only the GLB header and JSON chunk; return None if it passes."""
    head = read(url, 0, 20)
    magic, version, length = struct.unpack_from("<4sII", head, 0)
    if magic != b"glTF" or version != 2:
        return "bad header"
    if length != size:
        return "length mismatch"
    chunk_length, chunk_type = struct.unpack_from("<II", head, 12)
    if chunk_type != 0x4E4F534A:  # "JSON"
        return "first chunk not JSON"
    if chunk_length > MAX_JSON_CHUNK_BYTES:
        return "JSON chunk too large"
    document = json.loads(read(url, 20, 20 + chunk_length))
    if any("uri" in buffer for buffer in document.get("buffers", [])):
        return "external buffer"
    if any("uri" in image for image in document.get("images", [])):
        return "external image"
    if document.get("animations"):
        return "animated GLB"
    return None


def metadata_problem(entry, screening=SCREENING):
    """Return (reason, None) or (None, (object_id, face_count))."""
    if not entry:
        return "no metadata", None
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        return "no name", None
    if entry.get("animationCount") and not screening["animations_allowed"]:
        return "animated", None
    faces = entry.get("faceCount")
    low, high = screening["face_count_range"]
    if not isinstance(faces, int) or not low <= faces <= high:
        return "face count", None
    return None, (safe_object_name(name.strip()), faces)


class RemoteScreen:
    """Screen one candidate against Objaverse metadata and its remote GLB."""

    def __init__(self, pool, metadata_dir, screening=SCREENING):
        self.pool = pool
        self.metadata_dir = Path(metadata_dir)
        self.screening = screening
        self._shards = {}
        self._lock = threading.Lock()

    def metadata(self, shard):
        with self._lock:
            if shard not in self._shards:
                path = fetch(
                    f"{METADATA_BASE_URL}{shard}.json.gz",
                    self.metadata_dir / f"{shard}.json.gz",
                )
                with gzip.open(path) as file:
                    self._shards[shard] = json.load(file)
            return self._shards[shard]

    def __call__(self, source_id):
        mapped_path, uid, _ = self.pool[source_id]
        entry = self.metadata(Path(mapped_path).parts[0]).get(uid)
        reason, info = metadata_problem(entry, self.screening)
        if reason is not None:
            return reason, None
        object_id, faces = info
        try:
            url = GLB_BASE_URL + quote(f"glbs/{mapped_path}", safe="/")
            size, digest, cdn_url = remote_info(url)
            if size > self.screening["max_glb_size_bytes"]:
                return "GLB too large", None
            reason = glb_problem(cdn_url, size)
        except (RuntimeError, OSError, ValueError, struct.error) as error:
            return f"probe: {error}", None
        if reason is not None:
            return reason, None
        return None, {
            "object_id": object_id,
            "face_count": faces,
            "size_bytes": size,
            "sha256": digest,
        }


# --------------------------------------------------------------------------
# Selection


def select_assets(candidates, pool, priors, target, screen, workers=8, batch_size=64, log=print):
    """Accept `target` candidates in shuffled order; return (accepted, rejected).

    `screen(source_id)` returns (reason, None) or (None, info) with object_id,
    face_count, size_bytes and sha256. Duplicate checks run serially in
    candidate order, so the result does not depend on thread timing.
    """
    accepted, rejected = [], {}
    names, hashes = set(priors["names"]), set(priors["sha256"])
    with ThreadPoolExecutor(workers) as executor:
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start:start + batch_size]
            for source_id, (reason, info) in zip(batch, executor.map(screen, batch)):
                if len(accepted) == target:
                    break
                if reason is None and info["object_id"].casefold() in names:
                    reason = "duplicate name"
                elif reason is None and info["sha256"] in hashes:
                    reason = "duplicate sha256"
                if reason is not None:
                    rejected[source_id] = reason
                    continue
                mapped_path, uid, annotation = pool[source_id]
                names.add(info["object_id"].casefold())
                hashes.add(info["sha256"])
                accepted.append({
                    "source_id": source_id,
                    "mapped_path": mapped_path,
                    "uid": uid,
                    "object_id": info["object_id"],
                    "score": annotation["score"],
                    "style": annotation["style"],
                    "face_count": info["face_count"],
                    "size_bytes": info["size_bytes"],
                    "sha256": info["sha256"],
                })
            log(
                f"scanned {min(start + batch_size, len(candidates))} "
                f"accepted {len(accepted)} rejected {len(rejected)}"
            )
            if len(accepted) == target:
                break
    return accepted, rejected


def rejection_counts(rejected):
    counts = {}
    for reason in rejected.values():
        key = reason.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def roster_name(cohort, seed, per_cohort):
    return f"objects{per_cohort}_new_{cohort}_{seed}.json"


def sweep_name(cohort, seed, per_cohort):
    return f"fastgs-new{per_cohort}-{cohort}-{seed}"


def build_rosters(cohorts, seed, per_cohort, accepted, eligible_count, prior_names):
    rosters = {}
    for index, cohort in enumerate(cohorts):
        start, stop = index * per_cohort, (index + 1) * per_cohort
        rosters[roster_name(cohort, seed, per_cohort)] = {
            "seed": seed,
            "selection": {
                "cohort": cohort,
                "accepted_asset_range": [start, stop],
                "excluded_prior_manifests": sorted(prior_names),
            },
            "annotation_source": ANNOTATION_URL,
            "annotation_sha256": ANNOTATION_SHA256,
            "mapping_source": MAPPING_URL,
            "mapping_sha256": MAPPING_SHA256,
            "eligible_count": eligible_count,
            "screening": SCREENING,
            "objects": accepted[start:stop],
        }
    return rosters


def sweep_config(cohort, seed, per_cohort, roster_file, experiments_per_object):
    name = sweep_name(cohort, seed, per_cohort)
    return {
        "run_root": f"/scratch/vc15/${{USER}}/{name}",
        "objects_root": "objects",
        "objects_manifest": f"objects/{roster_file}",
        "views_root": "views",
        "experiments_dir": "experiments",
        "experiments_per_object": experiments_per_object,
        "reconstructions_root": "reconstructions",
        "results_root": "results",
        "base_cloud_ply": None,
    }


# --------------------------------------------------------------------------
# CLI


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohorts", nargs="+", required=True,
                        help="Cohort labels in order, e.g. m n.")
    parser.add_argument("--seed", type=int, required=True,
                        help="Shuffle seed; by convention the date as YYYYMMDD.")
    parser.add_argument("--per-cohort", type=int, default=100)
    parser.add_argument("--objects-dir", type=Path, default=ROOT / "objects",
                        help="Directory holding the prior rosters.")
    parser.add_argument("--exclude", nargs="+",
                        help="Prior roster file names in --objects-dir to exclude "
                             "(default: every roster there).")
    parser.add_argument("--output-dir", type=Path,
                        help="Where to write rosters (default: --objects-dir).")
    parser.add_argument("--write-sweeps", action="store_true",
                        help="Also write named sweep configs to --sweeps-dir.")
    parser.add_argument("--sweeps-dir", type=Path, default=ROOT / "sweeps")
    parser.add_argument("--experiments-per-object", type=int, default=3)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path.home() / ".cache" / "objaverse_cohort_selection",
                        help="Cache for the pinned annotation/mapping files and metadata shards.")
    parser.add_argument("--rejections", type=Path,
                        help="Optional JSON file for per-source-ID rejection reasons.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true",
                        help="Select and report, but write nothing.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if len(set(args.cohorts)) != len(args.cohorts):
        raise SystemExit("Cohort labels must be distinct.")
    if args.per_cohort < 1:
        raise SystemExit("--per-cohort must be at least 1.")
    output_dir = args.output_dir or args.objects_dir

    if args.exclude is None:
        prior_paths = default_prior_rosters(args.objects_dir)
    else:
        prior_paths = [args.objects_dir / name for name in args.exclude]
        missing = [str(path) for path in prior_paths if not path.is_file()]
        if missing:
            raise SystemExit("Missing prior rosters: " + ", ".join(missing))

    outputs = [output_dir / roster_name(c, args.seed, args.per_cohort) for c in args.cohorts]
    if args.write_sweeps:
        outputs += [
            args.sweeps_dir / f"{sweep_name(c, args.seed, args.per_cohort)}.json"
            for c in args.cohorts
        ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not args.dry_run:
        raise SystemExit("Refusing to overwrite: " + ", ".join(existing))
    prior_labels = set()
    for path in prior_paths:
        roster = json.loads(path.read_text())
        if isinstance(roster, dict):
            prior_labels.add((roster.get("selection") or {}).get("cohort"))
    reused = sorted(set(args.cohorts) & prior_labels)
    if reused:
        raise SystemExit(f"Cohort labels already used by a prior roster: {reused}")

    print("loading pinned annotation and mapping files", flush=True)
    annotations = json.loads(fetch_pinned(
        ANNOTATION_URL, args.cache_dir / "annotated_800k.json", ANNOTATION_SHA256
    ).read_text())
    mapping = json.loads(fetch_pinned(
        MAPPING_URL, args.cache_dir / "gobjaverse_280k_index_to_objaverse.json", MAPPING_SHA256
    ).read_text())

    pool = build_pool(annotations, mapping)
    del annotations
    priors = load_priors(prior_paths, mapping)
    candidates, eligible_count = eligible_candidates(pool, priors, args.seed)
    print(f"{len(prior_paths)} prior rosters, {eligible_count} eligible assets", flush=True)

    target = args.per_cohort * len(args.cohorts)
    screen = RemoteScreen(pool, args.cache_dir / "metadata")
    accepted, rejected = select_assets(
        candidates, pool, priors, target, screen,
        workers=args.workers, log=lambda line: print(line, flush=True),
    )
    counts = rejection_counts(rejected)
    print("rejections", counts)
    if len(accepted) < target:
        raise SystemExit(f"Only {len(accepted)} of {target} assets passed screening.")

    rosters = build_rosters(
        args.cohorts, args.seed, args.per_cohort, accepted, eligible_count,
        [path.name for path in prior_paths],
    )
    for name, roster in rosters.items():
        total = sum(item["size_bytes"] for item in roster["objects"])
        print(f"{name}: {len(roster['objects'])} objects, {total} bytes")
    if args.dry_run:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, roster in rosters.items():
        (output_dir / name).write_text(json.dumps(roster, indent=2) + "\n")
    if args.write_sweeps:
        args.sweeps_dir.mkdir(parents=True, exist_ok=True)
        for cohort in args.cohorts:
            config = sweep_config(
                cohort, args.seed, args.per_cohort,
                roster_name(cohort, args.seed, args.per_cohort),
                args.experiments_per_object,
            )
            path = args.sweeps_dir / f"{sweep_name(cohort, args.seed, args.per_cohort)}.json"
            path.write_text(json.dumps(config, indent=2) + "\n")
    if args.rejections:
        args.rejections.write_text(
            json.dumps({"counts": counts, "by_source_id": rejected}, indent=1) + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
