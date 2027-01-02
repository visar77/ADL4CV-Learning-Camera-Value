"""The 14-view manifest and the cohort split -> view14.jsonl, split.json, view-gains.pt in the benchmark folder.

Split rule: validation = cohorts I and J, test = cohorts K and L, training = every other sweep (A-H, M-Q and the first two).
Every sweep must hold 100 objects with three contexts of ten candidates. Does not replace existing files.

  python -m baselines.build_data                                   workstation, from the Hub downloads of cluster/pull_sweeps.sh
  python -m baselines.build_data --scratch /scratch/vc15/$USER     cluster, from the run folders, or the hub/ folder next to the benchmark if downloaded
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import torch

from baselines.data import DATA, ROOT
from dataset import build_manifest
from src.data.records import context_key, sample_key
from src.data.splits import load_actions
from src.utils.file_io import atomic_save
from src.utils.geometry import to_opencv

HUB = ROOT / "data/fastgs-all/hf"
VALIDATION = ("fastgs-new100-i-20261212", "fastgs-new100-j-20261212")
TEST = ("fastgs-new100-k-20261212", "fastgs-new100-l-20261212")
SWEEPS = ("fastgs-100", "fastgs-20-original-80-new", *(f"fastgs-new100-{c}-{d}" for c, d in (
    ("a", "20261205"), ("b", "20261205"), ("c", "20261206"), ("d", "20261206"), ("e", "20261207"),
    ("f", "20261207"), ("g", "20261208"), ("h", "20261208"), ("i", "20261212"), ("j", "20261212"),
    ("k", "20261212"), ("l", "20261212"), ("m", "20261230"), ("n", "20261230"), ("o", "20261230"),
    ("p", "20261230"), ("q", "20261230"))))
RUN_FOLDERS = {"fastgs-100": "fastgs-100-objects"}  # where the run folder has another name than the Hub folder
OBJECTS, CONTEXTS, CANDIDATES = 100, 3, 10
CORNERS, FACES = 8, 6
CAMERAS = 100


def complete(folder):
    """The folder has results and images of all objects, with the 14-view scores. In threads, since network storage is slow."""
    if not (folder / "results").is_dir() or not (folder / "views").is_dir():
        return False

    def scored(name):
        """Experiments of an object with 14-view scores, or None without all its images (the scratch cleanup removes files)."""
        views = folder / "views" / name
        if not (views / "global_transforms/transforms_train.json").is_file() or not (views / "images/train").is_dir():
            return None
        if sum(n.endswith(".png") for n in os.listdir(views / "images/train")) < CAMERAS:
            return None
        return sum('"metrics_14view"' in p.read_text() for p in (folder / "results" / name).glob("*/results.json"))

    names = [p.name for p in (folder / "results").iterdir() if any(p.glob("*/results.json"))]
    with ThreadPoolExecutor(16) as pool:
        found = list(pool.map(scored, names))
    return len(names) >= OBJECTS and None not in found and sum(found) >= OBJECTS * CONTEXTS


def source_folders(scratch=None):
    """{sweep: folder with results/ and views/}"""
    found, missing = {}, []
    for sweep in SWEEPS:
        places = ([DATA.parent / "hub" / sweep / "current", scratch / RUN_FOLDERS.get(sweep, sweep)] if scratch
                  else [HUB / sweep / "current"])
        folder = next((p for p in places if complete(p)), None)
        print(f"{sweep}: {folder or 'missing or incomplete'}", flush=True)
        if folder is None:
            missing.append(sweep)
        else:
            found[sweep] = folder
    if missing:
        pull = f"PULL_ROOT={DATA.parent / 'hub'} " if scratch else ""
        raise SystemExit(f"Missing or incomplete (100 objects, 14-view scores): {' '.join(missing)}\n"
                         f"Download them: {pull}bash cluster/pull_sweeps.sh {' '.join(missing)}")
    return found


def single_gains(samples, folder):
    """[samples, 14] gain on every test view: the cube corners, then the cube faces."""
    out, results, path = torch.empty(len(samples), CORNERS + FACES), None, None
    for i, s in enumerate(samples):
        source = Path(s.source_results)
        source = source if source.is_absolute() else folder / source
        if source != path:
            path, results = source, json.loads(source.read_text())
        rows = []
        for key in (s.candidate_id, "base"):
            row = []
            for block, views in (("metrics", CORNERS), ("face_metrics", FACES)):
                scores = results[block]
                scores = (scores if block == "metrics" and key == "base" and "per_view" in scores else scores[key])["per_view"]
                if sorted(scores) != [f"{k:05d}" for k in range(views)]:
                    raise ValueError(f"Unexpected test views in {source}")
                row += [scores[f"{k:05d}"]["PSNR"] for k in range(views)]
            rows.append(torch.tensor(row, dtype=torch.float64))
        out[i] = (rows[0] - rows[1]).float()
    return out


def test_cameras(folders):
    """[14, 4, 4] OpenCV cameras of the test views in the order of single_gains. They are the same for every object."""
    sys.path.append(str(ROOT.parent / "ObjaverseRenderer"))
    import face_views
    first = None
    for folder in folders:
        for path in sorted((folder / "views").glob("*/global_transforms/transforms_test.json")):
            manifest = json.loads(path.read_text())
            corners = torch.tensor([f["transform_matrix"] for f in manifest["frames"]], dtype=torch.float32)
            if first is None:
                first = torch.cat((corners, torch.tensor(face_views.planned_cameras(manifest)["faces"], dtype=torch.float32)))
            if corners.shape != (CORNERS, 4, 4) or not torch.allclose(corners, first[:CORNERS], atol=1e-5):
                raise ValueError(f"{path} has other test cameras.")
    return to_opencv(first, "blender")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--scratch", type=Path, help="Cluster scratch folder that holds the run folders")
    parser.add_argument("--check", action="store_true", help="Only check that every sweep is complete")
    args = parser.parse_args()
    folders = source_folders(args.scratch)
    print(f"{len(folders)} complete sweeps", flush=True)
    if args.check:
        return
    manifest, split_path, gains_path = (args.output / n for n in ("view14.jsonl", "split.json", "view-gains.pt"))
    if gains_path.exists():
        raise SystemExit(f"{args.output} already holds a benchmark.")
    args.output.mkdir(parents=True, exist_ok=True)
    sweep_of, lines = {}, []
    for sweep, folder in folders.items():
        part = args.output / f".{sweep}.jsonl"  # beside the final manifest, so its relative paths stay valid
        samples = build_manifest(folder / "results", folder / "views", part, "metrics_14view")
        contexts = defaultdict(set)
        for s in samples:
            if sweep_of.setdefault(s.scene_id, sweep) != sweep:
                raise ValueError(f"{s.scene_id} occurs in {sweep_of[s.scene_id]} and {sweep}.")
            if s.label_kind != "redundancy_control":
                contexts[context_key(s)].add(s.candidate_pose)
        short = sum(len(c) < CANDIDATES for c in contexts.values())
        if len(contexts) < OBJECTS * CONTEXTS or short:
            print(f"WARNING {sweep}: {len(contexts)} contexts, {short} with fewer than {CANDIDATES} candidates", flush=True)
        lines.extend(part.read_text().splitlines())
        for leftover in args.output.glob(f".{sweep}.*"):
            leftover.unlink()
        print(f"{sweep}: {len(samples)} records from {folder}", flush=True)
    manifest.write_text("\n".join(lines) + "\n")
    split_path.write_text(json.dumps({"rule": "validation = cohorts I, J; test = cohorts K, L; train = all other sweeps",
                                      "validation_sweeps": VALIDATION, "test_sweeps": TEST,
                                      "sweep_by_object": dict(sorted(sweep_of.items()))}, indent=1, ensure_ascii=False) + "\n")
    samples = load_actions(manifest)
    single = single_gains(samples, args.output)
    labels = torch.tensor([s.candidate_psnr - s.base_psnr for s in samples])
    if (single.mean(1) - labels).abs().max() > 1e-3:
        raise ValueError("The gains on the single views do not average to the labels.")
    atomic_save(dict(identity=[sample_key(s) for s in samples], gains=single, cameras=test_cameras(folders.values())),
                gains_path)
    print(f"{len(sweep_of)} objects, {len(samples)} reconstructed candidates in {args.output}")


if __name__ == "__main__":
    main()
