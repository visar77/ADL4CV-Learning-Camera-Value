"""Build one label-agnostic manifest over every sweep's scratch run folder, for feature extraction.

Feature caches are keyed by images and cameras only, so this manifest just has to contain every
scored action of the local Hub-based manifests (experiments/fastgs_ijkl_split/build_data.py);
extra, not yet exported actions are harmless. Results are copied into a snapshot (the flat
single-reconstruction metrics format is wrapped as the Hub export does) and views are symlinked.
"""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from dataset import build_manifest

SWEEPS = ("fastgs-100-objects", "fastgs-20-original-80-new", *(f"fastgs-new100-{c}-{d}" for c, d in (
    ("a", "20261205"), ("b", "20261205"), ("c", "20261206"), ("d", "20261206"), ("e", "20261207"),
    ("f", "20261207"), ("g", "20261208"), ("h", "20261208"), ("i", "20261212"), ("j", "20261212"),
    ("k", "20261212"), ("l", "20261212"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True, help="Directory holding the sweep run folders")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = Path(mkdtemp(prefix="inputs-", dir=args.output))
    views, results = snapshot / "views", snapshot / "results"
    views.mkdir()
    seen = {}
    for sweep in SWEEPS:
        run = args.scratch / sweep
        if not (run / "results").is_dir() or not (run / "views").is_dir():
            raise SystemExit(f"Missing sweep run folder: {run}")
        copied = 0
        for path in sorted((run / "results").glob("*/*/results.json")):
            object_id = path.parent.parent.name
            if not (run / "views" / object_id / "global_transforms/transforms_train.json").is_file():
                continue
            if seen.setdefault(object_id.casefold(), sweep) != sweep:
                raise SystemExit(f"{object_id} occurs in {seen[object_id.casefold()]} and {sweep}")
            result = json.loads(path.read_text())
            metrics = result.get("metrics", {})
            if "averages" in metrics and "per_view" in metrics:
                result["metrics"] = {"base": metrics}
            target = results / object_id / path.parent.name / "results.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result))
            link = views / object_id
            if not link.exists():
                link.symlink_to((run / "views" / object_id).resolve(), target_is_directory=True)
            copied += 1
        print(f"{sweep}: {copied} result files", flush=True)
    samples = build_manifest(results, views, snapshot / "all-psnr.jsonl")
    for name in ("all-psnr.jsonl", "all-psnr.audit.json"):
        link = args.output / f".{name}.tmp"
        link.unlink(missing_ok=True)
        link.symlink_to(Path(snapshot.name) / name)
        link.replace(args.output / name)
    (args.output / "views").unlink(missing_ok=True)
    (args.output / "views").symlink_to(Path(snapshot.name) / "views", target_is_directory=True)
    print(f"{len(samples)} records in {args.output / 'all-psnr.jsonl'}")


if __name__ == "__main__":
    main()
