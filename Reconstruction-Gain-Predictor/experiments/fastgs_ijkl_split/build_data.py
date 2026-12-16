"""Build the all-sweep manifests (8-corner and 14-view PSNR) and the fixed cohort split.

Split rule (standing from 2026-12-16): validation = cohorts I and J, test = cohorts K and L,
train = every other sweep. Inputs are the Hub downloads under data/fastgs-all/hf/<sweep>/current.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dataset import build_manifest

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / "data/fastgs-all/hf"
OUTPUT = ROOT / "data/fastgs-ijkl"
SWEEPS = ("fastgs-100", "fastgs-20-original-80-new", *(f"fastgs-new100-{c}-{d}" for c, d in (
    ("a", "20261205"), ("b", "20261205"), ("c", "20261206"), ("d", "20261206"), ("e", "20261207"),
    ("f", "20261207"), ("g", "20261208"), ("h", "20261208"), ("i", "20261212"), ("j", "20261212"),
    ("k", "20261212"), ("l", "20261212"))))
VALIDATION = ("fastgs-new100-i-20261212", "fastgs-new100-j-20261212")
TEST = ("fastgs-new100-k-20261212", "fastgs-new100-l-20261212")
LABELS = {"corner8": "metrics", "view14": "metrics_14view"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    parts = args.output / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    sweep_of, audit = {}, {}
    for label, key in LABELS.items():
        lines = []
        for sweep in SWEEPS:
            root = HUB / sweep / "current"
            part = parts / f"{sweep}-{label}.jsonl"
            # Parts live one level below the combined manifest: rebase their relative paths once.
            samples = build_manifest(root / "results", root / "views", args.output / f".{sweep}-{label}.jsonl", key)
            source = (args.output / f".{sweep}-{label}.jsonl")
            lines.extend(source.read_text().splitlines())
            source.replace(part)
            source.with_suffix(".audit.json").replace(part.with_suffix(".audit.json"))
            for s in samples:
                if sweep_of.setdefault(s.scene_id, sweep) != sweep:
                    raise ValueError(f"{s.scene_id} occurs in {sweep_of[s.scene_id]} and {sweep}")
            audit.setdefault(sweep, {})[label] = len(samples)
            print(f"{label} {sweep}: {len(samples)} records", flush=True)
        (args.output / f"{label}.jsonl").write_text("\n".join(lines) + "\n")
    split = {"rule": "validation = cohorts I, J; test = cohorts K, L; train = all other sweeps",
             "validation_sweeps": VALIDATION, "test_sweeps": TEST, "sweep_by_object": dict(sorted(sweep_of.items()))}
    (args.output / "split.json").write_text(json.dumps(split, indent=1, ensure_ascii=False) + "\n")
    (args.output / "records.json").write_text(json.dumps(audit, indent=1) + "\n")


if __name__ == "__main__":
    main()
