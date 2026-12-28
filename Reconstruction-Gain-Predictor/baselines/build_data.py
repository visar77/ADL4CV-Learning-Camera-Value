"""Workstation step: the 14-view manifest and the cohort split -> view14.jsonl, split.json.

Split rule: validation = cohorts I and J, test = cohorts K and L, training = every other sweep.
Reads the Hub downloads under data/fastgs-all/hf/<sweep>/current. Does not replace existing files.
"""
import argparse
import json
from pathlib import Path

from baselines.data import DATA, ROOT
from dataset import build_manifest

HUB = ROOT / "data/fastgs-all/hf"
SWEEPS = ("fastgs-100", "fastgs-20-original-80-new", *(f"fastgs-new100-{c}-{d}" for c, d in (
    ("a", "20261205"), ("b", "20261205"), ("c", "20261206"), ("d", "20261206"), ("e", "20261207"),
    ("f", "20261207"), ("g", "20261208"), ("h", "20261208"), ("i", "20261212"), ("j", "20261212"),
    ("k", "20261212"), ("l", "20261212"))))
VALIDATION = ("fastgs-new100-i-20261212", "fastgs-new100-j-20261212")
TEST = ("fastgs-new100-k-20261212", "fastgs-new100-l-20261212")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    manifest, split_path = args.output / "view14.jsonl", args.output / "split.json"
    if manifest.exists() or split_path.exists():
        raise SystemExit(f"{args.output} already holds a benchmark.")
    args.output.mkdir(parents=True, exist_ok=True)
    sweep_of, lines = {}, []
    for sweep in SWEEPS:
        part = args.output / f".{sweep}.jsonl"  # beside the final manifest, so its relative paths stay valid
        samples = build_manifest(HUB / sweep / "current/results", HUB / sweep / "current/views", part, "metrics_14view")
        for s in samples:
            if sweep_of.setdefault(s.scene_id, sweep) != sweep:
                raise ValueError(f"{s.scene_id} occurs in {sweep_of[s.scene_id]} and {sweep}.")
        lines.extend(part.read_text().splitlines())
        for leftover in args.output.glob(f".{sweep}.*"):
            leftover.unlink()
        print(f"{sweep}: {len(samples)} records", flush=True)
    manifest.write_text("\n".join(lines) + "\n")
    split_path.write_text(json.dumps({"rule": "validation = cohorts I, J; test = cohorts K, L; train = all other sweeps",
                                      "validation_sweeps": VALIDATION, "test_sweeps": TEST,
                                      "sweep_by_object": dict(sorted(sweep_of.items()))}, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
