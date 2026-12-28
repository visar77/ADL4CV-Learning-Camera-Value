"""Workstation step: fisherrf-scores.jsonl of score.py -> output/fisherrf/scores.pt."""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines.data import DATA, OUTPUT, candidate_cameras, load_benchmark, save_action_scores


def read(path):
    """{(object, experiment): {camera: score}} from the last successful line per context, seconds and render checks."""
    contexts, seconds, checks, failed = {}, [], [], {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        key = row["scene"], row["experiment"]
        if "error" in row:
            failed[key] = row["error"]
            continue
        failed.pop(key, None)
        if "scores" in row:
            contexts[key] = {int(camera): score for camera, score in row["scores"].items()}
            seconds.append(row["seconds"]["total"])
            checks.append(row["base_view_psnr"])
    if failed:
        raise ValueError(f"FisherRF failed on {len(failed)} contexts, first: {next(iter(failed.items()))}")
    return contexts, seconds, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DATA / "fisherrf-scores.jsonl")
    args = parser.parse_args()
    contexts, seconds, checks = read(args.scores)
    samples, indices, _ = load_benchmark()

    def score(rows):
        part = [samples[i] for i in rows]
        return np.array([contexts[s.scene_id, s.experiment_id][c] for s, c in zip(part, candidate_cameras(part))])
    save_action_scores(OUTPUT / "fisherrf/scores.pt", samples, indices, score)
    print(f"{len(contexts)} contexts, median {np.median(seconds):.3f}s each. Render check: median {np.median(checks):.1f} dB, "
          f"minimum {min(checks):.1f} dB")


if __name__ == "__main__":
    main()
