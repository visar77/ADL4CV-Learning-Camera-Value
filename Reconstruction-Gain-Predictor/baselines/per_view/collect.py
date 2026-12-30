"""Workstation step: predictions of experiments/per_view_gain/train_views.py -> output/per_view/scores.pt."""
import argparse
from pathlib import Path

import torch

from baselines.data import OUTPUT, ROOT, load_benchmark, save_action_scores

ARM = "views_poses"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "experiments/per_view_gain/output/run/scores.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT / "per_view/scores.pt")
    args = parser.parse_args()
    saved = torch.load(args.predictions, weights_only=True)
    samples, indices, _ = load_benchmark()
    if saved["identity"] != [f"{s.scene_id}\x1f{s.experiment_id}\x1f{s.candidate_id}" for s in samples]:
        raise ValueError(f"{args.predictions} belongs to other actions.")

    def score(rows):
        """[seeds, actions]: the mean of the 14 predicted gains."""
        split = next(name for name, part in indices.items() if part is rows)
        place = {row: j for j, row in enumerate(saved["ranked"][split])}
        order = [place[row] for row in rows]
        runs = [v for k, v in sorted(saved["scores"].items()) if k.startswith(f"{split}/{ARM}/")]
        if not runs:
            raise ValueError(f"{args.predictions} has no {ARM} predictions for {split}.")
        return torch.stack([run[order].mean(1) for run in runs])
    save_action_scores(args.output, samples, indices, score)


if __name__ == "__main__":
    main()
