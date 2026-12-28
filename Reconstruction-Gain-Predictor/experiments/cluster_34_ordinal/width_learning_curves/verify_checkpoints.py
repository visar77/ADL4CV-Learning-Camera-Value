"""Replay the saved full-size models and check matched parameter counts."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import torch

from experiments.regressor.scoring import normalize_matrix
from ordinal_models import build_classifier
from run_study import HERE, OBJECTIVES, WIDTHS


def verify(results, inputs):
    torch.set_num_threads(1)
    rows, matrices, _, _, _, _ = torch.load(inputs, weights_only=True)
    splits = json.loads((results / "splits.json").read_text())
    checkpoints = checked = 0
    parameter_counts = {}
    for stem, specs in splits.items():
        spec = next(s for s in specs if s["size"] == "full")
        folder = results / "folds" / stem
        with gzip.open(folder / "predictions.csv.gz", "rt", newline="") as stream:
            full = [r for r in csv.DictReader(stream) if r["size"] == "full"]
        for width in WIDTHS:
            normalization = []
            for objective in OBJECTIVES:
                saved = torch.load(folder / f"{objective}_{width}.pt", weights_only=True)
                config = saved["config"]
                head = build_classifier(config, saved["initial"], objective).eval()
                head.load_state_dict(saved["model"])
                parameter_count = sum(param.numel() for param in head.parameters() if param.requires_grad)
                if (parameter_count != parameter_counts.setdefault(width, parameter_count)
                        or config["head_hidden_dim"] != width):
                    raise ValueError(f"Unmatched width or parameter count for {stem}, {objective}.")
                normalization.append(torch.cat((config["input_mean"], config["input_std"], saved["initial"])))
                predicted = [r for r in full if r["width"] == str(width) and r["loss"] == objective]
                ids = [int(r["action"]) for r in predicted]
                if ids != spec["test"]:
                    raise ValueError(f"Test indices differ for {stem}, {objective}, {width}.")
                recorded = torch.tensor([[float(r[f"p{i}"]) for i in range(11)] for r in predicted])
                with torch.no_grad():
                    raw = normalize_matrix(matrices["lvsm_pose"][ids], config)
                    replay = head(raw).softmax(1)
                torch.testing.assert_close(replay, recorded, rtol=0, atol=0)
                checkpoints += 1
                checked += len(recorded)
            torch.testing.assert_close(*normalization, rtol=0, atol=0)
    audit = {"checkpoints_replayed": checkpoints, "probability_vectors_replayed": checked,
             "trainable_parameters_by_width": parameter_counts, "corpus_actions": len(rows)}
    (results / "checkpoint_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--verified-inputs", type=Path, required=True)
    args = parser.parse_args()
    verify(args.results, args.verified_inputs)
