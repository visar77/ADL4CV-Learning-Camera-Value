"""Replay the saved ordinal heads and independently check their training normalization."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import torch

from experiments.regressor.scoring import normalize_matrix
from inputs import prepare
from ordinal_models import Calibration, OrderedHead, build_score, decode, feature_matrix
from prepare import write_json


HERE = Path(__file__).resolve().parent


def verify(output, dataset):
    _, matrices, residual, y, _, _ = dataset
    splits = json.loads((output / "splits.json").read_text())
    checked_heads, checked_actions, max_db_difference = 0, 0, 0.
    for name, settings in splits.items():
        folder = output / "folds" / name
        full = next(setting for setting in settings if setting["size"] == "full")
        test, train = (torch.tensor(full[part]) for part in ("test", "train"))
        with gzip.open(folder / "predictions.csv.gz", "rt", newline="") as stream:
            rows = [r for r in csv.DictReader(stream)
                    if r["size"] == "full" and r["method"].startswith("ordinal")]
        weights = sorted(folder.glob("ordinal_*.pt"))
        if len(weights) != 8:
            raise ValueError(f"Expected eight saved ordinal weights in {folder}.")
        for path in weights:
            state = torch.load(path, map_location="cpu", weights_only=True)
            name, scale = state["head"], state["scale"]
            config = state["config"]
            x = feature_matrix(name, matrices, residual)
            raw = x[train, :config["embedding_dim"]] if config["head_type"] == "pose" else x[train]
            torch.testing.assert_close(config["input_mean"], raw.mean(0), atol=0, rtol=0)
            expected_std = raw.std(0, unbiased=False).clamp_min(1e-5) if raw.shape[1] else raw.new_empty(0)
            torch.testing.assert_close(config["input_std"], expected_std, atol=0, rtol=0)
            calibration = Calibration(state["db_cutoffs"], state["db_representatives"])
            labels = calibration.levels(y[train])
            thresholds = torch.arange(scale)
            expected_initial = -torch.logit(((labels[:, None] > thresholds).sum(0) + .5) / (len(train) + 1))
            torch.testing.assert_close(state["initial"], expected_initial, atol=0, rtol=0)
            head = OrderedHead(build_score(config), state["initial"]).eval()
            head.load_state_dict(state["model"])
            z = normalize_matrix(x[test], config)
            with torch.no_grad():
                probabilities, median, score, gain = decode(head(z), calibration)
                single = decode(head(z[:1]), calibration)
            matched = [row for row in rows if row["model"] == name and row["method"] == f"ordinal_{scale}"]
            if [int(row["action"]) for row in matched] != test.tolist():
                raise ValueError(f"Saved outcomes and split membership differ for {path}.")
            truth = (
                (gain, "gain_db", float), (score, "score", float),
                (probabilities[:, 0], "probability_no_gain", float), (median, f"pred_{scale}", int),
            )
            for value, column, parse in truth:
                expected = torch.tensor([parse(row[column]) for row in matched])
                torch.testing.assert_close(value, expected, atol=2e-6 if parse is float else 0, rtol=0)
                if column == "gain_db":
                    max_db_difference = max(max_db_difference, float((value - expected).abs().max()))
            for standalone, expected in zip(single, (probabilities, median, score, gain), strict=True):
                torch.testing.assert_close(standalone, expected[:1], atol=2e-6, rtol=0)
            checked_actions += len(test)
            checked_heads += 1
    return {"fold_checkpoints": checked_heads, "held_out_gains": checked_actions,
            "single_candidate_replays": checked_heads, "maximum_gain_difference_db": max_db_difference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--verified-inputs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = (torch.load(args.verified_inputs, weights_only=True) if args.verified_inputs
               else prepare(args.results))
    receipt = verify(args.results, dataset)
    write_json(args.results / "checkpoint_verification.json", receipt)
    print(receipt)


if __name__ == "__main__":
    main()
