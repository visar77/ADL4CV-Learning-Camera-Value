"""Check reproducibility of the new checkpoints and the saved ordinal-BCE reference."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import torch

from experiments.regressor.scoring import normalize_matrix
from inputs import prepare
from ordinal_models import Calibration, build_classifier, decode_classifier, feature_matrix
from prepare import write_json
from run_comparison import HERE, ORDINAL


def predict(state, matrix, action, method, calibration):
    config = state["config"]
    model = build_classifier(config, state["initial"], method).eval()
    model.load_state_dict(state["model"])
    with torch.no_grad():
        return decode_classifier(model(normalize_matrix(matrix[action], config)), calibration, method)


def verify(output, ordinal_path, dataset):
    _, matrices, residual, _, _, _ = dataset
    splits = json.loads((output / "splits.json").read_text())
    max_error = 0.
    replayed = old_replayed = actions = old_actions = 0
    for stem, spec in splits.items():
        train, test = (torch.tensor(spec[k]) for k in ("train", "test"))
        path = output / "folds" / stem
        archive = ordinal_path / "folds" / stem
        groups, prior = defaultdict(list), defaultdict(list)
        with gzip.open(path / "predictions.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                groups[row["method"], int(row["scale"]), row["head"]].append(row)
        with gzip.open(archive / "predictions.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["size"] == "full" and row["method"].startswith("ordinal"):
                    prior[int(row["method"].split("_")[-1]), row["model"]].append(row)
        for (method, scale, head), records in groups.items():
            stem_ckpt = f"{method}_{scale}_{head}.pt"
            state = torch.load(path / stem_ckpt, weights_only=True)
            matrix = feature_matrix(head, matrices, residual)
            c = Calibration(state["db_cutoffs"], state["db_representatives"])
            ids = [int(r["action"]) for r in records]
            if ids != spec["test"]:
                raise ValueError(f"Saved test IDs changed for {stem}, {stem_ckpt}.")
            cfg = state["config"]
            raw = matrix[train, :cfg["embedding_dim"]] if cfg["head_type"] == "pose" else matrix[train]
            torch.testing.assert_close(cfg["input_mean"], raw.mean(0), rtol=0, atol=0)
            std = raw.std(0, unbiased=False).clamp_min(1e-5) if raw.shape[1] else raw.new_empty(0)
            torch.testing.assert_close(cfg["input_std"], std, rtol=0, atol=0)
            values = predict(state, matrix, test, method, c)
            probs = torch.tensor([[float(r[f"p{k}"]) for k in range(scale + 1)] for r in records])
            gain = torch.tensor([float(r["expected_gain_db"]) for r in records])
            medians = torch.tensor([int(r["median"]) for r in records])
            tier = torch.tensor([float(r["expected_tier"]) for r in records])
            for actual, expected in zip(values, (probs, medians, tier, gain), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=2e-6)
            standalone = predict(state, matrix, test[:1], method, c)
            for actual, expected in zip(standalone, values, strict=True):
                torch.testing.assert_close(actual, expected[:1], rtol=1e-6, atol=2e-6)
            replayed += 1
            actions += len(test)
            max_error = max(max_error, float((values[-1] - gain).abs().max()))
            if method == "ordinal_bce":
                old = torch.load(archive / f"ordinal_{scale}_{head}.pt", weights_only=True)
                old_records = prior[scale, head]
                if [int(r["action"]) for r in old_records] != ids:
                    raise ValueError(f"Prior BCE test membership changed for {stem}, {head}.")
                _, _, _, predicted = predict(old, matrix, test, method, c)
                torch.testing.assert_close(predicted, torch.tensor([float(r["gain_db"]) for r in old_records]),
                                           rtol=0, atol=2e-6)
                old_replayed += 1
                old_actions += len(test)
    return {"new_checkpoints_replayed": replayed, "new_held_out_predictions": actions,
            "old_bce_checkpoints_replayed": old_replayed, "old_held_out_predictions": old_actions,
            "maximum_new_gain_error_db": max_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--ordinal-results", type=Path, default=ORDINAL)
    parser.add_argument("--verified-inputs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = (torch.load(args.verified_inputs, weights_only=True) if args.verified_inputs
               else prepare(args.results))
    outcome = verify(args.results, args.ordinal_results, dataset)
    write_json(args.results / "checkpoint_audit.json", outcome)
    print(outcome, flush=True)
