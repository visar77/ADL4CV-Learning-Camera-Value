"""Replay saved CPU checkpoints against held-out predictions and refit receipts."""
import argparse
import json
import math

import torch

from experiments.regressor.models import create_model
from experiments.regressor.scoring import normalize_matrix

from inputs import HERE, prepare
from prepare import write_json
from summarize import read_csv
from train_study import MODEL_ORDER


def replay(model, state, matrices, residual, indices):
    if model == "mean":
        return state["offset"].repeat(len(indices))
    if model in ("geometry_ridge", "lvsm_ridge"):
        x = matrices[model][indices].double()
        return ((x - state["mean"]) / state["scale"] @ state["weight"] + state["offset"]).float()
    if model == "lvsm_context_residual":
        context, candidate = [block[indices].double() for block in residual]
        center = (context - state["context_mean"]) / state["context_scale"] @ state["context_weight"]
        correction = (candidate - state["candidate_mean"]) / state["candidate_scale"] @ state["candidate_weight"]
        return (center + correction + state["offset"]).float()
    key = "pose_only" if model == "geometry_pose" else model
    head = create_model(state).eval()
    head.load_state_dict(state["model"])
    with torch.no_grad():
        z = normalize_matrix(matrices[key][indices], state)
        return head(z).flatten() * state["target_std"] + state["target_mean"]


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--verified-inputs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    inputs = (torch.load(args.verified_inputs, weights_only=True) if args.verified_inputs
              else prepare(args.results))
    rows, matrices, residual, y, _, _ = inputs
    total, max_diff, checked = 0, 0., 0
    for folder in sorted((args.results / "folds").iterdir()):
        predictions = [r for r in read_csv(folder / "predictions.csv.gz") if r["size"] == "full"]
        for model in MODEL_ORDER:
            saved = torch.load(folder / f"{model}.pt", weights_only=True)
            records = [r for r in predictions if r["model"] == model]
            ids = torch.tensor([int(r["action"]) for r in records])
            actual = torch.tensor([float(r["predicted_gain_db"]) for r in records])
            if {rows[i]["scene"] for i in ids.tolist()} != set(saved["splits"]["test"]):
                raise ValueError(f"Saved holdout objects disagree in {folder.name}, {model}.")
            predicted = replay(model, saved["state"], matrices, residual, ids)
            max_diff = max(max_diff, float((actual - predicted).abs().max()))
            torch.testing.assert_close(predicted, actual, rtol=1e-5, atol=5e-6)
            one = replay(model, saved["state"], matrices, residual, ids[:1])
            torch.testing.assert_close(one, predicted[:1], rtol=1e-5, atol=5e-6)
            total += len(ids)
            checked += 1
    refits = args.results / "refit_34"
    report = json.loads((refits / "fit_report.json").read_text())["models"]
    for model in MODEL_ORDER:
        state = torch.load(refits / f"{model}.pt", weights_only=True)["state"]
        expected_mae = report[model]["training_mae_db"]
        prediction = replay(model, state, matrices, residual, torch.arange(len(rows)))
        if not math.isclose(float((prediction - y).abs().mean()), expected_mae, abs_tol=1e-6):
            raise ValueError(f"Saved all-object {model} does not reproduce the recorded training fit.")
    write_json(args.results / "verification.json", {
        "held_out_checkpoints_replayed": checked, "held_out_predictions_replayed": total,
        "max_absolute_replay_difference_db": max_diff, "standalone_predictions_checked": checked,
        "refit_checkpoints_replayed": len(report),
    })


if __name__ == "__main__":
    main()
