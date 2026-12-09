"""Fit and evaluate the matched eleven-tier LVSM + MLP heads on FastGS-all."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.fastgs_six_class_head_capacity.plot_class_errors import loss_details, plot, read_rows, summarize


def eleven_class_cutoffs(training_gains, _six_class_cutoffs):
    from experiments.fastgs_all_class_boundaries.plot_boundaries import quantile_cutoffs

    return quantile_cutoffs(training_gains, 11)


def prepare_study(cutoff_rule, *, upper_inclusive=False):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline
    from src.models.classifier import GainTiers

    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        baseline.prepare(None, scratch)
        protocol = json.loads((scratch / "protocol.json").read_text())

    data = baseline.DATA
    training = data["indices"]["train"]
    training_gains = data["gains"][training]
    six_class_cutoffs = data["calibration"].cutoffs
    cutoffs = cutoff_rule(training_gains, six_class_cutoffs)
    if not (cutoffs.diff() > 0).all():
        raise ValueError("The gain cutoffs must be strictly increasing.")
    class_count = len(cutoffs) + 1
    if upper_inclusive:
        levels = torch.bucketize(data["gains"], cutoffs, right=False)
    else:
        levels = GainTiers(cutoffs, cutoffs.new_empty(0)).levels(data["gains"])
    training_levels = levels[training]
    reps = torch.stack([training_gains[training_levels == tier].mean()
                        for tier in range(class_count)])
    counts = torch.bincount(training_levels, minlength=class_count)
    prior_counts = counts.float() + .5
    data.update(levels=levels, calibration=GainTiers(cutoffs, reps), log_prior=(prior_counts / prior_counts.sum()).log(),
                upper_inclusive=upper_inclusive)
    protocol.update(class_count=class_count, stages=[[baseline.BASELINE]], db_cutoffs=cutoffs.tolist(),
                    db_representatives=reps.tolist(), source_six_class_cutoffs=six_class_cutoffs.tolist(),
                    cutoff_rule=cutoff_rule.__name__, upper_inclusive=upper_inclusive, train_class_counts=counts.tolist())
    protocol.pop("head_selection")
    return protocol


def train(output, cutoff_rule, *, upper_inclusive=False, inverse_frequency_power=0.0,
          focal_gamma=0.0):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline

    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = prepare_study(cutoff_rule, upper_inclusive=upper_inclusive)
    training_loss_weights = None
    if inverse_frequency_power:
        counts = torch.tensor(protocol["train_class_counts"], dtype=torch.float64)
        if (counts == 0).any():
            raise ValueError("Inverse-frequency weights require at least one training action in each tier.")
        frequencies = counts.double() / counts.sum()
        inverse = frequencies.reciprocal().pow(inverse_frequency_power)
        normalized = inverse / inverse.sum()
        # A constant rescale keeps the average weight over training actions at one.
        training_loss_weights = (normalized / (frequencies @ normalized)).to(baseline.DATA["gains"].dtype).tolist()
        protocol.update(class_weighting="inverse_frequency", inverse_frequency_power=inverse_frequency_power,
                        normalized_class_weights=normalized.tolist(),
                        training_loss_weights=training_loss_weights)
    if focal_gamma:
        protocol.update(loss="multiclass-focal", focal_gamma=focal_gamma)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    with ProcessPoolExecutor(max_workers=len(baseline.SEEDS),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [pool.submit(baseline.fit, baseline.BASELINE, seed, output,
                            training_loss_weights=training_loss_weights, focal_gamma=focal_gamma)
                for seed in baseline.SEEDS]
        validation = [job.result() for job in jobs]
    baseline.write_csv(output / "validation_by_seed.csv", validation)
    score_test(output, protocol)


def replay_split(output, protocol, split):
    import torch

    from experiments.fastgs_six_class_head_capacity import run as baseline

    model = baseline.build_study_head(baseline.BASELINE).eval()
    metrics_by_seed, errors_by_seed = [], []
    for seed in protocol["seeds"]:
        path = output / "checkpoints" / f"{baseline.name(baseline.BASELINE)}-seed{seed}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        metrics, hits = baseline.evaluate(model, split)
        metrics_by_seed.append({"seed": seed, **metrics})
        errors_by_seed.append(~hits.T)
    return metrics_by_seed, np.mean(errors_by_seed, axis=0)


def score_test(output, protocol):
    from experiments.fastgs_six_class_head_capacity import run as baseline

    data = baseline.DATA
    test = data["indices"]["test"]
    tiers = data["levels"][test].numpy()
    objects = np.array([data["samples"][i].scene_id for i in test])
    metrics_by_seed, action_errors = replay_split(output, protocol, "test")
    baseline.write_csv(output / "test_by_seed.csv", metrics_by_seed)
    rates = summarize(tiers, objects, action_errors)
    if len(rates) != protocol["class_count"]:
        raise ValueError("Some gain tiers are absent from the test split.")
    baseline.write_csv(output / "lvsm_class_error_rates.csv", rates)
    overall = summarize(np.zeros_like(tiers), objects, action_errors)[0]
    accuracy = []
    for metric in ("top1", "top2"):
        low = overall[f"{metric}_error_95_low_pct"]
        high = overall[f"{metric}_error_95_high_pct"]
        accuracy.append({"metric": metric, "accuracy_pct": overall[f"{metric}_accuracy_pct"],
                         "object_bootstrap_95_low_pct": 100 - high if high is not None else None,
                         "object_bootstrap_95_high_pct": 100 - low if low is not None else None})
    baseline.write_csv(output / "overall_accuracy.csv", accuracy)
    print(f"Held-out top-1/top-2 accuracy: {accuracy[0]['accuracy_pct']:.2f}% / "
          f"{accuracy[1]['accuracy_pct']:.2f}%", flush=True)


def render(output, tier_labels=None):
    protocol = json.loads((output / "protocol.json").read_text())
    rows = read_rows(output / "lvsm_class_error_rates.csv")
    accuracy_path = output / "overall_accuracy.csv"
    accuracy = None
    if accuracy_path.is_file():
        with accuracy_path.open(newline="") as stream:
            accuracy = {row["metric"]: float(row["accuracy_pct"]) for row in csv.DictReader(stream)}
    selection_path = output.parent / "selection.json"
    if protocol.get("class_weighting") == "cross_validated_tier_balance" and selection_path.is_file():
        selection = json.loads(selection_path.read_text())
        protocol.setdefault("top1_feedback_fraction", selection.get("top1_feedback_fraction"))
    plot(rows, output, len(protocol["split_objects"]["test"]), protocol["seeds"], accuracy, tier_labels,
         loss_details(protocol))


def main(cutoff_rule, directory, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true", help="Train and score without rendering.")
    mode.add_argument("--plot-only", action="store_true", help="Render the existing results without PyTorch.")
    args = parser.parse_args()
    output = args.output or directory / "results"
    if not args.plot_only:
        train(output, cutoff_rule)
    if not args.fit_only:
        render(output)


if __name__ == "__main__":
    main(eleven_class_cutoffs, Path(__file__).resolve().parent, __doc__)
