"""Plot held-out errors by true gain tier for the fixed-pose LVSM baseline."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def replay_baseline(results, protocol):
    import torch
    from run import BASELINE, DATA, build_head, name, prepare

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with TemporaryDirectory() as temp:
        prepare(results / "protocol.json", Path(temp))
    indices = DATA["indices"]["test"]
    features = DATA["features"][indices]
    tiers = DATA["levels"][indices].numpy()
    objects = np.array([DATA["samples"][i].scene_id for i in indices])
    model = build_head(features.shape[1], BASELINE).eval()
    seed_errors = []
    with torch.inference_mode():
        for seed in protocol["seeds"]:
            path = results / "checkpoints" / f"{name(BASELINE)}-seed{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
            ranked = model(features).softmax(1).argsort(dim=1, descending=True, stable=True).numpy()
            matches = ranked[:, :2] == tiers[:, None]
            seed_errors.append(np.column_stack((~matches[:, 0], ~matches.any(axis=1))))
    return tiers, objects, np.mean(seed_errors, axis=0)


def summarize(tiers, objects, action_errors, diagnostics=None):
    object_ids, object_index = np.unique(objects, return_inverse=True)
    draws = np.random.default_rng(77).integers(len(object_ids), size=(10000, len(object_ids)))
    saved_by_tier = {}
    if diagnostics is not None:
        np.testing.assert_allclose(1 - action_errors.mean(axis=0),
                                   [diagnostics["baseline_test"][metric] for metric in ("top1", "top2")],
                                   rtol=0, atol=1e-10)
        saved_by_tier = {row["group"]: row for row in diagnostics["by_true_tier"]}
        assert sorted(saved_by_tier) == np.unique(tiers).tolist()
    rows = []
    for tier in np.unique(tiers).tolist():
        selected = tiers == tier
        errors = action_errors[selected]
        rates = errors.mean(axis=0)
        if saved_by_tier:
            saved = saved_by_tier[tier]
            assert len(errors) == saved["actions"]
            np.testing.assert_allclose(1 - rates, [saved["top1"], saved["top2"]], rtol=0, atol=1e-10)
        counts = np.bincount(object_index[selected], minlength=len(object_ids))
        sampled_counts = counts[draws].sum(axis=1)
        valid = sampled_counts > 0
        row = {"tier": tier, "test_actions": len(errors), "test_objects": int((counts > 0).sum())}
        for i, metric in enumerate(("top1", "top2")):
            row[f"{metric}_error_pct"] = 100 * rates[i]
            row[f"{metric}_accuracy_pct"] = 100 * (1 - rates[i])
            sums = np.bincount(object_index[selected], weights=errors[:, i], minlength=len(object_ids))
            error_draws = sums[draws[valid]].sum(axis=1) / sampled_counts[valid]
            low, high = 100 * np.quantile(error_draws, [.025, .975])
            row[f"{metric}_error_95_low_pct"] = low if low < high else None
            row[f"{metric}_error_95_high_pct"] = high if low < high else None
        rows.append(row)
    return rows


def read_rows(path):
    with path.open(newline="") as stream:
        return [{key: int(value) if key in ("tier", "test_actions", "test_objects")
                 else float(value) if value else None for key, value in row.items()}
                for row in csv.DictReader(stream)]


def loss_details(protocol):
    weights = protocol.get("training_loss_weights")
    gamma = protocol.get("focal_gamma")
    if gamma:
        objective = f"Multiclass focal loss  ·  γ = {gamma:g}"
    elif weights is not None:
        objective = "Weighted softmax cross-entropy"
    else:
        objective = "Softmax cross-entropy"
    objective += f"  ·  label smoothing = {protocol['label_smoothing']:g}"
    if weights is None:
        return [("Training loss", objective + "  ·  equal class weights")]

    details = [("Training loss", objective)]
    weighting = protocol.get("class_weighting")
    if weighting == "inverse_frequency":
        rule = f"Inverse-frequency power = {protocol.get('inverse_frequency_power', 1):g}"
    elif weighting == "easy_tier_boost":
        tiers = " and ".join(str(tier) for tier in protocol["easy_tiers"])
        rule = f"Inverse frequency  ·  {protocol['easy_tier_multiplier']:g}× multiplier on tiers {tiers}"
    elif weighting == "cross_validated_tier_balance":
        feedback = protocol.get("top1_feedback_fraction")
        rule = "Three object folds  ·  top-1 and top-2 feedback"
        if feedback is not None:
            rule = f"Three object folds  ·  {feedback:.0%} top-1 feedback"
    elif weighting == "validation_tier_balance":
        rule = "Weights tuned to narrow the top-1 and top-2 validation error gaps"
    elif weighting == "tempered_validation_weights":
        rule = f"Validation-tuned weights raised to power λ = {protocol['weight_power']:g}"
    else:
        rule = None
    if rule:
        details.append(("Weight rule", rule))
    values = ", ".join(f"{weight:.4g}" for weight in weights)
    details.append(("Tier weights", f"{values}   (top to bottom, mean per training action = 1)"))
    return details


def plot(rows, output, object_count, seeds, overall_accuracy=None, tier_labels=None, training_details=(),
         model_label="LVSM + MLP", dataset=None, filename="lvsm_class_error_rates", formats=("png", "svg")):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import PercentFormatter

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    ink, muted = "#15243a", "#495972"
    header_height = (.35 + .25 * (len(training_details) - 1)) if training_details else 0
    height = 5.2 + .44 * max(0, len(rows) - 6) + header_height
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.8, height))
    fig.subplots_adjust(left=.18, right=.97, top=1 - (1.248 + header_height) / height,
                        bottom=1.04 / height, wspace=.16)
    fig.text(.055, 1 - .338 / height, f"{model_label} errors by gain tier", fontsize=24, weight="bold", color=ink)
    dataset_label = dataset
    dataset = "FastGS-all test set" if len(rows) == 6 else f"FastGS-all test set, {len(rows)} classes"
    if tier_labels is not None:
        dataset = f"FastGS-all test set, {len(rows)} fixed classes"
    if dataset_label is not None:
        dataset = dataset_label
    subtitle = (f"{dataset}  ·  {sum(r['test_actions'] for r in rows):,} camera actions"
                f" across {object_count} objects  ·  mean of {len(seeds)} fits")
    fig.text(.056, 1 - .65 / height, subtitle, fontsize=11, color=muted)
    if training_details:
        fig.add_artist(Rectangle((.045, 1 - (.8 + header_height) / height), .925, header_height / height,
                                 transform=fig.transFigure, facecolor="#eef3f8", edgecolor="none"))
        for i, (label, value) in enumerate(training_details):
            y = 1 - (.985 + .25 * i) / height
            fig.text(.056, y, label, fontsize=10, weight="semibold", color=ink, va="center")
            fig.text(.172, y, value, fontsize=10, color=ink, va="center")
    for ax, metric, title, color in zip(axes, ("top1", "top2"), ("Top-1 error", "Top-2 error"),
                                       ("#305793", "#087d74")):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12, color=ink)
        if overall_accuracy is not None:
            ax.set_title(f"Overall accuracy {overall_accuracy[metric]:.1f}%",
                         loc="right", fontsize=10, pad=12, color=muted)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e6ee", linewidth=.8)
        ax.set_xlim(0, 115)
        ax.set_xticks(range(0, 101, 25))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(axis="both", length=0, pad=8, labelsize=10, colors=muted)
        ax.spines[:].set_visible(False)
        for row in rows:
            tier = row["tier"]
            rate = row[f"{metric}_error_pct"]
            ax.barh(tier, rate, height=.54, color=color, alpha=.68 if tier == 0 else 1)
            low = row[f"{metric}_error_95_low_pct"]
            high = row[f"{metric}_error_95_high_pct"]
            if low is not None:
                ax.hlines(tier, low, high, color=ink, linewidth=1.2)
                ax.vlines([low, high], tier - .09, tier + .09, color=ink, linewidth=1.2)
            label = "100%" if rate == 100 else f"{rate:.1f}%"
            ax.text(max(rate, high or 0) + 1.8, tier, label, va="center", fontsize=10, color=ink)
    labels = [f"Tier {r['tier']}" for r in rows] if tier_labels is None else tier_labels
    axes[0].set_yticks([r["tier"] for r in rows],
                       [f"{label}  ·  n = {r['test_actions']}" for label, r in zip(labels, rows, strict=True)])
    axes[0].set_ylim(len(rows) - .5, -.5)
    detail = "Tier 0 is nonpositive gain." if tier_labels is None else "Tiers show PSNR gain in dB."
    fig.text(.056, .4888 / height, f"Error = true tier absent from the model’s top one or two guesses. {detail}",
             fontsize=10, color=muted)
    interval_note = "Whiskers show 95% object-bootstrap intervals."
    if rows[0]["tier"] == 0 and rows[0]["top2_error_pct"] == 100:
        interval_note += f" Tier 0 had {rows[0]['test_actions']} misses in every fit."
    fig.text(.056, .26 / height, interval_note, fontsize=10, color=muted)
    for extension in formats:
        fig.savefig(output / f"{filename}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay-only", action="store_true", help="Recompute rates without plotting.")
    mode.add_argument("--plot-only", action="store_true", help="Use the existing CSV without PyTorch.")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    results = directory / "results"
    protocol = json.loads((results / "protocol.json").read_text())
    output = directory / "class_errors"
    rates_path = output / "lvsm_class_error_rates.csv"
    if args.plot_only:
        rows = read_rows(rates_path)
    else:
        diagnostics = json.loads((results / "accuracy_diagnostics.json").read_text())
        rows = summarize(*replay_baseline(results, protocol), diagnostics)
        output.mkdir(exist_ok=True)
        with rates_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Verified all six tier scores and wrote {rates_path}")
    if not args.replay_only:
        plot(rows, output, len(protocol["split_objects"]["test"]), protocol["seeds"],
             training_details=loss_details(protocol))


if __name__ == "__main__":
    main()
