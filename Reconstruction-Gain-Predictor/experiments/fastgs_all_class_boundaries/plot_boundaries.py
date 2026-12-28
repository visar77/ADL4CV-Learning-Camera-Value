"""Plot the FastGS-all PSNR gain histogram with six and eleven class cutoffs."""

from pathlib import Path
import sys

import torch

from src.data.records import signed_gains
from src.data.splits import load_actions, object_splits

HERE = Path(__file__).resolve().parent
PREDICTOR = HERE.parents[1]


def quantile_cutoffs(training_gains, class_count):
    positive = training_gains[training_gains > 0].sort().values
    if len(positive) < class_count - 1:
        raise ValueError(f"Not enough positive training gains for {class_count} classes.")
    # Match the classifier's rounded ranks among positive training gains.
    fractions = torch.linspace(0, 1, class_count, dtype=torch.float64)[1:-1]
    indices = (fractions * len(positive)).round().long()
    cutoffs = torch.cat((positive.new_zeros(1), positive[indices]))
    if not (cutoffs.diff() > 0).all():
        raise ValueError(f"Training gains cannot define {class_count} distinct classes.")
    return cutoffs


def main():
    sys.path.insert(0, str(PREDICTOR.parent))
    from ObjaverseRenderer.experiments.gain_metrics.plot_gains import STYLE, class_boundary_histogram, plt, save

    data = PREDICTOR / "data/fastgs-all"
    samples = load_actions(data / "all-psnr.jsonl", data / "views")
    groups, objects = object_splits(samples, seed=77)
    gains = signed_gains(samples)
    training_gains = gains[groups["train"]]
    six = quantile_cutoffs(training_gains, 6)
    eleven = quantile_cutoffs(training_gains, 11)

    object_count = sum(map(len, objects.values()))
    subtitle = f"FastGS-all  ·  {len(gains):,} unique candidate views  ·  {object_count:,} objects"
    output = HERE / "output"
    output.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        fig = class_boundary_histogram(gains.numpy(), subtitle, six.tolist(), eleven.tolist(), xlim=(-0.6, 6))
        save(fig, output, "fastgs_all_psnr_class_boundaries")
    print(subtitle)
    print(f"Cutoffs fitted on {len(training_gains):,} training actions from {len(objects['train'])} objects")
    print("6 classes (dB)", six.tolist())
    print("11 classes (dB)", eleven.tolist())


if __name__ == "__main__":
    main()
