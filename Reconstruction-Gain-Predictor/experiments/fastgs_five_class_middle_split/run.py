"""Fit the LVSM baseline with two tiers in the original middle-gain span."""
from pathlib import Path

from experiments.fastgs_eleven_class_errors.run import main


def median_middle_cutoffs(training_gains, six_class_cutoffs):
    import torch

    lower, upper = six_class_cutoffs[1], six_class_cutoffs[-1]
    middle = training_gains[(training_gains >= lower) & (training_gains < upper)]
    midpoint = middle.quantile(.5).unsqueeze(0)
    return torch.cat((six_class_cutoffs[:2], midpoint, six_class_cutoffs[-1:]))


if __name__ == "__main__":
    main(median_middle_cutoffs, Path(__file__).resolve().parent, __doc__)
