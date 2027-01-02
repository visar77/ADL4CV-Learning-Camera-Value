"""The label rules every model and baseline follows since 2027-01-02. Older results are not comparable.

  1. Six classes by PSNR gain in dB: 0 (redundant views), 0-.25, .25-.5, .5-1, 1-2 and > 2.
  2. Class 0 holds the redundant views only: cameras the context already has. Nothing was reconstructed for them,
     their gain is 0 by definition.
  3. Candidates with an average gain below 0 dB are dropped from training, checkpoint selection, class metrics and rankings.
     They are never clamped or merged into another class.
  4. Models that predict the gain on single test views ignore the test views with a gain below 0, in the loss and
     in single-view metrics. The candidate stays, and its average gain stays the signed mean over all 14 views.
  5. Spearman and regret rank the reconstructed candidates only. A redundant view is trivial to spot, so ranking it
     too would raise every Spearman.
"""
import torch

from src.data.records import deduplicate_samples, signed_gains
from src.data.splits import load_actions
from src.utils.manifest import load_manifest

RULES = "gain_rules_20270102"  # stored in score files; baselines/data.py refuses files without it
CUTOFFS = (0., .25, .5, 1., 2.)
CLASS_NAMES = ("0 (redundant)", "0-.25", ".25-.5", ".5-1", "1-2", "> 2")
CLASSES = len(CLASS_NAMES)
SEEDS = (77,)


def classes(gains):
    """Class of each gain. Gains below 0 have none and must be dropped first."""
    if (gains < 0).any():
        raise ValueError("Drop candidates with a gain below 0 dB before assigning classes.")
    return torch.bucketize(gains.contiguous(), gains.new_tensor(CUTOFFS), right=True).masked_fill(gains == 0, 0)


def load_candidates(manifest):
    """Reconstructed candidates with an average gain of at least 0 dB."""
    samples = load_actions(manifest)
    return [s for s, keep in zip(samples, (signed_gains(samples) >= 0).tolist()) if keep]


def load_redundant(manifest):
    """Redundant views: one sample per context and repeated camera, gain 0."""
    samples = deduplicate_samples([s for s in load_manifest(manifest) if s.label_kind == "redundancy_control"],
                                  average_base=True)
    if signed_gains(samples).any():
        raise ValueError("A redundant view has a gain other than 0.")
    return samples


def mask_negative_views(single):
    """Gains on single test views with NaN where they are below 0 dB."""
    return torch.where(single < 0, torch.nan, single)
