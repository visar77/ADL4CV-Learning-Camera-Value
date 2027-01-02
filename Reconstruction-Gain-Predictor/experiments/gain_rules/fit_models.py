"""Our models retrained under the label rules of src/data/gain_rules.py, one seed.

  hl_reg_wide       predicts the average gain; context views with DA3, DINOv3 and LVSM features
  hl_reg_wide_da3   the same with the DA3 features only
  per_view          predicts the gain on each of the 14 test views, given their cameras; three backbones
  per_view_da3      the same with the DA3 features only

Networks, inputs and recipes are those of fastgs_ijkl_split/balanced_tiers.py and per_view_gain/train_views.py. New here:
candidates with an average gain below 0 dB are dropped everywhere, the redundant views are training and validation samples
with a gain of 0, the HL-Gauss target stays on its side of 0 dB (redundant_views/zero_split.py), and per_view
ignores single test views with a gain below 0. PCA and standardization are fitted on the reconstructed training candidates.

  python experiments/gain_rules/fit_models.py prepare                     inputs for all models, about 2 minutes
  python experiments/gain_rules/fit_models.py fit per_view --threads 4    one model per process, so they can run at once
  python experiments/gain_rules/fit_models.py save                        score and class files for baselines/
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "fastgs_ijkl_split"), str(HERE.parent / "redundant_views"),
                str(HERE.parent / "per_view_gain")]

import train_views as tv  # sets the complete-data folder

import torch

import balanced_tiers as bt
import compare_runs
import context_first as cf
import run
from baselines.data import OUTPUT as SCORES, load_labelled, save_action_scores, save_classes
from src.data.gain_rules import CUTOFFS, RULES, SEEDS, classes, mask_negative_views
from src.features import loading
from src.features.loading import VIEW_BACKBONES, VIEW_PCA
from src.utils.file_io import atomic_save
from src.utils.geometry import RELATIVE_POSE_DIM
from zero_split import ZeroSplitHLGaussLoss

OUTPUT = HERE / "output"
BEST = bt.EXPERIMENTS["hlgauss"][1]["hl_reg_wide"]
AVERAGE = {"hl_reg_wide": BEST, "hl_reg_wide_da3": BEST._replace(da3_views=True)}
VIEWS = {"per_view": False, "per_view_da3": True}  # DA3 only
VIEW_ARM = tv.Arm(True, True, low=-.2)  # no training target lies below 0
D = {}


class ViewLoss(ZeroSplitHLGaussLoss):
    """Mean over the test views whose gain is known, NaN marks the ones to ignore."""

    def forward(self, logits, gains, weight=None):
        known = ~gains.isnan()
        return super().forward(logits[known], gains[known], None if weight is None else weight[known])


def view_loss(arm=VIEW_ARM):
    return ViewLoss(round((arm.high - arm.low) / .1), arm.low, arm.high)


def average_loss(arm=BEST):
    return ZeroSplitHLGaussLoss(round((arm.max_db + .2) / .1), -.2, arm.max_db)


def prepare(path):
    from fit_redundant import redundant_blocks
    samples, everything, candidates, gains = load_labelled()
    count = sum(map(len, candidates.values()))
    real = list(range(count))
    run.STATE.update(samples=samples, indices=candidates, gains=gains, pose=run.classifier_inputs(samples))
    compare_runs.TOKENS = run.DATA / "tokens-v3.pt"
    d, _ = loading.load_da3(compare_runs.TOKENS, samples, real, False)
    redundant_blocks(run.DATA / "redundant-tokens.pt", samples, count, d)
    compare_runs.context_state(samples, candidates, gains, list(range(len(samples))), False)
    context_of = cf.STATE["context_of"]
    owner = torch.full((int(context_of.max()) + 1,), -1)
    owner[context_of[:count]] = torch.arange(count)
    if (owner[context_of[count:]] < 0).any():
        raise ValueError("A redundant view belongs to a context without candidates.")
    d["context"][count:] = d["context"][owner[context_of[count:]]]  # a property of the context
    run.STATE["blocks"] = {"pose_da3": torch.cat((d["hull"], d["geometry"], loading.pca(
        loading.token_blocks(d, "da3"), candidates["train"])), 1)}
    saved = torch.load(tv.view_labels.FILE, weights_only=True)
    place = {k: j for j, k in enumerate(saved["identity"])}
    single = torch.zeros(len(samples), tv.VIEWS)
    single[:count] = saved["gains"][[place[k] for k in tv.view_labels.identity(samples[:count])]]
    if (single.mean(1) - gains).abs().max() > 1e-3:
        raise ValueError("The single gains do not average to the labels.")
    keep = ("views", "view_mask", "context_of", "relative", "candidate")
    data = dict(rules=RULES, identity=tv.view_labels.identity(samples), count=count, gains=gains, signed=single,
                cameras=saved["cameras"], extra=cf.extra_features(bt.MODEL), jitter=run.jitter_state(),
                everything=everything, candidates=candidates, **{k: cf.STATE[k].clone() for k in keep})
    if not all(torch.isfinite(data[k]).all() for k in ("extra", *keep)):
        raise ValueError("Nonfinite inputs")
    atomic_save(data, path)
    for split, rows in everything.items():
        known = ~mask_negative_views(single[candidates[split]]).isnan()
        print(f"{split:10s} classes {torch.bincount(classes(gains[rows]), minlength=6).tolist()}, "
              f"{1 - known.float().mean():.1%} of the single test views ignored")


def load(path):
    D.update(torch.load(path, weights_only=True))
    if D["rules"] != RULES:
        raise ValueError(f"{path} was prepared under other rules. Run prepare again.")
    levels = classes(D["gains"])
    run.STATE.update(jitter=D["jitter"], tiers={"rules": (run.GainTiers(D["gains"].new_tensor(CUTOFFS), torch.empty(0)), levels, None, None)})
    cf.STATE.update(indices=D["everything"], ranking_indices=D["everything"], **{k: D[k] for k in (
        "gains", "views", "view_mask", "context_of", "relative", "candidate")})
    cf.extra_features = lambda arm: D["extra"]
    bt.SCHEME, bt.ARMS, bt.histogram = "rules", AVERAGE, average_loss
    tv.histogram = view_loss
    tv.ARMS = {name: VIEW_ARM for name in VIEWS}
    tv.D.update(D, single=mask_negative_views(D["signed"]), trained=D["everything"]["train"], ranked=D["everything"])


def select_backbones(name):
    """The context-view inputs of a per_view model."""
    views = D["views"]
    assert VIEW_BACKBONES[0] == "da3" and views.shape[-1] == len(VIEW_BACKBONES) * VIEW_PCA + RELATIVE_POSE_DIM
    tv.D["views"] = torch.cat((views[..., :VIEW_PCA], views[..., -RELATIVE_POSE_DIM:]), -1) if VIEWS[name] else views


def fit(name, output, threads, epochs):
    torch.set_num_threads(threads)
    torch.set_num_threads = lambda n: None  # both fit functions ask for one thread
    for seed in SEEDS:
        if (output / name / f"seed{seed}.pt").is_file():
            print(f"{name} seed {seed} exists")
            continue
        if name in VIEWS:
            select_backbones(name)
            result = tv.fit((name, seed, output, epochs))
        else:
            cf.RECIPE["epochs"] = epochs
            result = bt.fit((name, seed, output))
        print("{} seed {}: best epoch {}, validation criterion {:.4f} ({:.0f} s)".format(*result), flush=True)


@torch.no_grad()
def predict(name, output, rows):
    """Predicted gains in dB [seeds, n] or, for per_view, [seeds, n, 14], and the predicted classes [seeds, n].

    Class of hl_reg_wide: the most probable one. Class of per_view: 0 if the 14 histograms put more than half of
    their mass at 0 dB or below, else the class of the predicted average gain."""
    rows, gains, levels = torch.as_tensor(rows), [], []
    for seed in SEEDS:
        state = torch.load(output / name / f"seed{seed}.pt", weights_only=True)["model"]
        if name in VIEWS:
            select_backbones(name)
            loss = view_loss()
            model = tv.build(VIEW_ARM, len(loss.centers))
            model.load_state_dict(state)
            model.eval()
            p = torch.cat([tv.outputs(VIEW_ARM, model, part).softmax(-1) for part in rows.split(1024)])
            value = (p * loss.centers).sum(-1)
            zero = p[..., loss.centers < 0].sum(-1).mean(1) > .5
            level = classes(value.mean(1).clamp_min(1e-6)).masked_fill(zero, 0)
        else:
            loss = average_loss()
            bt.select_views(name)
            model = cf.build(bt.MODEL, cf.STATE["views"].shape[-1], D["extra"].shape[1], len(loss.centers)).eval()
            model.load_state_dict(state)
            p = torch.cat([cf.logits(model, part, D["extra"]).softmax(-1) for part in rows.split(1024)])
            value = (p * loss.centers).sum(-1)
            level = (p @ loss.tier_matrix(p.new_tensor(CUTOFFS))).argmax(-1)
        gains.append(value)
        levels.append(level)
    return torch.stack(gains), torch.stack(levels)


def save(names, output):
    samples, everything, candidates, _ = load_labelled()
    if tv.view_labels.identity(samples) != D["identity"]:
        raise ValueError("The prepared inputs belong to other actions. Run prepare again.")
    views = {}
    for name in names:
        average = lambda rows: (lambda x: x.mean(-1) if name in VIEWS else x)(predict(name, output, rows)[0])
        save_action_scores(SCORES / name / "scores.pt", samples, candidates, average)
        save_classes(SCORES / name / "classes.pt", samples, everything, lambda rows: predict(name, output, rows)[1])
        if name in VIEWS:
            views[name] = {split: predict(name, output, candidates[split])[0] for split in ("validation", "test")}
    if views:
        atomic_save(dict(rules=RULES, predictions=views), output / "view-predictions.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "fit", "save"))
    parser.add_argument("models", nargs="*", choices=(*AVERAGE, *VIEWS, []), default=[])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = OUTPUT / "inputs.pt"
    if args.step == "prepare":
        torch.set_num_threads(8)
        return prepare(inputs)
    load(inputs)
    names = args.models or [*AVERAGE, *VIEWS]
    if args.step == "save":
        torch.set_num_threads(8)
        return save(names, args.output)
    for name in names:
        fit(name, args.output, args.threads, args.epochs)


if __name__ == "__main__":
    main()
