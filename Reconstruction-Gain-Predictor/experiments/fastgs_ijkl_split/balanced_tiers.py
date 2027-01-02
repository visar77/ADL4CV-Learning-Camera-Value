"""Class weighting for ctx_pool_da3 with the tier boundaries 0, .25, .5, 1 and 1.5 dB.

The head, inputs and recipe are those of context_first.py; the arms differ only in training.

--experiment middle: five tiers. Actions with a gain of 0 dB or less are dropped from training, from
  checkpoint selection and from the class metrics, so the lowest tier is 0 to .25 dB. Spearman and
  regret still rank every candidate of a context, because a dropped candidate cannot be known in
  advance. Arms multiply the loss weight of the 1-1.5 dB tier (x1.5, x2, x3) and jitter the camera
  poses in training. With jitter, every training batch draws a new rotation about the object for each
  lattice camera (src/data/pose_jitter.py); "jitter" caps it at half the lattice radius, the default of all
  other scripts, and "jitterfull" at the whole radius. plain and x2 are controls without jitter. The six-class plain model of the balance experiment (--six-class) is a second
  reference; its lowest class is left out of the probabilities.

--experiment regularize: the jitter arm of the middle experiment (--control) with stronger dropout, with Gaussian
  noise on the backbone features, or with the HL-Gauss loss on the continuous gain (src/models/hlgauss.py: 32 bins
  from -.2 to 3 dB, sigma .12). The bin probabilities of HL-Gauss are summed into the five tiers for the class
  metrics and checkpoint selection, and candidates are ranked by predicted dB. hlgauss_all also trains on
  the actions without gain.

--experiment hlgauss: HL-Gauss with dropout .4 and noise .5, with bins up to 8.2 dB, and with both. Compared with the
  control and with the hlgauss and drop.4_noise.5 arms of the regularize experiment (--regularize).

--experiment hlbalance: hl_reg and hl_reg_wide with oversampling (sampling power .5) and loss factors 1.5 on the
  1-1.5 dB tier and 1.2 on the .25-.5 dB tier, weighting the per-action HL-Gauss loss by the tier of its gain. Compared
  with hl_reg and hl_reg_wide (--combined), the control and x1.5_jitter of the middle experiment.

--experiment attention: the same with ctx_attn_da3 (two self-attention blocks between the views): attn_control is the
  jitter control and attn_hl_reg_wide the hl_reg_wide recipe. Compared with the ctx_pool_da3 control (--control),
  with hl_reg_wide of the hlgauss experiment (--combined) and with the dynamic ctx_attn_da3 reference.

--experiment candview: an oracle. hl_reg_wide_cand is hl_reg_wide that also sees the candidate image: its DINOv3
  encoding and how much of it the context views already show (candidate_view.py, 85 features appended to the
  pose_da3 extras; feature noise applies to them too). Compared with hl_reg_wide of the hlgauss experiment
  (--combined) and the control. Needs --candidates (candidate_dinov3.py on the cluster); --synthetic-candidates
  replaces them with noise to check the pipeline.

--experiment rank: the hl_reg_wide recipe with a listwise ranking loss (ListNet, temperature .25 dB) on the predicted
  dB within each context, added to HL-Gauss with weight 1 (hl_rank1) or 3 (hl_rank3). Its batches hold whole contexts
  (about 128 actions), so hl_ctxbatch is the control with those batches and no ranking loss. Checkpoints are still
  chosen by validation RPS. Compared with hl_reg_wide of the hlgauss experiment (--combined) and with each other.

--experiment backbone: hl_reg_wide_da3 is hl_reg_wide without the DINOv3 and LVSM features of the context views, so
  DA3 is the only backbone it needs (its candidate features come from DA3 in every arm). Compared with hl_reg_wide of
  the hlgauss experiment (--combined) and the control.

--experiment balance: six tiers and four arms, recorded before the pose jitter became the default and
  kept without it:

  plain        every action once per epoch, unweighted loss
  weighted     loss weight of an action proportional to n_tier^-1/2
  oversampled  actions drawn with replacement, probability proportional to n_tier^-1/2
  both         the two combined; their product is n_tier^-1, so every tier contributes equally

Using the full n_tier^-1 in both places would correct twice and make the rarest tier dominate.
An epoch always has as many draws as there are training actions, and the weights average 1 under the
arm's sampling, so the learning rate means the same in every arm. The output bias starts at the log
of the arm's effective class prior. Validation and test keep their natural class distribution.
Checkpoints are chosen by validation RPS. The reference for Spearman and regret is ctx_pool_da3 with
dynamic boundaries (--reference); top-1 and RPS cannot be compared with it because the tiers differ.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
os.environ.setdefault("FASTGS_IJKL_DATA", str(HERE.parents[1] / "data/fastgs-ijkl-full"))

import numpy as np
import torch
from torch.nn import functional as F

import compare_runs
import context_first as cf
from src.data import pose_jitter
import run
from experiments.fastgs_extended_data import study
from src.features.loading import VIEW_BACKBONES, VIEW_PCA
from src.models.classifier import decode_probabilities, ranked_probability_score
from src.models.hlgauss import ContinuousHLGaussLoss
from src.utils.geometry import RELATIVE_POSE_DIM
from src.utils.scoring import classification_metrics
from train import SCHEDULER_OPTIONS

MODEL = "ctx_pool_da3"


class Arm(NamedTuple):
    loss_power: float = 0.
    sampling_power: float = 0.
    middle: float = 1.  # loss factor of the 1-1.5 dB tier (the second highest)
    jitter: float = pose_jitter.DEFAULT  # cap in lattice radii
    dropout: float = .2
    noise: float = 0.  # standard deviations of the standardized backbone features
    hlgauss: bool = False
    nonpositive: bool = False  # keep training actions with a gain of 0 dB or less
    max_db: float = 3.  # upper end of the HL-Gauss bins, which are .1 dB wide
    second: float = 1.  # loss factor of the .25-.5 dB tier (the second lowest)
    model: str = MODEL  # head from context_first.py; both da3 heads share the pose_da3 features
    candidate: bool = False  # oracle: also the candidate image (candidate_view.py)
    context_batch: bool = False  # batches of whole contexts instead of random actions
    da3_views: bool = False  # only the DA3 features and the pose of each context view, no DINOv3 or LVSM
    rank: float = 0.  # weight of the listwise ranking loss within each context (needs hlgauss and context_batch)


EXPERIMENTS = {
    "balance": ("quarter", {"plain": Arm(jitter=0.), "weighted": Arm(loss_power=.5, jitter=0.),
                            "oversampled": Arm(sampling_power=.5, jitter=0.), "both": Arm(.5, .5, jitter=0.)}),
    "middle": ("quarter5", {
        "plain": Arm(jitter=0.), "x2": Arm(middle=2., jitter=0.), "jitter": Arm(), "x1.5_jitter": Arm(middle=1.5),
        "x2_jitter": Arm(middle=2.), "x3_jitter": Arm(middle=3.), "jitterfull": Arm(jitter=1.),
        "x2_jitterfull": Arm(middle=2., jitter=1.)}),
    "regularize": ("quarter5", {
        "drop.4": Arm(dropout=.4), "drop.6": Arm(dropout=.6), "noise.5": Arm(noise=.5), "noise1": Arm(noise=1.),
        "drop.4_noise.5": Arm(dropout=.4, noise=.5), "drop.6_noise1": Arm(dropout=.6, noise=1.),
        "hlgauss": Arm(hlgauss=True), "hlgauss_all": Arm(hlgauss=True, nonpositive=True)}),
    "hlgauss": ("quarter5", {
        "hl_reg": Arm(hlgauss=True, dropout=.4, noise=.5), "hl_wide": Arm(hlgauss=True, max_db=8.2),
        "hl_reg_wide": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2),
        "hl_reg_wide_all": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, nonpositive=True)}),
    "hlbalance": ("quarter5", {
        "hl_reg_bal": Arm(sampling_power=.5, middle=1.5, second=1.2, hlgauss=True, dropout=.4, noise=.5),
        "hl_reg_wide_bal": Arm(sampling_power=.5, middle=1.5, second=1.2, hlgauss=True, dropout=.4, noise=.5,
                               max_db=8.2)}),
    "attention": ("quarter5", {
        "attn_control": Arm(model="ctx_attn_da3"),
        "attn_hl_reg_wide": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, model="ctx_attn_da3")}),
    "backbone": ("quarter5", {
        "hl_reg_wide_da3": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, da3_views=True)}),
    "candview": ("quarter5", {
        "hl_reg_wide_cand": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, candidate=True)}),
    "rank": ("quarter5", {
        "hl_ctxbatch": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, context_batch=True),
        "hl_rank1": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, context_batch=True, rank=1.),
        "hl_rank3": Arm(hlgauss=True, dropout=.4, noise=.5, max_db=8.2, context_batch=True, rank=3.)}),
}
RANK_TEMPERATURE = .25  # dB, of both the predicted and the true gains in the listwise loss


def listwise(predicted, gains, groups, temperature=RANK_TEMPERATURE):
    """ListNet within each context: cross-entropy of softmax(predicted / T) against softmax(gains / T).

    The softmax of the true gains puts most weight on the best candidates, so the loss stresses the top of the
    ranking, which is what the selection regret measures. Mean over the contexts with at least two actions."""
    losses = []
    for group in groups.unique():
        member = groups == group
        if member.sum() < 2:
            continue
        target = torch.softmax(gains[member] / temperature, 0)
        losses.append(-(target * torch.log_softmax(predicted[member] / temperature, 0)).sum())
    return torch.stack(losses).mean() if losses else predicted.sum() * 0.


def context_batches(groups, size, generator):
    """Whole contexts in random order, cut into batches of at least `size` actions."""
    batches, current, count = [], [], 0
    for g in torch.randperm(len(groups), generator=generator).tolist():
        current.append(groups[g])
        count += len(groups[g])
        if count >= size:
            batches.append(torch.cat(current))
            current, count = [], 0
    if current:
        batches.append(torch.cat(current))
    return batches
CANDIDATE = {}  # "block": [n, 85] candidate-view features of candidate_view.py, set by main()


def extras(arm):
    """The candidate-specific inputs of an arm: pose_da3 features, plus the candidate view for oracle arms."""
    extra = cf.extra_features(MODEL)
    return torch.cat((extra, CANDIDATE["block"]), 1) if arm in ARMS and ARMS[arm].candidate else extra


def select_views(arm):
    """Put the view features of an arm into cf.STATE. Arms of other runs (not in ARMS) use all backbones."""
    full = cf.STATE.setdefault("all_views", cf.STATE["views"])
    if arm in ARMS and ARMS[arm].da3_views:
        assert VIEW_BACKBONES[0] == "da3" and full.shape[-1] == len(VIEW_BACKBONES) * VIEW_PCA + RELATIVE_POSE_DIM
        cf.STATE["views"] = torch.cat((full[..., :VIEW_PCA], full[..., -RELATIVE_POSE_DIM:]), -1)
    else:
        cf.STATE["views"] = full


def histogram(arm):
    """The HL-Gauss loss of an arm, or None for arms with tier outputs."""
    return ContinuousHLGaussLoss(round((arm.max_db + .2) / .1), -.2, arm.max_db) if arm.hlgauss else None


SCHEME, ARMS = EXPERIMENTS["balance"]  # replaced by main()
KEYS = ("accuracy", "macro_top1", "top2_accuracy", "rps", "within_context_spearman", "selection_regret_db")


def classes():
    return len(run.PRESET_CUTOFFS[SCHEME]) + 1


def balancing(levels, loss_power, sampling_power, middle, second=1.):
    """Per-action loss weights and draw probabilities, and the effective class prior."""
    counts = torch.bincount(levels, minlength=classes()).double()
    draw = counts ** -sampling_power
    share = counts * draw / (counts * draw).sum()  # class shares after sampling
    weight = counts ** -loss_power
    weight[-2] *= middle
    weight[1] *= second
    weight = weight / (share * weight).sum()
    return weight[levels].float(), draw[levels] / draw[levels].sum(), share * weight


def recall(predicted, target):
    return torch.stack([(predicted[target == k] == k).float().mean() for k in range(classes())])


def fit(job):
    arm, seed, output = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    _, levels, _, _ = run.STATE["tiers"][SCHEME]
    extra, setup = extras(arm), ARMS[arm]
    select_views(arm)
    assert cf.ARMS[setup.model][1] == cf.ARMS[MODEL][1], "the extra features are shared"
    validation = torch.tensor(cf.STATE["indices"]["validation"])
    train = torch.tensor(cf.STATE["ranking_indices" if setup.nonpositive else "indices"]["train"])
    cf.RECIPE.update(dropout=setup.dropout, pose_jitter=setup.jitter)
    hlgauss = histogram(setup)
    to_tiers = hlgauss.tier_matrix(run.STATE["tiers"][SCHEME][0].cutoffs) if hlgauss else None
    weight, draw, prior = balancing(levels[train], *setup[:3], setup.second)
    groups = None
    if setup.context_batch:
        assert not setup.sampling_power, "context batches draw every action once"
        assert setup.hlgauss or not setup.rank, "the ranking loss needs the HL-Gauss dB prediction"
        owner = cf.STATE["context_of"][train]
        order = torch.argsort(owner, stable=True)
        groups = list(order.split(torch.bincount(owner)[owner.unique()].tolist()))  # positions in train per context
    jitter = pose_jitter.sampler(run.jitter_state(), ARMS[arm][3]) if ARMS[arm][3] else None
    step = 0
    model = cf.build(setup.model, cf.STATE["views"].shape[-1], extra.shape[1], len(hlgauss.centers) if hlgauss else classes())
    if hlgauss:
        targets = hlgauss.targets(cf.STATE["gains"][train])
        # The bin prior the loss sees: training actions in proportion to how often they are drawn and their weight.
        prior = targets.mean(0) if setup[:3] == (0., 0., 1.) and setup.second == 1. else (
            (draw * weight)[:, None] * targets).sum(0) / (draw * weight).sum()
    with torch.no_grad():
        model.head[-1].bias.copy_(prior.log())
    recipe = dict(cf.RECIPE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    started = time.monotonic()
    for epoch in range(1, recipe["epochs"] + 1):
        model.train()
        total = 0.
        if groups is not None:
            parts = context_batches(groups, recipe["batch"], generator)
        else:
            order = (torch.multinomial(draw, len(train), replacement=True, generator=generator) if ARMS[arm][1]
                     else torch.randperm(len(train), generator=generator))
            parts = order.split(recipe["batch"])
        for part in parts:
            batch = train[part]
            step += 1
            scores = cf.logits(model, batch, extra, jitter.rotations(seed, step)[0] if jitter else None, setup.noise)
            if hlgauss:
                loss = hlgauss(scores, cf.STATE["gains"][batch], weight[part])
                if setup.rank:
                    loss = loss + setup.rank * listwise(hlgauss.predict_db(scores), cf.STATE["gains"][batch],
                                                        cf.STATE["context_of"][batch])
            else:
                losses = F.cross_entropy(scores, levels[batch], reduction="none", label_smoothing=recipe["smoothing"])
                loss = (losses * weight[part]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip"])
            optimizer.step()
            total += float(loss) * len(batch)
        model.eval()
        with torch.no_grad():
            probabilities = cf.logits(model, validation, extra).softmax(1)
            if hlgauss:
                probabilities = probabilities @ to_tiers
        rps = float(ranked_probability_score(probabilities, levels[validation]))
        predicted = probabilities.argmax(1)
        scheduler.step(rps)
        history.append({"arm": arm, "seed": seed, "epoch": epoch, "train_loss": total / len(train), "val_rps": rps,
                        "val_top1": float((predicted == levels[validation]).float().mean()),
                        "val_macro_top1": float(recall(predicted, levels[validation]).mean())})
        if rps < best:
            best, best_epoch = rps, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    folder = output / arm
    folder.mkdir(parents=True, exist_ok=True)
    study.write_csv(folder / f"seed{seed}-epochs.csv", history)
    torch.save({"arm": arm, "scheme": SCHEME, "seed": seed, "model": best_state, "best_epoch": best_epoch,
                "recipe": recipe}, folder / f"seed{seed}.pt")
    return arm, seed, best_epoch, best, time.monotonic() - started


@torch.no_grad()
def score(arm, split, paths, scheme, merge=False, hlgauss=None, head=MODEL):
    """With merge, a six-class model is scored on the five positive tiers without its lowest class."""
    calibration, levels, _, _ = run.STATE["tiers"][scheme]
    extra = extras(arm)
    select_views(arm)
    count = len(calibration.cutoffs) + 1
    model = cf.build(head, cf.STATE["views"].shape[-1], extra.shape[1], len(hlgauss.centers) if hlgauss else count + merge).eval()
    rows = torch.tensor(cf.STATE["indices"][split])
    target = levels[rows]
    ranked = torch.tensor(cf.STATE["ranking_indices"][split])
    samples, gains = [cf.STATE["samples"][i] for i in ranked], cf.STATE["gains"][ranked]
    scored = torch.isin(ranked, rows)
    per_seed, hits, rankings, confusion = [], [], [], torch.zeros(count, count)
    for path in paths:
        checkpoint = torch.load(path, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        logits = cf.logits(model, ranked, extra)
        if merge:
            logits = logits[:, 1:]
        decibel = hlgauss.predict_db(logits) if hlgauss else None
        if hlgauss:
            logits = (logits.softmax(1) @ hlgauss.tier_matrix(calibration.cutoffs)).clamp_min(1e-12).log()
        everything = decode_probabilities(logits, calibration.representatives)
        if hlgauss:
            everything = everything._replace(expected_tier=decibel, expected_gain_db=decibel)
        prediction = type(everything)(*(v[scored] for v in everything))
        metrics = classification_metrics([cf.STATE["samples"][i] for i in rows], prediction, cf.STATE["gains"][rows], target)
        ranking = classification_metrics(samples, everything, gains, levels[ranked])
        metrics.update({k: ranking[k] for k in ("within_context_spearman", "selection_regret_db")})
        top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
        in_top2 = (top2 == target[:, None]).any(1).float()
        per_tier = torch.stack([(prediction.tier[target == k] == k).float().mean() for k in range(count)])
        per_seed.append({"split": split, "arm": arm, "scheme": scheme, "seed": checkpoint["seed"],
                         "best_epoch": checkpoint["best_epoch"], **{k: metrics[k] for k in KEYS if k in metrics},
                         "macro_top1": float(per_tier.mean()),
                         "mae_db": float((everything.expected_gain_db - gains).abs().mean()),
                         **{f"tier{k}_top1": float(per_tier[k]) for k in range(count)},
                         **{f"tier{k}_top2": float(in_top2[target == k].mean()) for k in range(count)}})
        hits.append((prediction.tier == target).numpy())
        rankings.append(study.per_object_ranking(samples, everything.expected_tier.numpy(), gains.numpy()))
        confusion += torch.bincount(count * target + prediction.tier, minlength=count ** 2).reshape(count, count) / len(paths)
    return per_seed, (np.mean(hits, 0), rankings, target.numpy()), confusion


def main():
    global SCHEME, ARMS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="balance")
    parser.add_argument("--six-class", type=Path, default=HERE / "output/balanced-tiers-20261220")
    parser.add_argument("--control", type=Path, default=HERE / "output/middle-tier-jitter-20261220/jitter")
    parser.add_argument("--regularize", type=Path, default=HERE / "output/regularize-hlgauss-20261220")
    parser.add_argument("--combined", type=Path, default=HERE / "output/hlgauss-combined-20261220")
    parser.add_argument("--reference", type=Path, default=HERE / "output/context-first-full")
    parser.add_argument("--candidates", type=Path, default=HERE.parents[1] / "data/fastgs-ijkl-full/candidate-dinov3.pt",
                        help="candidate_dinov3.py output, for --experiment candview")
    parser.add_argument("--synthetic-candidates", action="store_true", help="noise instead of --candidates")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    SCHEME, ARMS = EXPERIMENTS[args.experiment]
    cf.RECIPE["epochs"] = args.epochs
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, _ = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples))
    everything = indices
    if SCHEME == "quarter5":
        indices = {k: [i for i in v if gains[i] > 0] for k, v in everything.items()}
    run.STATE["tiers"] = {SCHEME: run.tiers(gains, indices["train"], SCHEME),
                          "dynamic": run.tiers(gains, everything["train"], "dynamic")}
    run.STATE["indices"] = everything  # the reference features were standardized on all training actions
    rows = sorted(i for part in everything.values() for i in part)
    compare_runs.TOKENS = run.DATA / "tokens-v3.pt"
    features = argparse.Namespace(tokens=compare_runs.TOKENS, lvsm_features=run.DATA / "lvsm-features.pt", synthetic=False)
    run.STATE["blocks"], _, _ = run.feature_blocks(features, samples, rows)
    compare_runs.context_state(samples, everything, gains, rows, False)
    features = cf.extra_features(MODEL)  # standardized on all training actions, as in the reference runs
    cf.extra_features = lambda arm: features
    cf.STATE.update(indices=indices, ranking_indices=everything)
    checks = None
    if any(p.candidate for p in ARMS.values()):
        import candidate_view
        make = candidate_view.synthetic if args.synthetic_candidates else candidate_view.build
        CANDIDATE["block"], checks = make(samples, rows, everything["train"], compare_runs.TOKENS, args.candidates)
        print("candidate view", json.dumps(checks), flush=True)
    if any(p[3] for p in ARMS.values()):
        state = run.jitter_state()
        for radius in sorted({p[3] for p in ARMS.values()} - {0.}):
            cap = pose_jitter.sampler(state, radius).limits.mean() * 57.2958
            print(f"jitter {radius:g} lattice radii: cap {cap:.2f} deg on average", flush=True)

    levels = run.STATE["tiers"][SCHEME][1]
    counts = {k: torch.bincount(levels[v], minlength=classes()).tolist() for k, v in indices.items()}
    shares = {a: [round(float(x), 4) for x in balancing(levels[indices["train"]], *p[:3], p.second)[2]] for a, p in ARMS.items()}
    (args.output / "protocol.json").write_text(json.dumps({
        "model": MODEL, "data": str(run.DATA), "cutoffs": run.PRESET_CUTOFFS[SCHEME], "class_counts": counts,
        "arms": {a: p._asdict() for a, p in ARMS.items()}, "effective_class_shares": shares, "recipe": cf.RECIPE,
        "seeds": run.SEEDS, "checkpoint_metric": "validation RPS",
        **({"candidate_view": {**checks, "path": str(args.candidates)}} if checks else {})}, indent=1) + "\n")
    print("class counts", counts, "\neffective shares", shares, flush=True)

    torch.set_num_threads(1)
    jobs = [(a, s, args.output) for a in ARMS for s in run.SEEDS if not (args.output / a / f"seed{s}.pt").is_file()]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            print("{}/seed{} best_epoch={} val_rps={:.5f} ({:.0f}s)".format(*future.result()), flush=True)
    torch.set_num_threads(4)

    by_seed, summary, deltas = [], [], []
    for split in ("validation", "test"):
        scenes = np.array([samples[i].scene_id for i in indices[split]])
        objects = sorted(set(scenes))
        owner = np.searchsorted(objects, scenes)
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        results = {}
        jobs = [(a, SCHEME, [args.output / a / f"seed{s}.pt" for s in run.SEEDS]) for a in ARMS]
        pairs = [(a, "plain") for a in ARMS if a != "plain" and "plain" in ARMS]
        if args.experiment == "regularize":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            pairs = [(a, "control") for a in ARMS]
        losses = {a: histogram(p) for a, p in ARMS.items()}
        if args.experiment == "hlgauss":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            for a in ("hlgauss", "drop.4_noise.5"):
                jobs.append((a, SCHEME, [args.regularize / a / f"seed{s}.pt" for s in run.SEEDS]))
                losses[a] = histogram(EXPERIMENTS["regularize"][1][a])
            pairs = [(a, b) for a in ARMS for b in ("control", "hlgauss", "drop.4_noise.5")]
            pairs += [("hl_reg_wide", "hl_reg"), ("hl_reg_wide_all", "hl_reg_wide")]
        heads = {a: p.model for a, p in ARMS.items()}
        if args.experiment == "hlbalance":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            jobs.append(("x1.5_jitter", SCHEME, [args.control.parent / "x1.5_jitter" / f"seed{s}.pt" for s in run.SEEDS]))
            for a in ("hl_reg", "hl_reg_wide"):
                jobs.append((a, SCHEME, [args.combined / a / f"seed{s}.pt" for s in run.SEEDS]))
                losses[a] = histogram(EXPERIMENTS["hlgauss"][1][a])
            pairs = [("hl_reg_bal", "hl_reg"), ("hl_reg_wide_bal", "hl_reg_wide"), ("hl_reg_bal", "control"),
                     ("hl_reg_wide_bal", "control"), ("hl_reg_bal", "x1.5_jitter"), ("hl_reg_wide_bal", "x1.5_jitter")]
        if args.experiment == "attention":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            jobs.append(("hl_reg_wide", SCHEME, [args.combined / "hl_reg_wide" / f"seed{s}.pt" for s in run.SEEDS]))
            losses["hl_reg_wide"] = histogram(EXPERIMENTS["hlgauss"][1]["hl_reg_wide"])
            jobs.append(("attn_reference", "dynamic",
                         [args.reference / "ctx_attn_da3/dynamic/checkpoints" / f"seed{s}.pt" for s in run.SEEDS]))
            heads["attn_reference"] = "ctx_attn_da3"
            pairs = [("attn_control", "control"), ("attn_hl_reg_wide", "hl_reg_wide"),
                     ("attn_hl_reg_wide", "attn_control"), ("hl_reg_wide", "control")]
        if args.experiment == "backbone":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            jobs.append(("hl_reg_wide", SCHEME, [args.combined / "hl_reg_wide" / f"seed{s}.pt" for s in run.SEEDS]))
            losses["hl_reg_wide"] = histogram(EXPERIMENTS["hlgauss"][1]["hl_reg_wide"])
            pairs = [("hl_reg_wide_da3", "hl_reg_wide"), ("hl_reg_wide_da3", "control")]
        if args.experiment == "candview":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            jobs.append(("hl_reg_wide", SCHEME, [args.combined / "hl_reg_wide" / f"seed{s}.pt" for s in run.SEEDS]))
            losses["hl_reg_wide"] = histogram(EXPERIMENTS["hlgauss"][1]["hl_reg_wide"])
            pairs = [("hl_reg_wide_cand", "hl_reg_wide"), ("hl_reg_wide_cand", "control")]
        if args.experiment == "rank":
            jobs.append(("control", SCHEME, [args.control / f"seed{s}.pt" for s in run.SEEDS]))
            jobs.append(("hl_reg_wide", SCHEME, [args.combined / "hl_reg_wide" / f"seed{s}.pt" for s in run.SEEDS]))
            losses["hl_reg_wide"] = histogram(EXPERIMENTS["hlgauss"][1]["hl_reg_wide"])
            pairs = [(a, "hl_reg_wide") for a in ARMS] + [("hl_rank1", "hl_ctxbatch"), ("hl_rank3", "hl_ctxbatch"),
                                                           ("hl_rank3", "hl_rank1")]
        if args.experiment == "middle":
            jobs.append(("sixclass", SCHEME, [args.six_class / "plain" / f"seed{s}.pt" for s in run.SEEDS]))
            pairs += [(a, "sixclass") for a in ARMS]
            pairs += [(a, "jitter") for a in ARMS if a.endswith("_jitter")] + [("x2_jitter", "x2")]
        jobs.append(("reference", "dynamic", [args.reference / MODEL / "dynamic/checkpoints" / f"seed{s}.pt" for s in run.SEEDS]))
        for arm, scheme, paths in jobs:
            rows_, results[arm], confusion = score(arm, split, paths, scheme, merge=arm == "sixclass",
                                                   hlgauss=losses.get(arm), head=heads.get(arm, MODEL))
            by_seed += rows_
            summary.append({"split": split, "arm": arm, "scheme": scheme,
                            **{k: float(np.mean([r[k] for r in rows_])) for k in rows_[0] if k not in ("split", "arm", "scheme", "seed")},
                            **{f"{k}_seed_sd": float(np.std([r[k] for r in rows_], ddof=1)) for k in KEYS}})
            np.savetxt(args.output / f"confusion-{arm}-{split}.csv", confusion.numpy(), fmt="%.1f", delimiter=",")
        references = [(a, "attn_reference" if p.model == "ctx_attn_da3" else "reference") for a, p in ARMS.items()]
        for new, ref in [*pairs, *references]:
            for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
                per_object = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in results[x][1]]) for o in objects}
                              for x in (ref, new)]
                deltas.append((split, new, ref, metric, *study.bootstrap_delta(objects, *per_object, draws)))
            if ref.endswith("reference"):
                continue
            difference, target = results[new][0] - results[ref][0], results[new][2]
            # Class sums per object, so accuracy and macro accuracy are recomputed in every draw.
            sums, sizes = np.zeros((2, len(objects), classes()))
            np.add.at(sums, (owner, target), difference)
            np.add.at(sizes, (owner, target), 1)
            for metric, reduce in (("accuracy", lambda a, b: a.sum(-1) / b.sum(-1)),
                                   ("macro_top1", lambda a, b: np.nanmean(a / np.where(b, b, np.nan), -1))):
                boot = reduce(sums[draws].sum(1), sizes[draws].sum(1))
                deltas.append((split, new, ref, metric, reduce(sums.sum(0), sizes.sum(0)), *np.quantile(boot, (.025, .975))))
    names = ("split", "new", "reference", "metric", "delta", "low", "high")
    deltas = [dict(zip(names, (*d[:4], *map(float, d[4:])))) for d in deltas]
    study.write_csv(args.output / "by_seed.csv", by_seed)
    study.write_csv(args.output / "summary.csv", summary)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    for row in summary:
        row = {k: v for k, v in row.items() if not k.endswith("_seed_sd")}
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))
    for d in deltas:
        print(f"{d['split'][:4]} {d['new']:14s} - {d['reference']:9s} {d['metric']:24s} {d['delta']:+.4f} "
              f"[{d['low']:+.4f}, {d['high']:+.4f}] {'*' if d['low'] > 0 or d['high'] < 0 else ''}")


if __name__ == "__main__":
    main()
