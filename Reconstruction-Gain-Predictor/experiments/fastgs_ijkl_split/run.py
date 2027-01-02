"""Gain-tier arms on the cohort split (train = other sweeps, validation = I/J, test = K/L).

Labels: PSNR gain averaged over all 14 test views (view14.jsonl). Six classes, each arm
fitted twice: fixed cutoffs (0, .5, 1, 1.5, 2 dB) and dynamic cutoffs (zero plus quantiles of
the positive training gains, GainTiers.fit). Seeds 77–79, 32-unit heads, checkpoint by
validation RPS, as in the earlier studies.

Arms (an arm runs only if its features cover every action; otherwise it is listed as skipped):
  pose              relative-pose set encoder
  lvsm              MLP 768-32 on the LVSM candidate embedding (--lvsm-features)
  pose_lvsm         pose encoder + the LVSM embedding in its correction MLP (cv_fusion "fusion")
  pose_hull, pose_da3, da3, pose_texture, pose_da3_texture   DA3 token cache (--tokens), see src/features/loading.py
  pose_dino, pose_lvsmtok, pose_all                          extra backbones in the token cache
  pose_attn, pose_da3_attn, pose_dino_attn, pose_lvsmtok_attn
                    the arm without _attn plus one self-attention block over the per-view pose
                    tokens before pooling (PoseGainHead attention_layers=1)

Accuracy is not comparable between fixed and dynamic cutoffs (different classes); the
within-context Spearman and selection regret are measured on the true gains and are.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.data import pose_jitter
from src.features import loading
from experiments.fastgs_extended_data import study
from experiments.fastgs_six_class_head_capacity import run as baseline
from lvsm_features import FeatureStore
from src.data.gain_rules import CUTOFFS
from src.data.records import signed_gains
from src.data.splits import load_actions
from src.models.classifier import GainTiers, decode_probabilities
from src.models.heads import PoseGainHead
from src.utils.scoring import classification_metrics, classifier_inputs

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("FASTGS_IJKL_DATA", ROOT / "data/fastgs-ijkl"))  # e.g. data/fastgs-ijkl-full
FIXED = (0., .5, 1., 1.5, 2.)
PRESET_CUTOFFS = {"fixed": FIXED, "quarter": (0., .25, .5, 1., 1.5),
                  "quarter5": (.25, .5, 1., 1.5),  # quarter, quarter5: balanced_tiers.py, before 2027-01-02
                  "rules": CUTOFFS}  # the classes to use, src/data/gain_rules.py
SCHEMES = ("fixed", "dynamic")
TOKEN_ARMS = ("pose_hull", "pose_da3", "da3", "pose_texture", "pose_da3_texture")
EXTRA_ARMS = {"pose_dino": "dinov3", "pose_lvsmtok": "lvsm"}
ATTENTION_ARMS = {"pose_attn": "pose", "pose_da3_attn": "pose_da3", "pose_dino_attn": "pose_dino",
                  "pose_lvsmtok_attn": "pose_lvsmtok"}  # arm -> arm whose features it reuses
ARMS = ("pose", "lvsm", "pose_lvsm", *TOKEN_ARMS, *EXTRA_ARMS, "pose_all", *ATTENTION_ARMS)
UNTOKENIZED = ("pose", "pose_attn", "lvsm", "pose_lvsm")  # arms that run without the token cache
COMPARE = ("pose", "lvsm", "pose_da3")
SEEDS = (77, 78, 79)
STATE = {}
POSE_JITTER = pose_jitter.DEFAULT  # lattice radii, arms with camera inputs only


def split_indices(samples):
    split = json.loads((DATA / "split.json").read_text())
    sweep = split["sweep_by_object"]
    out = defaultdict(list)
    for i, s in enumerate(samples):
        name = sweep[s.scene_id]
        out["validation" if name in split["validation_sweeps"] else "test" if name in split["test_sweeps"]
            else "train"].append(i)
    return dict(out), split


def jitter_state():
    """Cameras for the pose jitter, built once. Call it before forking workers."""
    if "jitter" not in STATE:
        split = json.loads((DATA / "split.json").read_text())
        STATE["jitter"] = pose_jitter.lattice_state(STATE["samples"], split["sweep_by_object"], ROOT / "data/fastgs-all/hf")
    return STATE["jitter"]


def jittered_epochs(features, seed):
    if not POSE_JITTER:
        return None
    return pose_jitter.epoch_inputs(jitter_state(), features, STATE["indices"]["train"], POSE_JITTER, seed)


def tiers(gains, training, scheme):
    cutoffs = gains.new_tensor(PRESET_CUTOFFS[scheme]) if scheme in PRESET_CUTOFFS else GainTiers.fit(gains[training]).cutoffs.float()
    levels = GainTiers(cutoffs, gains.new_empty(0)).levels(gains)
    train_levels = levels[training]
    counts = torch.bincount(train_levels, minlength=len(cutoffs) + 1)
    if (counts == 0).any():
        raise ValueError(f"A {scheme} tier has no training actions.")
    reps = torch.stack([gains[training][train_levels == k].mean() for k in range(len(counts))])
    prior = counts.float() + .5
    return GainTiers(cutoffs, reps), levels, (prior / prior.sum()).log(), counts.tolist()


def feature_blocks(args, samples, rows):
    """Raw feature blocks per arm and the reasons for arms that cannot run."""
    blocks, skipped = {"pose": None, "pose_attn": None}, {}
    try:
        blocks["lvsm"] = FeatureStore(args.lvsm_features).matrix(samples)
        blocks["pose_lvsm"] = blocks["lvsm"]  # pose encoder + LVSM embedding in its correction MLP
    except (ValueError, FileNotFoundError) as error:
        skipped["lvsm"] = skipped["pose_lvsm"] = str(error)
    if args.tokens is None and not args.synthetic:
        skipped.update({a: "no --tokens cache" for a in ARMS if a not in UNTOKENIZED})
        return blocks, skipped, {}
    names = ("dinov3", "lvsm")
    d, provenance = None, {}
    for extra in (names, ("lvsm",), ("dinov3",), ()):
        try:
            d, provenance = loading.load_da3(args.tokens, samples, rows, args.synthetic, extra)
            break
        except (ValueError, KeyError) as error:
            reason = str(error)
            if "misses" in reason:
                skipped.update({a: reason for a in ARMS if a not in UNTOKENIZED})
                return blocks, skipped, {}
    if d is None:
        skipped.update({a: reason for a in ARMS if a not in UNTOKENIZED})
        return blocks, skipped, {}
    training = STATE["indices"]["train"]
    geometry = torch.cat((d["hull"], d["geometry"]), 1)
    tokens = loading.pca(loading.token_blocks(d, "da3"), training)
    blocks.update(pose_hull=geometry, pose_da3=torch.cat((geometry, tokens), 1), da3=torch.cat((geometry, tokens), 1),
                  pose_texture=d["texture"], pose_da3_texture=torch.cat((geometry, tokens, d["texture"]), 1))
    present = [n for n in names if f"visible_{n}" in d]
    reduced = {n: loading.pca(loading.token_blocks(d, n), training) for n in present}
    for arm, n in EXTRA_ARMS.items():
        if n in reduced:
            blocks[arm] = torch.cat((geometry, reduced[n]), 1)
        else:
            skipped[arm] = f"token cache has no {n} tokens"
    if reduced:
        blocks["pose_all"] = torch.cat((geometry, tokens, *reduced.values()), 1)
    else:
        skipped["pose_all"] = "token cache has no extra backbones"
    for arm, base in ATTENTION_ARMS.items():
        if base in blocks:
            blocks[arm] = blocks[base]
        elif base in skipped:
            skipped[arm] = skipped[base]
    STATE["hull"] = d["hull"]
    return blocks, skipped, provenance


def prepare(arm, scheme):
    calibration, levels, log_prior, _ = STATE["tiers"][scheme]
    training = STATE["indices"]["train"]
    raw = STATE["blocks"][arm]
    if raw is None:
        features, dim = STATE["pose"], 0
        center, std = features.new_zeros(0), features.new_ones(0)
    else:
        center, std = raw[training].mean(0), raw[training].std(0, unbiased=False).clamp_min(1e-5)
        features, dim = (raw - center) / std, raw.shape[1]
        if arm.startswith("pose"):
            features = torch.cat((features, STATE["pose"]), 1)
    data = dict(features=features, center=center, std=std, levels=levels, gains=STATE["gains"], calibration=calibration,
                log_prior=log_prior, model_kind=arm, upper_inclusive=True)
    return data, dim


def build(arm, dim, classes=6):
    if arm in ("lvsm", "da3"):
        return baseline.build_head(dim, (32,), classes)
    return PoseGainHead(dim, baseline.DROPOUT, 32, output_dim=classes, attention_layers=int(arm in ATTENTION_ARMS))


def run_fit(job):
    arm, scheme, seed, output = job
    data, dim = prepare(arm, scheme)
    baseline.DATA.clear()
    baseline.DATA.update(data, samples=STATE["samples"], indices=STATE["indices"])
    baseline.build_study_head = lambda _widths: build(arm, dim)
    torch.set_num_threads(1)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    jitter = jittered_epochs(data["features"], seed) if arm.startswith("pose") else None
    return job, baseline.fit((32,), seed, output, epoch_inputs=jitter)


@torch.no_grad()
def score(arm, scheme, split, output):
    data, dim = prepare(arm, scheme)
    head = build(arm, dim).eval()
    rows = STATE["indices"][split]
    samples = [STATE["samples"][i] for i in rows]
    gains, levels = STATE["gains"][rows], data["levels"][rows]
    per_seed, hits, rankings = [], [], []
    for seed in SEEDS:
        state = torch.load(output / "checkpoints" / f"mlp-32-seed{seed}.pt", map_location="cpu", weights_only=True)
        head.load_state_dict(state["model"])
        prediction = decode_probabilities(head(data["features"][rows]), data["calibration"].representatives)
        metrics = classification_metrics(samples, prediction, gains, levels)
        top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
        hit = torch.stack((prediction.tier == levels, (top2 == levels[:, None]).any(1))).numpy()
        per_tier = [hit[0, (levels == t).numpy()].mean() for t in range(6)]
        metrics.update(macro_top1=float(np.mean(per_tier)), **{f"tier{t}_top1": float(p) for t, p in enumerate(per_tier)})
        hits.append(hit)
        rankings.append(study.per_object_ranking(samples, prediction.expected_tier.numpy(), gains.numpy()))
        per_seed.append({"arm": arm, "scheme": scheme, "split": split, "seed": seed, **metrics})
    return per_seed, np.mean(hits, axis=0), rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", default="view14", choices=("view14", "corner8"))
    parser.add_argument("--lvsm-features", type=Path, default=ROOT / "data/fastgs-all/features.pt")
    parser.add_argument("--tokens", type=Path, help="tokens.pt from src/features/tokens.py covering every action")
    parser.add_argument("--synthetic", action="store_true", help="Noise token features (pipeline check only)")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--workers", type=int, default=12)
    pose_jitter.add_option(parser)
    args = parser.parse_args()
    global POSE_JITTER
    POSE_JITTER = args.pose_jitter
    pose_jitter.check_resume(args.output, POSE_JITTER)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    samples = load_actions(DATA / f"{args.labels}.jsonl")
    indices, split = split_indices(samples)
    gains = signed_gains(samples)
    STATE.update(samples=samples, indices=indices, gains=gains, pose=classifier_inputs(samples))
    STATE["tiers"] = {scheme: tiers(gains, indices["train"], scheme) for scheme in SCHEMES}
    rows = sorted(i for part in indices.values() for i in part)
    blocks, skipped, provenance = feature_blocks(args, samples, rows)
    wanted = [a for a in args.arms.split(",") if a]
    arms = [a for a in wanted if a in blocks]
    skipped = {a: skipped.get(a, "not available") for a in wanted if a not in blocks}
    STATE["blocks"] = blocks
    if POSE_JITTER:
        jitter_state()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sizes = {k: [len({samples[i].scene_id for i in v}), len(v)] for k, v in indices.items()}
    (args.output / "protocol.json").write_text(json.dumps({
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "labels": args.labels,
        "split_rule": split["rule"], "split_sizes_objects_actions": sizes, "arms": arms, "skipped": skipped,
        "cutoffs": {s: STATE["tiers"][s][0].cutoffs.tolist() for s in SCHEMES},
        "train_class_counts": {s: STATE["tiers"][s][3] for s in SCHEMES},
        "seeds": SEEDS, "epochs": baseline.EPOCHS, "batch_size": baseline.BATCH, "label_smoothing": baseline.SMOOTHING,
        "dropout": baseline.DROPOUT, "pca_dim": loading.PCA_DIM, "pose_jitter": POSE_JITTER, "checkpoint_metric": "validation RPS",
        "lvsm_features": str(args.lvsm_features), "tokens": provenance,
    }, indent=1, default=str) + "\n")
    print(json.dumps({"sizes": sizes, "arms": arms, "skipped": skipped,
                      "cutoffs": {s: [round(c, 4) for c in STATE["tiers"][s][0].cutoffs.tolist()] for s in SCHEMES}},
                     indent=1), flush=True)

    jobs = [(a, s, seed, args.output / a / s) for a in arms for s in SCHEMES for seed in SEEDS]
    jobs = [j for j in jobs if not (j[3] / "checkpoints" / f"mlp-32-seed{j[2]}.pt").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(run_fit, job) for job in jobs]):
            (a, s, seed, _), row = future.result()
            print(f"{a}/{s} seed={seed} val top1={row['accuracy']:.4f} epoch={row['best_epoch']}", flush=True)

    per_seed, summary, deltas = [], [], []
    for split_name in ("validation", "test"):
        rows_ = indices[split_name]
        part = [samples[i] for i in rows_]
        objects = sorted({s.scene_id for s in part})
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        positions = defaultdict(list)
        for p, s in enumerate(part):
            positions[s.scene_id].append(p)
        results = {}
        for a in arms:
            for s in SCHEMES:
                seeds, hits, rankings = score(a, s, split_name, args.output / a / s)
                per_seed.extend(seeds)
                results[a, s] = (hits, rankings)
                row = {"split": split_name, "arm": a, "scheme": s}
                for key in ("accuracy", "top2_accuracy", "macro_top1", "rps", "within_context_spearman",
                            "selection_regret_db", *(f"tier{t}_top1" for t in range(6))):
                    row[key] = float(np.mean([r[key] for r in seeds]))
                row["accuracy_seed_sd"] = float(np.std([r["accuracy"] for r in seeds], ddof=1))
                summary.append(row)
        if "hull" in STATE:
            gains_ = gains[rows_].numpy()
            for name in loading.HEURISTICS:
                ranking = study.per_object_ranking(part, STATE["hull"][rows_, loading.HULL_COLUMNS.index(name)].numpy(), gains_)
                summary.append({"split": split_name, "arm": f"heuristic:{name}", "scheme": "-",
                                "within_context_spearman": float(np.nanmean([v[0] for v in ranking.values()])),
                                "selection_regret_db": float(np.mean([v[1] for v in ranking.values()]))})

        def object_metric(rankings, k):
            return {o: np.nanmean([r[o][k] if o in r else np.nan for r in rankings]) for o in objects}

        pairs = [((a, "dynamic"), (a, "fixed")) for a in arms]
        pairs += [((a, s), (ref, s)) for s in SCHEMES for ref in COMPARE if ref in arms for a in arms if a != ref]
        pairs += [((a, s), (base, s)) for s in SCHEMES for a, base in ATTENTION_ARMS.items()
                  if a in arms and base in arms and base not in COMPARE]
        counts = np.array([len(positions[o]) for o in objects])
        for new, ref in pairs:
            for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
                d, lo, hi = study.bootstrap_delta(objects, object_metric(results[ref][1], k),
                                                  object_metric(results[new][1], k), draws)
                deltas.append({"split": split_name, "comparison": f"{new[0]}/{new[1]} - {ref[0]}/{ref[1]}",
                               "metric": metric, "delta": d, "paired_object_95_low": lo, "paired_object_95_high": hi})
            if new[1] == ref[1]:  # accuracy deltas only within the same classes
                for m, metric in enumerate(("accuracy", "top2_accuracy")):
                    h_new, h_ref = results[new][0], results[ref][0]
                    diff = np.array([(h_new[m, positions[o]] - h_ref[m, positions[o]]).sum() for o in objects])
                    boot = diff[draws].sum(1) / counts[draws].sum(1)
                    deltas.append({"split": split_name, "comparison": f"{new[0]}/{new[1]} - {ref[0]}/{ref[1]}",
                                   "metric": metric, "delta": float(diff.sum() / counts.sum()),
                                   "paired_object_95_low": float(np.quantile(boot, .025)),
                                   "paired_object_95_high": float(np.quantile(boot, .975))})
    study.write_csv(args.output / "by_seed.csv", per_seed)
    study.write_csv(args.output / "summary.csv", summary)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    for row in summary:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                          if k in ("split", "arm", "scheme", "accuracy", "top2_accuracy", "macro_top1",
                                   "within_context_spearman", "selection_regret_db")}), flush=True)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
