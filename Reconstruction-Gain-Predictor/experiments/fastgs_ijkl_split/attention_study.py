"""Does self-attention over the per-view pose tokens help once it has capacity and training time?

In run.py the attention arms (pose_*_attn) were within noise of their pooling-only twins, but
the token arms pick their checkpoint after 4-27 epochs, so a zero-initialized attention block
hardly trains. This study removes both limits:

Stage A, pose only. The tuned pose-search recipe per scheme (output/pose-search-20261217/
selected.json), 200 epochs, with and without two attention blocks of 4 heads:
  wide          pooling only
  wide_attn     2 x ViewSelfAttention before pooling
Stage B, pose_da3 features with the stage-A pose encoder (and attention) loaded from the
same seed and scheme and frozen; pose_gain and the correction MLP train with the run.py recipe
(lr 3e-3, wd 0.1, smoothing 0.1, batch 128, dropout 0.2, width 32, 100 epochs):
  da3_xfer       frozen encoder from wide
  da3_xfer_attn  frozen encoder + attention from wide_attn

Seeds 77-79, checkpoints by validation RPS, validation = I/J, test = K/L. Paired object
bootstraps compare each attention variant with its pooling-only twin.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from src.data import pose_jitter
import run
from experiments.fastgs_extended_data import study
from src.models.classifier import classification_loss, decode_probabilities, ranked_probability_score
from src.models.heads import PoseGainHead
from src.utils.scoring import classification_metrics
from train import SCHEDULER_OPTIONS, fit_classifier

# output/pose-search-20261217/selected.json
TUNED = {"fixed": dict(lr=3e-3, weight_decay=.01, smoothing=0., batch=128, dropout=.3, width=128, relation=64, layers=2),
         "dynamic": dict(lr=1e-3, weight_decay=.1, smoothing=.2, batch=256, dropout=0., width=128, relation=32, layers=2)}
TOKEN_RECIPE = dict(lr=3e-3, weight_decay=.1, smoothing=.1, batch=128, dropout=.2, width=32, layers=1)
ATTENTION = dict(attention_layers=2, attention_heads=4)
STAGE_A = {"wide": False, "wide_attn": True}
STAGE_B = {"da3_xfer": "wide", "da3_xfer_attn": "wide_attn"}  # variant -> stage-A source
EPOCHS = {"A": 200, "B": 100}
PAIRS = (("wide_attn", "wide"), ("da3_xfer_attn", "da3_xfer"))


def build(variant, scheme, dim):
    tuned = TUNED[scheme]
    attention = ATTENTION if variant in ("wide_attn", "da3_xfer_attn") else {}
    recipe = tuned if variant in STAGE_A else TOKEN_RECIPE
    return PoseGainHead(dim, recipe["dropout"], recipe["width"], recipe["layers"], output_dim=6,
                        relation_width=tuned["relation"], **attention)


def inputs(variant, scheme):
    return run.prepare("pose" if variant in STAGE_A else "pose_da3", scheme)


def fit(job):
    variant, scheme, seed, output = job
    data, dim = inputs(variant, scheme)
    recipe = TUNED[scheme] if variant in STAGE_A else TOKEN_RECIPE
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = build(variant, scheme, dim)
    with torch.no_grad():
        model.correction[-1].bias.copy_(data["log_prior"])
    if variant in STAGE_B:
        source = torch.load(output.parent.parent / STAGE_B[variant] / scheme / "checkpoints" / f"seed{seed}.pt",
                            weights_only=True)["model"]
        frozen = [k for k in source if k.startswith(("pose_encoder.", "view_attention."))]
        missing = model.load_state_dict({k: source[k] for k in frozen}, strict=False).unexpected_keys
        assert not missing, missing
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name not in frozen)

    def loss(logits, levels):
        if not model.training:
            return ranked_probability_score(logits.softmax(dim=1), levels)
        return classification_loss(logits, levels, "softmax-ce", label_smoothing=recipe["smoothing"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (output / "logs" / f"seed{seed}.log").open("w") as log, redirect_stdout(log):
        state, epoch, rps, _ = fit_classifier(
            model, data["features"], data["levels"], run.STATE["indices"]["train"], run.STATE["indices"]["validation"],
            optimizer=optimizer, scheduler=scheduler, loss_fn=loss,
            epochs=EPOCHS["A" if variant in STAGE_A else "B"], batch_size=recipe["batch"],
            generator=torch.Generator().manual_seed(seed), writer=NoWriter(),
            epoch_inputs=run.jittered_epochs(data["features"], seed))
    (output / "checkpoints").mkdir(exist_ok=True)
    torch.save({"variant": variant, "scheme": scheme, "seed": seed, "model": state, "best_epoch": epoch},
               output / "checkpoints" / f"seed{seed}.pt")
    return job, {"best_epoch": epoch, "val_rps": rps, "seconds": time.monotonic() - started}


class NoWriter:
    def add_scalar(self, *_):
        pass


@torch.no_grad()
def score(variant, scheme, split, output):
    data, dim = inputs(variant, scheme)
    model = build(variant, scheme, dim).eval()
    rows = run.STATE["indices"][split]
    samples = [run.STATE["samples"][i] for i in rows]
    gains, levels = run.STATE["gains"][rows], data["levels"][rows]
    per_seed, hits, rankings = [], [], []
    for seed in run.SEEDS:
        checkpoint = torch.load(output / "checkpoints" / f"seed{seed}.pt", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        prediction = decode_probabilities(model(data["features"][rows]), data["calibration"].representatives)
        metrics = classification_metrics(samples, prediction, gains, levels)
        top2 = prediction.probabilities.argsort(dim=1, descending=True, stable=True)[:, :2]
        hits.append(torch.stack((prediction.tier == levels, (top2 == levels[:, None]).any(1))).numpy())
        rankings.append(study.per_object_ranking(samples, prediction.expected_tier.numpy(), gains.numpy()))
        per_seed.append({"variant": variant, "scheme": scheme, "split": split, "seed": seed,
                         "best_epoch": checkpoint["best_epoch"], **{k: float(metrics[k]) for k in KEYS}})
    return per_seed, np.mean(hits, axis=0), rankings


KEYS = ("accuracy", "top2_accuracy", "rps", "within_context_spearman", "selection_regret_db")


def run_jobs(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            (v, s, seed, _), row = future.result()
            print(f"{v}/{s} seed={seed} best_epoch={row['best_epoch']} val_rps={row['val_rps']:.5f} "
                  f"({row['seconds']:.0f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--lvsm-features", type=Path, default=run.ROOT / "data/fastgs-ijkl/lvsm-features.pt")
    parser.add_argument("--workers", type=int, default=12)
    pose_jitter.add_option(parser)
    args = parser.parse_args()
    pose_jitter.check_resume(args.output, args.pose_jitter)
    run.POSE_JITTER = args.pose_jitter
    args.synthetic = False
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, split = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples))
    run.STATE["tiers"] = {s: run.tiers(gains, indices["train"], s) for s in run.SCHEMES}
    if run.POSE_JITTER:
        run.jitter_state()  # before the workers fork
    rows = sorted(i for part in indices.values() for i in part)
    run.STATE["blocks"], _, provenance = run.feature_blocks(args, samples, rows)
    (args.output / "protocol.json").write_text(json.dumps({
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "split_rule": split["rule"],
        "tuned": TUNED, "token_recipe": TOKEN_RECIPE, "attention": ATTENTION, "epochs": EPOCHS,
        "scheduler": SCHEDULER_OPTIONS, "seeds": run.SEEDS, "pose_jitter": run.POSE_JITTER, "checkpoint_metric": "validation RPS",
        "tokens": provenance,
    }, indent=1, default=str) + "\n")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    def todo(variants):
        jobs = [(v, s, seed, args.output / v / s) for v in variants for s in run.SCHEMES for seed in run.SEEDS]
        return [j for j in jobs if not (j[3] / "checkpoints" / f"seed{j[2]}.pt").is_file()]

    run_jobs(todo(STAGE_A), args.workers)
    run_jobs(todo(STAGE_B), args.workers)

    per_seed, summary, deltas = [], [], []
    for split_name in ("validation", "test"):
        part = [samples[i] for i in indices[split_name]]
        objects = sorted({s.scene_id for s in part})
        positions = {o: [p for p, s in enumerate(part) if s.scene_id == o] for o in objects}
        counts = np.array([len(positions[o]) for o in objects])
        draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
        results = {}
        for v in (*STAGE_A, *STAGE_B):
            for s in run.SCHEMES:
                seeds, hits, rankings = score(v, s, split_name, args.output / v / s)
                per_seed.extend(seeds)
                results[v, s] = hits, rankings
                summary.append({"split": split_name, "variant": v, "scheme": s,
                                **{k: float(np.mean([r[k] for r in seeds])) for k in (*KEYS, "best_epoch")},
                                "accuracy_seed_sd": float(np.std([r["accuracy"] for r in seeds], ddof=1))})
        for new, ref in PAIRS:
            for s in run.SCHEMES:
                comparison = f"{new} - {ref} ({s})"
                for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
                    per_object = [{o: np.nanmean([r[o][k] if o in r else np.nan for r in results[v, s][1]])
                                   for o in objects} for v in (ref, new)]
                    d, lo, hi = study.bootstrap_delta(objects, *per_object, draws)
                    deltas.append({"split": split_name, "comparison": comparison, "metric": metric,
                                   "delta": d, "low": lo, "high": hi})
                for m, metric in enumerate(("accuracy", "top2_accuracy")):
                    diff = np.array([(results[new, s][0][m, positions[o]] - results[ref, s][0][m, positions[o]]).sum()
                                     for o in objects])
                    boot = diff[draws].sum(1) / counts[draws].sum(1)
                    deltas.append({"split": split_name, "comparison": comparison, "metric": metric,
                                   "delta": float(diff.sum() / counts.sum()),
                                   "low": float(np.quantile(boot, .025)), "high": float(np.quantile(boot, .975))})
    study.write_csv(args.output / "by_seed.csv", per_seed)
    study.write_csv(args.output / "summary.csv", summary)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    for row in summary:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    for row in deltas:
        if row["split"] == "test":
            mark = "*" if row["low"] > 0 or row["high"] < 0 else ""
            print(f"{row['comparison']:34s} {row['metric']:24s} {row['delta']:+.4f} "
                  f"[{row['low']:+.4f}, {row['high']:+.4f}] {mark}", flush=True)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
