"""Random hyperparameter search for the pose-only relative-pose set encoder on the I/J/K/L split.

Every configuration is fitted with seeds 77-79 for both cutoff schemes (fixed, dynamic) on the
train sweeps; checkpoints are chosen by validation RPS (as in run.py) and configurations are ranked
by mean validation (I/J) top-1. Test cohorts K/L are scored only for the selected configuration per
scheme and for the run.py default (trial 0), and the per-class error plots are drawn on test.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "fastgs_six_class_head_capacity"))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch import nn

from src.data import pose_jitter
import run
from experiments.fastgs_extended_data import study
from plot_class_errors import plot, summarize
from src.models.classifier import classification_loss, decode_probabilities, ranked_probability_score
from src.models.heads import FeatureGainHead, PoseGainHead
from src.utils.scoring import classification_metrics
from train import SCHEDULER_OPTIONS, fit_classifier

EPOCHS = 100


class NoWriter:
    def add_scalar(self, *_):
        pass

SEARCH_SEED = 20261217
SPACE = dict(lr=(1e-3, 3e-3, 1e-2), weight_decay=(.01, .1), smoothing=(0., .05, .1, .2), batch=(64, 128, 256),
             dropout=(0., .1, .2, .3), width=(16, 32, 64, 128), relation=(16, 32, 64), layers=(1, 2))


@dataclass(frozen=True)
class Trial:
    lr: float = 3e-3
    weight_decay: float = .1
    smoothing: float = .1
    batch: int = 128
    dropout: float = .2
    width: int = 32
    relation: int = 16
    layers: int = 1

    @property
    def key(self):
        return "-".join(f"{k}{v:g}" for k, v in asdict(self).items())


DEFAULT = Trial()  # the recipe run.py uses for the pose arm


def trials(count):
    rng, out = random.Random(SEARCH_SEED), [DEFAULT]
    while len(out) < count:
        t = Trial(**{k: rng.choice(v) for k, v in SPACE.items()})
        if t not in out:
            out.append(t)
    return out


def build(t):
    """PoseGainHead with a configurable pose-encoder width (16 in the shared class)."""
    head = PoseGainHead(0, t.dropout, t.width, t.layers, output_dim=6)
    if t.relation != 16:
        dim = head.pose_encoder[0].in_features
        summary = 2 * t.relation + 1
        head.pose_encoder = nn.Sequential(nn.Linear(dim, t.relation), nn.GELU())
        head.pose_gain = nn.Linear(summary, 6, bias=False)
        head.correction = FeatureGainHead(summary, t.dropout, t.width, t.layers, output_dim=6)
    return head


def fit(job):
    t, scheme, seed, output = job
    data, _ = run.prepare("pose", scheme)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = build(t)
    with torch.no_grad():
        model.correction[-1].bias.copy_(data["log_prior"])

    def loss(logits, levels):
        if not model.training:
            return ranked_probability_score(logits.softmax(dim=1), levels)
        return classification_loss(logits, levels, "softmax-ce", label_smoothing=t.smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **SCHEDULER_OPTIONS)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (output / "logs" / f"seed{seed}.log").open("w") as log, redirect_stdout(log):
        state, epoch, rps, _ = fit_classifier(
            model, data["features"], data["levels"], run.STATE["indices"]["train"], run.STATE["indices"]["validation"],
            optimizer=optimizer, scheduler=scheduler, loss_fn=loss, epochs=EPOCHS, batch_size=t.batch,
            generator=torch.Generator().manual_seed(seed), writer=NoWriter(),
            epoch_inputs=run.jittered_epochs(data["features"], seed))
    model.load_state_dict(state)
    metrics = evaluate(model.eval(), scheme, "validation")[0]
    if not np.isclose(metrics["rps"], rps, rtol=0, atol=1e-6):
        raise ValueError(f"{t.key}/{scheme}/{seed} did not reproduce its validation RPS.")
    (output / "checkpoints").mkdir(exist_ok=True)
    torch.save({"trial": asdict(t), "scheme": scheme, "seed": seed, "model": state, "best_epoch": epoch},
               output / "checkpoints" / f"seed{seed}.pt")
    return job, {"best_epoch": epoch, "seconds": time.monotonic() - started, **metrics}


@torch.no_grad()
def evaluate(model, scheme, split):
    data, _ = run.prepare("pose", scheme)
    rows = run.STATE["indices"][split]
    levels = data["levels"][rows]
    prediction = decode_probabilities(model(data["features"][rows]), data["calibration"].representatives)
    metrics = classification_metrics([run.STATE["samples"][i] for i in rows], prediction, run.STATE["gains"][rows], levels)
    ranked = prediction.probabilities.argsort(dim=1, descending=True, stable=True)
    errors = np.column_stack(((ranked[:, 0] != levels).numpy(), ~(ranked[:, :2] == levels[:, None]).any(1).numpy()))
    keep = ("accuracy", "top2_accuracy", "rps", "within_context_spearman", "selection_regret_db")
    return {k: float(metrics[k]) for k in keep}, errors, prediction.expected_tier.numpy()


def score_test(t, scheme, output):
    rows = run.STATE["indices"]["test"]
    samples = [run.STATE["samples"][i] for i in rows]
    per_seed, errors, rankings = [], [], []
    for seed in run.SEEDS:
        model = build(t)
        model.load_state_dict(torch.load(output / "checkpoints" / f"seed{seed}.pt", weights_only=True)["model"])
        metrics, e, expected = evaluate(model.eval(), scheme, "test")
        per_seed.append(metrics)
        errors.append(e)
        rankings.append(study.per_object_ranking(samples, expected, run.STATE["gains"][rows].numpy()))
    return {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}, np.mean(errors, axis=0), rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=HERE / "output/pose-search-20261217")
    parser.add_argument("--trials", type=int, default=48)
    parser.add_argument("--workers", type=int, default=14)
    pose_jitter.add_option(parser)
    args = parser.parse_args()
    pose_jitter.check_resume(args.output, args.pose_jitter)
    run.POSE_JITTER = args.pose_jitter
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    samples = run.load_actions(run.DATA / "view14.jsonl")
    indices, split = run.split_indices(samples)
    gains = run.signed_gains(samples)
    run.STATE.update(samples=samples, indices=indices, gains=gains, pose=run.classifier_inputs(samples),
                     blocks={"pose": None})
    run.STATE["tiers"] = {s: run.tiers(gains, indices["train"], s) for s in run.SCHEMES}
    if run.POSE_JITTER:
        run.jitter_state()  # before the workers fork
    space = trials(args.trials)
    (args.output / "protocol.json").write_text(json.dumps({
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "split_rule": split["rule"],
        "labels": "view14", "search_seed": SEARCH_SEED, "space": SPACE, "default": asdict(DEFAULT),
        "trials": [asdict(t) for t in space], "seeds": run.SEEDS, "pose_jitter": run.POSE_JITTER, "epochs": EPOCHS, "loss": "softmax-ce",
        "scheduler": SCHEDULER_OPTIONS, "checkpoint_metric": "validation RPS",
        "selection": "mean validation top-1 over seeds (I/J)",
        "cutoffs": {s: run.STATE["tiers"][s][0].cutoffs.tolist() for s in run.SCHEMES},
    }, indent=1) + "\n")
    torch.set_num_threads(1)

    jobs = [(t, s, seed, args.output / "trials" / s / t.key) for t in space for s in run.SCHEMES for seed in run.SEEDS]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for n, future in enumerate(as_completed([pool.submit(fit, j) for j in jobs]), 1):
            (t, s, seed, _), row = future.result()
            results[t, s, seed] = row
            print(f"[{n}/{len(jobs)}] {s} {t.key} seed={seed} val top1={row['accuracy']:.4f}", flush=True)

    table = []
    for i, t in enumerate(space):
        for s in run.SCHEMES:
            rows = [results[t, s, seed] for seed in run.SEEDS]
            table.append({"trial": i, "scheme": s, **asdict(t),
                          **{f"val_{k}": float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seconds"},
                          "val_top1_seed_sd": float(np.std([r["accuracy"] for r in rows], ddof=1))})
    study.write_csv(args.output / "trials.csv", table)

    test_rows = run.STATE["indices"]["test"]
    test_samples = [samples[i] for i in test_rows]
    objects = sorted({s.scene_id for s in test_samples})
    object_of = np.array([s.scene_id for s in test_samples])
    draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
    counts = np.array([(object_of == o).sum() for o in objects])
    plots = args.output / "class_errors"
    plots.mkdir(exist_ok=True)
    summary, deltas, chosen = [], [], {}
    for s in run.SCHEMES:
        ranked = sorted((r for r in table if r["scheme"] == s), key=lambda r: -r["val_accuracy"])
        best = space[ranked[0]["trial"]]
        chosen[s] = asdict(best)
        scored = {}
        for name, t in (("default", DEFAULT), ("tuned", best)):
            metrics, errors, rankings = score_test(t, s, args.output / "trials" / s / t.key)
            scored[name] = (errors, rankings)
            val = next(r for r in table if r["scheme"] == s and r["trial"] == space.index(t))
            summary.append({"scheme": s, "model": name, "trial": space.index(t), **asdict(t),
                            **{f"val_{k}": val[f"val_{k}"] for k in ("accuracy", "top2_accuracy", "rps",
                                                                       "within_context_spearman", "selection_regret_db")},
                            **{f"test_{k}": v for k, v in metrics.items()}})
            levels = run.STATE["tiers"][s][1][test_rows].numpy()
            class_rows = summarize(levels, object_of, errors)
            with (plots / f"pose_{name}-{s}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(class_rows[0]))
                writer.writeheader()
                writer.writerows(class_rows)
            cutoffs = run.STATE["tiers"][s][0].cutoffs.tolist()
            edges = [f"{c:.2f}".rstrip("0").rstrip(".") for c in cutoffs]
            hyper = (f"lr {t.lr:g}, wd {t.weight_decay:g}, smoothing {t.smoothing:g}, batch {t.batch}, dropout {t.dropout:g}, "
                     f"width {t.width}×{t.layers}, pose width {t.relation}")
            plot(class_rows, plots, len(objects), run.SEEDS,
                 overall_accuracy={"top1": 100 * metrics["accuracy"], "top2": 100 * metrics["top2_accuracy"]},
                 tier_labels=["≤ 0"] + [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + [f"> {edges[-1]}"],
                 model_label=f"Pose encoder ({'tuned on I/J' if name == 'tuned' else 'default recipe'})",
                 training_details=[("Settings", hyper),
                                   ("Boundaries", f"{s}: {', '.join(f'{c:.3g}' for c in cutoffs)} dB  ·  "
                                                  "labels: mean PSNR gain over 14 test views")],
                 dataset="Test cohorts K + L", filename=f"pose_{name}-{s}", formats=("png",))
        (new_e, new_r), (ref_e, ref_r) = scored["tuned"], scored["default"]
        for m, metric in enumerate(("accuracy", "top2_accuracy")):
            diff = np.array([((ref_e[object_of == o, m]) - new_e[object_of == o, m]).sum() for o in objects])
            boot = diff[draws].sum(1) / counts[draws].sum(1)
            deltas.append({"scheme": s, "comparison": "tuned - default", "metric": metric,
                           "delta": float(diff.sum() / counts.sum()), "paired_object_95_low": float(np.quantile(boot, .025)),
                           "paired_object_95_high": float(np.quantile(boot, .975))})
        for k, metric in enumerate(("within_context_spearman", "selection_regret_db")):
            per = lambda rs: {o: np.nanmean([r[o][k] if o in r else np.nan for r in rs]) for o in objects}
            d, lo, hi = study.bootstrap_delta(objects, per(ref_r), per(new_r), draws)
            deltas.append({"scheme": s, "comparison": "tuned - default", "metric": metric, "delta": d,
                           "paired_object_95_low": lo, "paired_object_95_high": hi})
    study.write_csv(args.output / "summary.csv", summary)
    study.write_csv(args.output / "paired_deltas.csv", deltas)
    (args.output / "selected.json").write_text(json.dumps(chosen, indent=1) + "\n")
    for row in summary + deltas:
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    print(f"Finished in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
