"""Saved models on the two inference sets of the Hub (10 objects of test cohort L, 30 contexts). No training.

  sphere   every other camera of the usual 100-camera lattice is a candidate (85-98 per context), 3k steps from the base
  full     new renders on a 300-camera lattice, ten candidates per context, base and candidates trained 30k steps from scratch
  cohort   reference: the ten usual candidates of cohort L in the same 30 contexts as sphere, features from the GPU cache

Values are means over contexts, then objects, then seeds 77-79. Intervals: bootstrap over the ten objects.
Redundant candidates (0 dB by definition, 60 in full) are left out, as in every earlier table.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "ssim_gain"), str(HERE.parent / "per_view_gain")]

import ssim_labels  # sets the import paths and the complete-data folder

import numpy as np
import torch

import fisherrf_compare as fc
import projection
import run
import train_ssim as ts
import train_views as tv
from src.features.hull import HULL_COLUMNS
from experiments.fastgs_extended_data import study
from src.data.batches import collate_cameras
from src.models.classifier import GainTiers
from src.utils.file_io import atomic_save

ROOT = HERE.parents[1]
SETS = ROOT / "data/inference-sets"
EXPERIMENTS = HERE.parent
PSNR_RUN, SSIM_RUN = EXPERIMENTS / "per_view_gain/output/run", EXPERIMENTS / "ssim_gain/output"
MODELS = {  # name: (checkpoints, arm, histogram, trained on)
    "views_poses": (PSNR_RUN / "views_poses", tv.ARMS["views_poses"], tv.histogram, "PSNR"),
    "mean": (PSNR_RUN / "mean", tv.ARMS["mean"], tv.histogram, "PSNR"),
    "hl_reg_wide": (tv.SAVED, tv.ARMS["mean"], tv.histogram, "PSNR"),
    "ssim_views_poses": (SSIM_RUN / "run/views_poses", ts.ARMS["views_poses"], ts.histogram, "SSIM"),
    "ssim_mean": (SSIM_RUN / "run/mean", ts.ARMS["mean"], ts.histogram, "SSIM"),
    "ssim_listnet": (SSIM_RUN / "listnet/average_x3", ts.ARMS["views_poses"], ts.histogram, "SSIM"),
}
RULES = ("farthest camera", "unseen hull surface", "random")
METRICS = ("spearman", "regret", "picked", "best", "average", "percentile", "top1", "mae", "bias")
PAIRS = (("views_poses", "mean"), ("views_poses", "farthest camera"), ("views_poses", "unseen hull surface"), ("views_poses", "random"),
         ("mean", "farthest camera"))


def labels(samples, root):
    """[n, 14] PSNR and SSIM gains per test view; the PSNR average is checked against the manifest."""
    out, cache = {m: np.empty((len(samples), 14), np.float32) for m in ("PSNR", "SSIM")}, {}
    for i, s in enumerate(samples):
        path = root / "results" / s.scene_id / s.experiment_id / "results.json"
        if path not in cache:
            cache[path] = json.loads(path.read_text())
        for m in out:
            out[m][i] = ssim_labels.scores(cache[path], s.candidate_id, m) - ssim_labels.scores(cache[path], "base", m)
    error = np.abs(out["PSNR"].mean(1) - run.signed_gains(samples).numpy()).max()
    if error > 1e-3:
        raise ValueError(f"Per-view gains and manifest differ by {error:.1e} dB.")
    return out


def group(samples):
    return np.unique([f"{s.scene_id}\x1f{s.experiment_id}" for s in samples], return_inverse=True)


def view_features(cache, contexts, projections, width=15):
    """[C, 15, 201]: projected view tokens; the last nine columns (poses) are filled in by train_views.outputs."""
    out = torch.zeros(len(contexts), width, 201)
    offsets, part = cache["context_view_offsets"], projections["views"]
    for i, c in enumerate(contexts):
        a, b = int(offsets[c]), int(offsets[c + 1])
        raw = projection.project([cache[f"context_view_tokens{s}"][a:b, -1].float() for s in projection.SUFFIX.values()], part["parts"])
        out[i, :b - a, :192] = (raw - part["mean"]) / part["std"]
    return out


def inputs(samples, tokens, view_cache, view_action, projections):
    """Model inputs in the layout of per_view_gain/output/inputs.pt. view_action: sample key -> action key in view_cache."""
    index = {k: j for j, k in enumerate(tokens["keys"])}
    row = torch.tensor([index[tokens["action_keys"][k]] for k in map(run_key, samples)])
    part = projections["extra"]
    geometry = torch.cat((tokens["hull"][row], tokens["geometry"][row]), 1).float()
    blocks = [tokens["visible"][row, 0].float(), tokens["visible"][row, 1].float(),
              tokens["context_tokens"][tokens["context_index"][row], -1].float()]
    extra = (torch.cat((geometry, projection.project(blocks, part["parts"])), 1) - part["mean"]) / part["std"]
    names, owner = group(samples)
    first = [int(np.flatnonzero(owner == c)[0]) for c in range(len(names))]
    view_index = {k: j for j, k in enumerate(view_cache["keys"])}
    contexts = [int(view_cache["context_index"][view_index[view_cache["action_keys"][view_action(samples[i])]]]) for i in first]
    cameras = collate_cameras(samples)
    mask = cameras["mask"]
    if mask.shape[1] != 15:
        raise ValueError("Expected contexts of up to 15 views.")
    return dict(extra=extra, context_of=torch.from_numpy(owner), view_mask=mask[first],
                views=view_features(view_cache, contexts, projections), hull=tokens["hull"][row],
                jitter=dict(mask=mask, context_poses=cameras["context_poses"].reshape(len(samples), -1, 4, 4),
                            candidate_pose=cameras["candidate_pose"].reshape(-1, 4, 4)))


def run_key(s):
    return f"{s.scene_id}\x1f{s.experiment_id}\x1f{s.candidate_id}"


def predict(state, cameras):
    """{model: [seeds, n] predicted average gain}."""
    tv.D.clear()
    tv.D.update(state, cameras=cameras)
    rows, out = torch.arange(len(state["extra"])), {}
    for name, (folder, arm, histogram, _) in MODELS.items():
        loss = histogram(arm)
        model, seeds = tv.build(arm, len(loss.centers)), []
        for seed in run.SEEDS:
            model.load_state_dict(torch.load(folder / f"seed{seed}.pt", weights_only=True)["model"])
            seeds.append(tv.predict(arm, model, loss, rows).mean(1).numpy())
        out[name] = np.stack(seeds)
    return out


def ranks(x):
    return (x[:, None] > x[None]).sum(1) + .5 * (x[:, None] == x[None]).sum(1)


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    return np.corrcoef(a, b)[0, 1] if a.std() and b.std() else 0.  # all tied: ranks nothing


def context_metrics(score, gains, cutoffs=None):
    """METRICS of one context; tiers and errors only for scores that are gains in dB."""
    if score is None:  # expected values of a random pick
        return [0., gains.max() - gains.mean(), gains.mean(), gains.max(), gains.mean(), .5, np.nan, np.nan, np.nan]
    top = gains[score == score.max()]  # expected values over tied top candidates
    pick = top.mean()
    row = [spearman(score, gains), gains.max() - pick, pick, gains.max(), gains.mean(),
           np.mean([((gains < t).sum() + .5 * ((gains == t).sum() - 1)) / (len(gains) - 1) for t in top])]
    if cutoffs is None:
        return [*row, np.nan, np.nan, np.nan]
    level = lambda x: np.searchsorted(cutoffs, x)
    return [*row, (level(score) == level(gains)).mean(), np.abs(score - gains).mean(), (score - gains).mean()]


def evaluate(samples, state, predictions, gains, metric, cutoffs):
    """{method: [contexts, METRICS]} (mean over seeds) and the context names."""
    names, owner = group(samples)
    rules = {"farthest camera": fc.farthest(samples), "random": None,
             "unseen hull surface": state["hull"][:, HULL_COLUMNS.index("novel_surface_fraction")].numpy()}
    out = {}
    for name, seeds in [*predictions.items(), *((k, v if v is None else v[None]) for k, v in rules.items())]:
        cuts = cutoffs if name in MODELS and MODELS[name][3] == metric else None
        out[name] = np.stack([[np.mean([context_metrics(s[owner == c], gains[owner == c], cuts) for s in seeds], 0)
                               if seeds is not None else context_metrics(None, gains[owner == c])
                               for c in range(len(names))]])[0]
    return names, out


def by_object(names, values):
    scenes = np.array([n.split("\x1f")[0] for n in names])
    return np.stack([np.nanmean(values[scenes == o], 0) for o in np.unique(scenes)])


def main():
    torch.set_num_threads(8)
    projections = torch.load(projection.FILE, weights_only=True)
    corpus = torch.load(run.DATA / "tokens-v3.pt", mmap=True, weights_only=True)
    train = torch.load(projection.INPUTS, mmap=True, weights_only=True)
    ssim = torch.load(ssim_labels.FILE, weights_only=True)["gains"].mean(1)
    cutoffs = {m: GainTiers.fit(g[torch.tensor(train["ranked"]["train"])]).cutoffs.numpy()
               for m, g in (("PSNR", train["gains"]), ("SSIM", ssim))}
    print("dynamic tiers:", {m: c.round(4).tolist() for m, c in cutoffs.items()})

    data = {}
    for name in ("sphere", "full"):
        if not (HERE / f"output/tokens-{name}/tokens.pt").is_file():
            print(f"{name}: no features yet, skipped")
            continue
        samples = run.load_actions(SETS / name / "view14.jsonl")
        data[name] = samples, labels(samples, SETS / name), torch.load(HERE / f"output/tokens-{name}/tokens.pt", weights_only=True)
    contexts = {tuple(k.split("\x1f")[:2]) for k in map(run_key, data["sphere"][0])}
    corpus_samples = [s for s in run.load_actions(run.DATA / "view14.jsonl") if (s.scene_id, s.experiment_id) in contexts]
    source = ROOT / "data/fastgs-all/hf/fastgs-new100-l-20261212/current"
    data["cohort"] = corpus_samples, labels(corpus_samples, source), corpus
    any_action = {(s.scene_id, s.experiment_id): run_key(s) for s in corpus_samples}
    same_context = lambda s: any_action[s.scene_id, s.experiment_id]

    rows, deltas, per_context, saved, states = [], [], [], {}, {}
    for name, (samples, gains, tokens) in data.items():
        shared = name != "full"  # the sphere contexts are those of the corpus: view tokens from the GPU cache
        state = inputs(samples, tokens, corpus if shared else tokens, same_context if shared else run_key, projections)
        states[name] = state, predict(state, train["cameras"])
        saved[name] = dict(keys=[run_key(s) for s in samples], **{m: torch.from_numpy(g) for m, g in gains.items()},
                           predictions={k: torch.from_numpy(v) for k, v in states[name][1].items()})
        for metric in ("PSNR", "SSIM"):
            names, results = evaluate(samples, state, states[name][1], gains[metric].mean(1), metric, cutoffs[metric])
            objects = {k: by_object(names, v) for k, v in results.items()}
            draws = np.random.default_rng(77).integers(10, size=(10000, 10))
            for k, v in objects.items():
                row = dict(set=name, metric=metric, method=k, **dict(zip(METRICS, np.nanmean(v, 0) if k != "random" else v.mean(0))))
                for m in ("spearman", "regret"):
                    boot = v[draws, METRICS.index(m)].mean(1)
                    row[f"{m}_low"], row[f"{m}_high"] = np.quantile(boot, (.025, .975))
                rows.append(row)
            prefix = "ssim_" if metric == "SSIM" else ""
            for a, b in PAIRS:
                a, b = (prefix + x if prefix + x in MODELS else x for x in (a, b))
                for m in ("spearman", "regret"):
                    d = (objects[a] - objects[b])[:, METRICS.index(m)]
                    low, high = np.quantile(d[draws].mean(1), (.025, .975))
                    deltas.append(dict(set=name, metric=metric, new=a, reference=b, value=m, delta=d.mean(), low=low, high=high))
            for k, v in results.items():
                per_context += [dict(set=name, metric=metric, method=k, object=n.split("\x1f")[0], experiment=n.split("\x1f")[1],
                                     **dict(zip(METRICS, r))) for n, r in zip(names, v)]
    out = HERE / "output"
    study.write_csv(out / "summary.csv", rows)
    study.write_csv(out / "paired_deltas.csv", deltas)
    study.write_csv(out / "per_context.csv", per_context)
    atomic_save(saved, out / "scores.pt")

    # The cohort candidates are also in sphere, with other reconstructions of base and candidate: label repeats and a feature check.
    camera = lambda s: (s.scene_id, s.experiment_id, tuple(np.round(s.candidate_pose, 4)))
    sphere = {camera(s): i for i, s in enumerate(data["sphere"][0])}
    match = np.array([sphere[camera(s)] for s in corpus_samples])
    _, owner = group(corpus_samples)
    noise = []
    for metric in ("PSNR", "SSIM"):
        a, b = data["cohort"][1][metric].mean(1), data["sphere"][1][metric].mean(1)[match]
        pairs = [(a[owner == c], b[owner == c]) for c in range(30)]
        noise.append(dict(metric=metric, candidates=len(a), spearman=np.mean([spearman(x, y) for x, y in pairs]),
                          regret=np.mean([x.max() - x[y.argmax()] for x, y in pairs] + [y.max() - y[x.argmax()] for x, y in pairs]),
                          mean_abs_difference=np.abs(a - b).mean()))
    study.write_csv(out / "label_repeats.csv", noise)
    gap = [dict(model=k, max_abs=np.abs(states["cohort"][1][k] - states["sphere"][1][k][:, match]).max(),
                mean_abs=np.abs(states["cohort"][1][k] - states["sphere"][1][k][:, match]).mean()) for k in MODELS]
    study.write_csv(out / "feature_check.csv", gap)
    reference = torch.load(PSNR_RUN / "scores.pt", weights_only=True)
    where = {k: j for j, k in enumerate(np.array(reference["identity"])[reference["ranked"]["test"]])}
    test = torch.tensor([where[run_key(s)] for s in corpus_samples])
    replay = max(np.abs(reference["scores"][f"test/{a}/{seed}"][test].mean(1).numpy() - states["cohort"][1][a][n]).max()
                 for a in ("views_poses", "mean") for n, seed in enumerate(run.SEEDS))
    print(f"cohort predictions against the saved test scores: largest difference {replay:.1e} dB")
    if replay > 1e-3:
        raise ValueError("The rebuilt inputs do not reproduce the saved predictions.")

    for r in rows:
        print(f"{r['set']:7s}{r['metric']:5s}{r['method']:21s}" + " ".join(f"{m} {r[m]:.4f}" for m in METRICS)
              + f"  rho [{r['spearman_low']:.3f}, {r['spearman_high']:.3f}] regret [{r['regret_low']:.4f}, {r['regret_high']:.4f}]")
    for d in deltas:
        print(f"{d['set']:7s}{d['metric']:5s}{d['new']:17s}- {d['reference']:20s}{d['value']:9s}{d['delta']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]")
    for table in (noise, gap):
        for r in table:
            print({k: (v if isinstance(v, (str, int)) else round(float(v), 5)) for k, v in r.items()})


if __name__ == "__main__":
    main()
