"""Short look (one seed, 30 epochs, I/J only): do angle inputs or test-camera jitter help on unseen test cameras?

Variants of the held-out folds corners -> faces and faces -> corners of heldout_views.py:
  base     views_poses unchanged, retrained with the same short budget
  angles   each test query also gets the angle from the test camera to the candidate, to its three nearest context
           cameras, and how much closer the candidate is than the nearest context camera
  jitter   in training, each batch moves every test camera by up to 10 degrees and rolls it at random about its viewing axis;
           the labels stay those of the original camera (the roll does not change the PSNR, the move does a little)
  both     angles and jitter
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import heldout_views as hv
import train_views as tv

import numpy as np
import torch
from torch import nn

from src.data import pose_jitter
from experiments.fastgs_extended_data import study
from src.utils.geometry import RELATIVE_POSE_DIM
from baselines.per_view.model import TestViewHead, camera_inputs

VARIANTS = {"base": (False, False), "angles": (True, False), "jitter": (False, True), "both": (True, True)}
FOLDS, SEED, CAP, NEAREST = ("corners", "faces"), 77, 10., 3
ANGLES = NEAREST + 2


def test_angles(context, candidate, mask, tests):
    """[B, T, 5] in units of pi. The object is at the origin, so the camera centres give the directions."""
    unit = lambda x: nn.functional.normalize(x[..., :3, 3], dim=-1)
    angle = lambda a, b: (a @ b.transpose(-1, -2)).clamp(-1 + 1e-6, 1 - 1e-6).acos() / torch.pi
    direction = unit(tests).expand(len(mask), -1, 3)
    own = angle(direction, unit(candidate)[:, None])
    seen = angle(direction, unit(context)).masked_fill(~mask[:, None], torch.inf)
    near = seen.sort(-1).values[..., :NEAREST]
    near = torch.where(near.isfinite(), near, near.masked_fill(near.isinf(), 0).amax(-1, keepdim=True))  # two-view contexts
    return torch.cat((own, near, near[..., :1] - own), -1)


def axis_rotation(axis, angle):
    x, y, z = axis.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(-1, 3, 3)
    angle = angle[:, None, None]
    return torch.eye(3) + angle.sin() * k + (1 - angle.cos()) * k @ k


def moved(tests, cap=CAP):
    """Every test camera turned about the object by up to cap degrees (uniform in the cap) and rolled at random."""
    n = len(tests)
    direction = nn.functional.normalize(tests[:, :3, 3], dim=1)
    across = nn.functional.normalize(torch.linalg.cross(direction, torch.randn(n, 3)), dim=1)
    limit = 1 - np.cos(np.radians(cap))
    turn = axis_rotation(across, (1 - limit * torch.rand(n)).acos())
    out = tests.clone()
    out[:, :3, :3] = turn @ axis_rotation(tests[:, :3, 2], 2 * torch.pi * torch.rand(n)) @ tests[:, :3, :3]
    out[:, :3, 3] = (turn @ tests[:, :3, 3, None])[..., 0]
    return out


class AngleHead(TestViewHead):
    def __init__(self, *sizes, width=64, **options):
        super().__init__(*sizes, width=width, **options)
        self.test_query[0] = nn.Linear(2 * RELATIVE_POSE_DIM + ANGLES, width)


def use(variant):
    """Point train_views at the variant's network and camera inputs."""
    angles, jitter = VARIANTS[variant]

    def inputs(state, rows, tests, rotation=None):
        if jitter and rotation is not None:  # a rotation is only passed in training
            tests = moved(tests)
        *others, pose = camera_inputs(state, rows, tests, rotation)
        if angles:
            pose = torch.cat((pose, test_angles(*pose_jitter.jittered_cameras(state, rows, rotation), tests)), -1)
        return *others, pose
    tv.camera_inputs = inputs
    tv.TestViewHead = AngleHead if angles else TestViewHead


def fit(job):
    variant, fold, output, epochs = job
    use(variant)
    return variant, *hv.fit((fold, hv.folds()[fold], SEED, output / variant, epochs))


def report(output):
    rows = torch.tensor(tv.D["ranked"]["validation"])
    scenes = np.array([tv.D["identity"][i].split("\x1f")[0] for i in rows[tv.slates(rows)[:, 0]]])
    objects, owner = np.unique(scenes, return_inverse=True)
    draws = np.random.default_rng(77).integers(len(objects), size=(10000, len(objects)))
    summary, combined = [], {v: torch.zeros(len(rows), tv.VIEWS) for v in VARIANTS}
    for fold in FOLDS:
        held = [k for k in hv.ALL if k not in hv.folds()[fold]]
        means = {}
        for variant in VARIANTS:
            use(variant)
            prediction = hv.predictions([(output / variant / fold / hv.ARM / f"seed{SEED}.pt", hv.ARM)], rows)[0]
            combined[variant][:, held] = prediction[:, held]
            values, r2 = hv.score(prediction, rows, held)
            means[variant] = tv.per_object(values, owner, len(objects)), r2
        closest, _ = hv.score(tv.references(rows)["closest candidate"], rows, held)
        closest[:, 2] = 0.
        means["closest candidate"] = tv.per_object(closest, owner, len(objects)), np.nan
        for name, (values, r2) in means.items():
            row = dict(trained_on=fold, method=name, view_specific_r2=r2)
            for k, metric in enumerate(hv.METRICS[:2]):
                difference = values[:, k] - means["base"][0][:, k]
                low, high = np.quantile(np.nanmean(difference[draws], 1), (.025, .975))
                row.update({metric: np.nanmean(values[:, k]), f"{metric}_minus_base": np.nanmean(difference),
                            f"{metric}_low": low, f"{metric}_high": high})
            summary.append(row)
    at, gains = tv.slates(rows), tv.D["gains"][rows].numpy()
    for name, p in combined.items():
        rho, regret = np.nanmean(tv.per_object(np.stack(tv.ranking(p.mean(1).numpy()[at], gains[at]), 1), owner, len(objects)), 0)
        summary.append(dict(trained_on="average gain", method=name, spearman=rho, regret_db=regret))
    study.write_csv(output / "summary.csv", summary)
    for r in summary:
        line = f"{r['trained_on']:13s}{r['method']:18s} {r['spearman']:.3f} / {r['regret_db']:.3f}"
        if "spearman_low" in r:
            line += (f"  R2 {r['view_specific_r2']:.3f}  minus base {r['spearman_minus_base']:+.3f} [{r['spearman_low']:+.3f}, "
                     f"{r['spearman_high']:+.3f}] / {r['regret_db_minus_base']:+.3f} [{r['regret_db_low']:+.3f}, {r['regret_db_high']:+.3f}]")
        print(line)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=here / "output/angles")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tv.prepare(here / "output/inputs.pt")
    jobs = [(v, f, args.output, args.epochs) for f in FOLDS for v in VARIANTS
            if not (args.output / v / f / hv.ARM / f"seed{SEED}.pt").is_file()]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(fit, j) for j in jobs]):
            print("{}, trained on {} (seed {}, {} actions): best epoch {}, validation MAE {:.4f} dB ({:.0f} s)".format(
                *future.result()), flush=True)
    torch.set_num_threads(8)
    report(args.output)


if __name__ == "__main__":
    main()
