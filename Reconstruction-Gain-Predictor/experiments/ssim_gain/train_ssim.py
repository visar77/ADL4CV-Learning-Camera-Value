"""The two best models of per_view_gain trained on the SSIM gain instead of the PSNR gain.

  mean         the SSIM gain averaged over the 14 test views (hl_reg_wide)
  views_poses  the 14 single SSIM gains, one query per test camera
  mean_linear  control: mean with evenly spaced bins, as for PSNR

Head, inputs, regularization, seeds and epochs are those of per_view_gain/train_views.py. What SSIM changes:
  - Gains span orders of magnitude (median .004, largest .12), so the HL-Gauss bins are evenly spaced in
    asinh(gain / .001): linear around zero, logarithmic above. The decoded prediction is an SSIM gain again.
  - Checkpoints and learning rate follow the error of the predicted average gain on that scale (I/J). In plain SSIM
    units a few actions with large gains would decide.
  - Every action trains, also those with a gain <= 0, because the tiers have a zero tier.
Tier boundaries enter neither the loss nor the checkpoint choice, so tiers.py scores all variants on the same fits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import ssim_labels  # sets the import paths

import torch

import run
import train_views as tv
from src.models.hlgauss import ContinuousHLGaussLoss

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "per_view_gain/output/inputs.pt"
SCALE = .001
ARMS = {"mean": tv.Arm(False, False, -3., 6.), "views_poses": tv.Arm(True, True, -5., 6.5),  # bin range, asinh scale
        "mean_linear": tv.Arm(False, False, -.01, .13)}


def stretch(gains):
    return torch.asinh(gains / SCALE)


class AsinhHLGaussLoss(ContinuousHLGaussLoss):
    """HL-Gauss with bins evenly spaced in asinh(gain / SCALE); gains go in and come out unscaled."""

    def targets(self, gains):
        return super().targets(stretch(gains))

    def predict_db(self, logits):
        return (logits.softmax(-1) * self.centers.sinh() * SCALE).sum(-1)

    def tier_matrix(self, cutoffs):
        return super().tier_matrix(stretch(cutoffs))


def histogram(arm):
    if arm == ARMS["mean_linear"]:
        return ContinuousHLGaussLoss(280, arm.low, arm.high, sigma=.0006)  # 1.2 bins, as in every other arm
    return AsinhHLGaussLoss(round((arm.high - arm.low) / .1), arm.low, arm.high)


def selection_error(prediction, gains):
    return float((stretch(prediction.mean(1)) - stretch(gains)).abs().mean())


def prepare():
    """Fill tv.D with the PSNR experiment's inputs and the SSIM labels. Returns the PSNR gains of the average."""
    tv.prepare(INPUTS)
    labels = torch.load(ssim_labels.FILE, weights_only=True)
    if labels["identity"] != tv.D["identity"]:
        raise ValueError(f"{ssim_labels.FILE} was made for other actions.")
    psnr = tv.D["gains"]
    tv.D.update(single=labels["gains"], gains=labels["gains"].mean(1), trained=tv.D["ranked"]["train"])
    tv.ARMS, tv.histogram, tv.selection_error = ARMS, histogram, selection_error
    return psnr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=HERE / "output/run")
    parser.add_argument("--epochs", type=int, default=tv.RECIPE["epochs"])
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--only", nargs=2, metavar=("ARM", "SEED"), help="one fit in this process, with --threads")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    prepare()
    protocol = json.dumps(dict(arms={a: v._asdict() for a, v in ARMS.items()}, scale=SCALE, seeds=run.SEEDS,
                               recipe={**tv.RECIPE, "epochs": args.epochs}, trained=len(tv.D["trained"]),
                               selection="validation MAE of asinh(average gain / scale)"), indent=1, default=str)
    saved = args.output / "protocol.json"
    if saved.is_file() and saved.read_text() != protocol:
        raise ValueError(f"{args.output} was trained with other settings.")
    saved.write_text(protocol)
    jobs = [(a, s, args.output, args.epochs) for a in sorted(ARMS, key=lambda a: not ARMS[a].poses) for s in run.SEEDS
            if not (args.output / a / f"seed{s}.pt").is_file()]
    print(f"{len(tv.D['trained'])} training actions, {len(jobs)} fits", flush=True)
    if args.only:
        limit = torch.set_num_threads
        limit(args.threads)
        torch.set_num_threads = lambda n: None  # tv.fit asks for one thread
        for job in jobs:
            if [job[0], str(job[1])] == args.only:
                print("{} seed {}: best epoch {}, validation error {:.4f} ({:.0f} s)".format(*tv.fit(job)), flush=True)
        return
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(tv.fit, j) for j in jobs]):
            print("{} seed {}: best epoch {}, validation error {:.4f} ({:.0f} s)".format(*future.result()), flush=True)


if __name__ == "__main__":
    main()
