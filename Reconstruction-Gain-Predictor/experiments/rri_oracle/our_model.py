"""Workstation step: our best model (hl_reg_wide) trained on the RRI instead of the PSNR gain -> scores.pt.

Architecture, inputs, regularization, seeds and epochs are those of balanced_tiers.py --experiment hlgauss. Its loss works on
gains between 0 and 8.2 dB, so the RRI is first mapped onto that scale: z-scores per number of base views, as for VIN-NBV,
then the value at the same quantile of the PSNR training gains. The map is monotone within a context, so it keeps
every ranking. Training and checkpoint selection use objects with a valid RRI label (train, and I/J).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "fastgs_ijkl_split"), str(HERE)]

import fisherrf_compare as fc  # sets the import paths and the complete-data folder

import numpy as np
import torch

import balanced_tiers as bt
import context_first as cf
import run
from src.utils.file_io import atomic_save

ARM = "hl_reg_wide"


def on_gain_scale(rri, views, training, gains):
    """The RRI as pseudo gains with the distribution of the positive training gains."""
    z = np.full(len(rri), np.nan)
    for v in np.unique(views):
        fit = rri[training][views[training] == v]
        z[views == v] = (rri[views == v] - fit.mean()) / fit.std()
    known = np.sort(z[training])
    level = np.interp(z, known, (np.arange(len(known)) + .5) / len(known))
    out = np.full(len(rri), np.nan, np.float32)
    finite = np.isfinite(z)
    out[finite] = np.quantile(gains[training][gains[training] > 0], level[finite])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=run.DATA / "rri-labels.pt")
    parser.add_argument("--output", type=Path, default=HERE / "output/ours-rri")
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    labels = torch.load(args.labels, weights_only=True)
    identity = torch.load(run.DATA / "vin-inputs.pt", weights_only=True)["identity"]
    if labels["identity"] != identity:
        raise ValueError(f"{args.labels} was made for other actions.")
    samples, everything, gains = fc.setup()
    base, new = labels["chamfer_sampled"].T
    rri, usable = ((base - new) / base).numpy(), labels["usable"].numpy()
    indices = {k: [i for i in v if usable[i]] for k, v in everything.items()}
    for k, v in indices.items():
        print(f"{k}: {len(v)} of {len(everything[k])} actions have an RRI label", flush=True)
        if len(v) < .9 * len(everything[k]):
            raise ValueError("Too few RRI labels. Run rri_oracle.sbatch for all sweeps first.")
    views = np.array([len(s.context_poses) for s in samples])
    target = torch.from_numpy(on_gain_scale(rri, views, np.array(indices["train"]), gains.numpy()))
    cf.STATE.update(gains=target, indices=indices)
    run.STATE["tiers"] = {bt.SCHEME: run.tiers(target, indices["train"], bt.SCHEME)}
    run.jitter_state()  # before the workers fork
    cf.RECIPE["epochs"] = args.epochs
    torch.set_num_threads(1)
    paths = [args.output / ARM / f"seed{s}.pt" for s in run.SEEDS]
    jobs = [(ARM, s, args.output) for s, p in zip(run.SEEDS, paths) if not p.is_file()]
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(bt.fit, j) for j in jobs]):
            print("{}/seed{} best_epoch={} val_rps={:.5f} ({:.0f}s)".format(*future.result()), flush=True)
    torch.set_num_threads(4)
    atomic_save(dict(identity=identity, indices={k: torch.tensor(everything[k]) for k in ("validation", "test")},
                     scores={k: torch.from_numpy(fc.predicted_db(paths, everything[k])) for k in ("validation", "test")}),
                args.output / "scores.pt")
    print(f"Done: {args.output / 'scores.pt'}")


if __name__ == "__main__":
    main()
