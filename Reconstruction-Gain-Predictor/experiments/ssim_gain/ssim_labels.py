"""SSIM gain (candidate - base) of every action on each of the 14 test views -> <data>/view-ssim-gains.pt.

Same reconstructions, renders and view order as per_view_gain/view_labels.py, only the other stored metric."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "per_view_gain"))

import view_labels  # sets the import paths and the complete-data folder

import numpy as np
import torch

import run
from src.utils.file_io import atomic_save

FILE = run.DATA / "view-ssim-gains.pt"
BLOCKS = (("metrics", view_labels.CORNERS), ("face_metrics", view_labels.VIEWS - view_labels.CORNERS))


def scores(result, key, metric):
    out = []
    for block, views in BLOCKS:
        entry = result[block][key]
        if sorted(entry["per_view"]) != [f"{k:05d}" for k in range(views)]:
            raise ValueError(f"Unexpected test views {sorted(entry['per_view'])}")
        values = [entry["per_view"][f"{k:05d}"][metric] for k in range(views)]
        if abs(np.mean(values) - entry["averages"][metric]) > 1e-4:
            raise ValueError(f"The stored {metric} average of {key} differs from its views.")
        out += values
    return np.array(out)


def main():
    samples = run.load_actions(run.DATA / "view14.jsonl")
    gains, base = (np.empty((len(samples), view_labels.VIEWS), np.float32) for _ in range(2))
    psnr, path, result = np.empty_like(gains), None, None
    for i, s in enumerate(samples):
        source = Path(s.source_results)
        source = source if source.is_absolute() else run.DATA / source
        if source != path:
            path, result = source, json.loads(source.read_text())
        if result["experiment_id"] != s.experiment_id:
            raise ValueError(f"{source} belongs to another experiment.")
        base[i] = scores(result, "base", "SSIM")
        gains[i] = scores(result, s.candidate_id, "SSIM") - scores(result, "base", "SSIM")
        psnr[i] = scores(result, s.candidate_id, "PSNR") - scores(result, "base", "PSNR")
    stored, _ = view_labels.load(samples)
    error = np.abs(psnr - stored.numpy()).max()
    print(f"{len(samples)} actions; PSNR gains read the same way differ from view-gains.pt by at most {error:.1e} dB")
    if error > 1e-4 or not np.isfinite(gains).all():
        raise ValueError("The labels do not line up with view-gains.pt.")
    atomic_save(dict(identity=view_labels.identity(samples), gains=torch.from_numpy(gains),
                     base=torch.from_numpy(base)), FILE)
    print(f"Wrote {FILE}")


if __name__ == "__main__":
    main()
