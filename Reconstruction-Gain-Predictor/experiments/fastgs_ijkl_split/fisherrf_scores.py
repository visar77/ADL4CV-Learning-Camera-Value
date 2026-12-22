"""FisherRF scores of every candidate camera on the saved FastGS bases of the validation and test sweeps.

Cluster side of the FisherRF comparison (fisherrf_compare.py evaluates the scores locally). The scoring follows
the standalone baseline of the fisherrf_baseline branch (experiments/fisherrf/FisherRF_baseline.py): for each
context the saved 30k-step base PLY is loaded into upstream FisherRF, the modified rasterizer's backward pass
gives a diagonal Fisher information vector per camera (position, SH, scale, opacity; rotation excluded as in the
single-view selector), the base cameras' vectors are summed, and a candidate scores
sum(info_candidate / (info_base + 1e-6)). The largest score is FisherRF's choice. No candidate image is used.

One JSON line per context is appended to --output (resumable): candidate camera -> score, the candidate names
of each camera, timings, the Gaussian count and, as a render check, the PSNR of the base rendered by FisherRF's
standard rasterizer at its first base camera against that training image. Failures are recorded and skipped.
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

EVALUATION_SWEEPS = ("fastgs-new100-i-20261212", "fastgs-new100-j-20261212", "fastgs-new100-k-20261212",
                     "fastgs-new100-l-20261212")
REVISION = "b74732812b295189f230a192418375f56cec3bd6"


def read_json(path):
    return json.loads(Path(path).read_text())


def candidate_cameras(runs):
    """Base camera indices and {added camera: [candidate names]} over completed base-plus-one runs."""
    base = runs["base"]["train_lattice_indices"]
    cameras = {}
    for name, run in runs.items():
        if name == "base" or run.get("status") != "complete":
            continue
        new = set(run["train_lattice_indices"]) - set(base)
        if len(new) == 1 and set(base) <= set(run["train_lattice_indices"]):
            cameras.setdefault(new.pop(), []).append(name)
    return base, cameras


def make_camera(frame, fov_x, width, height):
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix

    c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float64)
    c2w[:3, 1:3] *= -1  # Blender to the camera axes of the rasterizer
    view = c2w.inverse().T.float().contiguous().cuda()
    fov_y = 2 * math.atan(math.tan(fov_x / 2) * height / width)
    projection = getProjectionMatrix(.01, 100., fov_x, fov_y).T.cuda()
    return MiniCam(width, height, fov_y, fov_x, .01, 100., view, view @ projection)


def load_base(folder, iteration):
    from scene.gaussian_model import GaussianModel

    # FastGS saves repr(argparse.Namespace). Parse it, never execute it.
    config = ast.parse((folder / "cfg_args").read_text(), mode="eval").body
    args = {k.arg: ast.literal_eval(k.value) for k in config.keywords
            if k.arg in {"sh_degree", "white_background", "resolution"}}
    if args.get("resolution", -1) not in (-1, 1):
        raise ValueError("Expected a native-resolution FastGS checkpoint")
    model = GaussianModel(args["sh_degree"])
    model.load_ply(str(folder / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"))
    return model, torch.full((3,), float(args["white_background"]), device="cuda")


def diagonal(camera, model, pipeline, background):
    from gaussian_renderer import modified_render

    # The modified backward pass returns the diagonal information terms, not ordinary gradients.
    image = modified_render(camera, model, pipeline, background)["render"]
    params = (model._xyz, model._features_dc, model._features_rest, model._scaling, model._opacity)
    terms = torch.autograd.grad(image, params, grad_outputs=torch.ones_like(image))
    return torch.cat([term.reshape(-1) for term in terms])


@torch.no_grad()
def render_psnr(camera, model, pipeline, background, image_path):
    from gaussian_renderer import render

    rendered = render(camera, model, pipeline, background)["render"].clamp(0, 1)
    rgba = np.asarray(Image.open(image_path).convert("RGBA"), dtype=np.float32) / 255.
    target = torch.from_numpy(rgba[..., :3] * rgba[..., 3:] + background.cpu().numpy() * (1 - rgba[..., 3:]))
    target = target.permute(2, 0, 1).cuda()
    if target.shape != rendered.shape:
        raise ValueError(f"Render {tuple(rendered.shape)} and image {tuple(target.shape)} differ")
    return float(-10 * torch.log10(((rendered - target) ** 2).mean()))


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def score_context(run_root, path):
    scene, experiment = path.parent.parent.name, path.parent.name
    result = read_json(path)
    runs = result["reconstructions"]
    if runs["base"].get("status") != "complete":
        return dict(scene=scene, experiment=experiment, skipped="incomplete base")
    base, cameras = candidate_cameras(runs)
    if not base or not cameras:
        return dict(scene=scene, experiment=experiment, skipped="no completed base-plus-one candidate")
    folder = run_root / "reconstructions" / scene / experiment / "base"
    started = clock()
    model, background = load_base(folder, runs["base"]["iterations"])
    loaded = clock()
    transforms = read_json(run_root / "views" / scene / "global_transforms" / "transforms_train.json")
    (size,) = {(c["width"], c["height"]) for c in read_json(folder / "cameras.json")}
    frames = transforms["frames"]
    views = {i: make_camera(frames[i], transforms["camera_angle_x"], *size) for i in {*base, *cameras}}
    pipeline = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    total = diagonal(views[base[0]], model, pipeline, background)
    for i in base[1:]:
        total += diagonal(views[i], model, pipeline, background)
    inverse = (total + 1e-6).reciprocal()
    prepared = clock()
    scores = {i: float((diagonal(views[i], model, pipeline, background) * inverse).sum()) for i in sorted(cameras)}
    finished = clock()
    if not all(math.isfinite(s) for s in scores.values()):
        raise ValueError("FisherRF produced a nonfinite score")
    check = render_psnr(views[base[0]], model, pipeline, background,
                        run_root / "views" / scene / "images" / "train" / f"{base[0]:03d}.png")
    return dict(scene=scene, experiment=experiment, base=base, scores={str(i): s for i, s in scores.items()},
                candidates={str(i): names for i, names in cameras.items()}, gaussians=int(model.get_xyz.shape[0]),
                base_view_psnr=check, seconds=dict(checkpoint_loading=loaded - started,
                                                   base_information=prepared - loaded,
                                                   candidate_scoring=finished - prepared, total=clock() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scratch", type=Path, default=Path(f"/scratch/vc15/{os.environ.get('USER', '')}"))
    parser.add_argument("--sweeps", default=",".join(EVALUATION_SWEEPS))
    parser.add_argument("--fisherrf", type=Path, required=True, help="FisherRF checkout at the pinned revision")
    parser.add_argument("--output", type=Path, required=True, help="JSON lines, appended")
    parser.add_argument("--limit", type=int, default=0, help="Score at most this many new contexts (smoke test)")
    args = parser.parse_args()
    if not (args.fisherrf / "active/H_reg.py").is_file():
        parser.error(f"No FisherRF checkout at {args.fisherrf}")
    revision = subprocess.check_output(["git", "-C", str(args.fisherrf), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error(f"FisherRF is at {revision}, expected {REVISION}")
    if not torch.cuda.is_available():
        parser.error("FisherRF needs CUDA")
    sys.path.insert(0, str(args.fisherrf.resolve()))
    from gaussian_renderer import modified_render, render  # noqa: F401  fail before any context

    done = set()
    if args.output.is_file():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            if "error" not in row:
                done.add((row["sweep"], row["scene"], row["experiment"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"FisherRF {revision} on {torch.cuda.get_device_name()}, {len(done)} contexts already scored", flush=True)
    new = failed = 0
    with args.output.open("a") as out:
        for sweep in args.sweeps.split(","):
            run_root = args.scratch / sweep
            paths = sorted((run_root / "results").glob("*/*/results.json"))
            if not paths:
                raise SystemExit(f"No results under {run_root}")
            for path in paths:
                key = (sweep, path.parent.parent.name, path.parent.name)
                if key in done or (args.limit and new >= args.limit):
                    continue
                try:
                    row = score_context(run_root, path)
                except Exception as error:  # record and go on; a rerun retries it
                    row = dict(scene=key[1], experiment=key[2], error=repr(error),
                               traceback=traceback.format_exc(limit=3))
                    failed += 1
                torch.cuda.empty_cache()
                out.write(json.dumps(dict(sweep=sweep, **row)) + "\n")
                out.flush()
                new += 1
                status = row.get("error") or row.get("skipped") or (
                    f"{len(row['scores'])} candidates, render check {row['base_view_psnr']:.1f} dB, "
                    f"{row['seconds']['total']:.2f}s")
                print(f"{sweep} / {key[1]} / {key[2]}: {status}", flush=True)
                if failed == new == 5:
                    raise SystemExit(f"The first 5 contexts all failed:\n{row['traceback']}")
    print(f"Processed {new} contexts, {failed} failed, into {args.output}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
