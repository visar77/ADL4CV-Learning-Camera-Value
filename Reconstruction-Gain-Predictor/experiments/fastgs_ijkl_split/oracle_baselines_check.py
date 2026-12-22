"""Login-node test of oracle_baselines.sbatch: everything except the rasterization itself, no GPU needed.

Run through: bash experiments/fastgs_ijkl_split/oracle_baselines.sbatch --test
"""
import argparse
import ast
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import torch

import candidate_dinov3
import fisherrf_scores

FAILED = []


def check(name):
    """Run the function now, print its message, and record a failure instead of stopping."""
    def run(function):
        started = time.monotonic()
        try:
            print(f"ok    {name}: {function()} ({time.monotonic() - started:.0f}s)", flush=True)
        except (Exception, SystemExit) as error:
            FAILED.append(name)
            print(f"FAIL  {name}: {type(error).__name__}: {error}", flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--fisherrf", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    found = {}

    @check("FisherRF imports")
    def _():
        sys.path.insert(0, str(args.fisherrf.resolve()))
        from gaussian_renderer import modified_render, render  # noqa: F401
        from scene.cameras import MiniCam  # noqa: F401
        from scene.gaussian_model import GaussianModel  # noqa: F401
        return "both rasterizers load"

    for sweep in candidate_dinov3.SWEEPS:
        @check(f"candidate images {sweep}")
        def _():
            images = candidate_dinov3.candidate_images(args.scratch / sweep)
            missing = [p for p in images.values() if not p.is_file()]
            if missing or not images:
                raise FileNotFoundError(f"{len(missing)} of {len(images)} missing {missing[:1]}")
            found.update(images)
            return f"{len(images)} present"

    for sweep in fisherrf_scores.EVALUATION_SWEEPS:
        @check(f"base models {sweep}")
        def _():
            root, missing, bases = args.scratch / sweep, [], []
            for path in sorted((root / "results").glob("*/*/results.json")):
                base = json.loads(path.read_text())["reconstructions"]["base"]
                if base.get("status") != "complete":
                    continue
                folder = root / "reconstructions" / path.parent.parent.name / path.parent.name / "base"
                ply = folder / "point_cloud" / f"iteration_{base['iterations']}" / "point_cloud.ply"
                missing += [p for p in (ply, folder / "cfg_args", folder / "cameras.json") if not p.is_file()]
                bases.append((folder, ply))
            if missing or not bases:
                raise FileNotFoundError(f"{len(missing)} files missing for {len(bases)} bases {missing[:1]}")
            # The first base as load_base reads it: arguments, image size and the PLY columns.
            from plyfile import PlyData
            folder, ply = bases[0]
            keywords = ast.parse((folder / "cfg_args").read_text(), mode="eval").body.keywords
            config = {k.arg: ast.literal_eval(k.value) for k in keywords
                      if k.arg in {"sh_degree", "white_background", "resolution"}}
            sizes = {(c["width"], c["height"]) for c in json.loads((folder / "cameras.json").read_text())}
            columns = [p.name for p in PlyData.read(str(ply)).elements[0].properties]
            rest = sum(c.startswith("f_rest_") for c in columns)
            if rest != 3 * (config["sh_degree"] + 1) ** 2 - 3 or len(sizes) != 1 or "white_background" not in config:
                raise ValueError(f"unexpected base: {config}, {rest} SH columns, image sizes {sizes}")
            if config.get("resolution", -1) not in (-1, 1):
                raise ValueError(f"unexpected resolution {config['resolution']}")
            return f"{len(bases)} complete, first one readable {config}"

    @check("DINOv3 on one candidate image (CPU)")
    def _():
        if not found:
            raise RuntimeError("no candidate image available")
        key = min(found)
        shard = candidate_dinov3.encode(candidate_dinov3.DinoV3(args.runtime, "cpu"), {key: found[key]})
        shapes = {k: tuple(shard[k].shape) for k in ("tokens", "grid", "grid_foreground")}
        if shapes != dict(tokens=(1, 2, 1024), grid=(1, 4, 4, 1024), grid_foreground=(1, 4, 4)):
            raise ValueError(f"unexpected shapes {shapes}")
        if not torch.isfinite(shard["tokens"]).all():
            raise ValueError("nonfinite tokens")
        return "shapes and values fine"

    print(f"\n{len(FAILED)} checks failed: {', '.join(FAILED)}" if FAILED else
          "\nAll checks passed. Only the GPU rasterization is untested.")
    raise SystemExit(bool(FAILED))


if __name__ == "__main__":
    main()
