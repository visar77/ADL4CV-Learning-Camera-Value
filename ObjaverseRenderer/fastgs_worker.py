"""Train warm candidates and render checkpoint views in a persistent CUDA process."""

import argparse
import ast
import json
import os
from pathlib import Path
import pickle
import sys
from tempfile import NamedTemporaryFile
import traceback

import fastgs_adapter


def model_parameters(model_dir, dataset_dir):
    from arguments import ModelParams, PipelineParams

    parser = argparse.ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    overrides = parser.parse_args([
        "--model_path", str(model_dir), "--source_path", str(dataset_dir), "--eval",
    ])
    expression = ast.parse((model_dir / "cfg_args").read_text(), mode="eval").body
    if (
        not isinstance(expression, ast.Call)
        or not isinstance(expression.func, ast.Name)
        or expression.func.id != "Namespace"
        or expression.args
        or any(keyword.arg is None for keyword in expression.keywords)
    ):
        raise ValueError(f"Invalid FastGS configuration in {model_dir}")
    values = {keyword.arg: ast.literal_eval(keyword.value) for keyword in expression.keywords}
    values.update((key, value) for key, value in vars(overrides).items() if value is not None)
    args = argparse.Namespace(**values)
    return model.extract(args), pipeline.extract(args)


def quantize_image(image):
    """Match the RGB pixels written by torchvision.utils.save_image."""
    import torch

    return image[:3].mul(255).add_(0.5).clamp_(0, 255).to(dtype=torch.uint8).cpu().numpy()


class HeldOutRenderer:
    def __init__(self):
        self.key = None
        self.cameras = None

    def render(self, model_dir, dataset_dir, checkpoint, test_hash, train_manifest):
        import torch
        from gaussian_renderer import render_fastgs
        from scene.dataset_readers import readCamerasFromTransforms
        from scene.gaussian_model import GaussianModel
        from utils.camera_utils import cameraList_from_camInfos

        dataset, pipeline = model_parameters(model_dir, dataset_dir)
        key = (dataset_dir, test_hash, dataset.white_background, dataset.resolution, dataset.data_device)
        references = None
        with torch.no_grad():
            if self.key != key:
                camera_infos = readCamerasFromTransforms(
                    str(dataset_dir), "global_transforms/transforms_test.json", dataset.white_background
                )
                self.cameras = cameraList_from_camInfos(camera_infos, 1.0, dataset)
                references = [quantize_image(camera.original_image) for camera in self.cameras]
                self.key = key
            gaussians = GaussianModel(dataset.sh_degree, optimizer_type="default")
            gaussians.load_ply(str(checkpoint))
            background = torch.full((3,), float(dataset.white_background), device="cuda", dtype=torch.float32)

            # FastGS/render.py uses a default multiplier of 0.5.
            def render_views(cameras):
                return [
                    quantize_image(render_fastgs(camera, gaussians, pipeline, background, 0.5)["render"])
                    for camera in cameras
                ]

            predictions = render_views(self.cameras)
            # The FastGS reader accepts an absolute manifest path with image paths relative to the corpus.
            with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json") as manifest:
                json.dump(train_manifest, manifest)
                manifest.flush()
                camera_infos = readCamerasFromTransforms(str(dataset_dir), manifest.name, dataset.white_background)
            train_predictions = render_views(cameraList_from_camInfos(camera_infos, 1.0, dataset))
        return predictions, references, train_predictions


def serve(requests, replies):
    renderer = HeldOutRenderer()
    operations = {
        "adapt": lambda argv: fastgs_adapter.main(argv, reuse_process=True),
        "render": renderer.render,
    }
    while True:
        try:
            action, args = pickle.load(requests)
        except EOFError:
            return
        try:
            value = operations[action](*args)
        except (Exception, SystemExit) as error:
            traceback.print_exc()
            pickle.dump((False, str(error)), replies, protocol=pickle.HIGHEST_PROTOCOL)
            replies.flush()
            return
        pickle.dump((True, value), replies, protocol=pickle.HIGHEST_PROTOCOL)
        replies.flush()


if __name__ == "__main__":
    # Keep stdout and stderr for logs. Only the inherited private pipe carries replies.
    sys.path.insert(0, os.getcwd())
    with os.fdopen(int(sys.argv[1]), "wb") as stream:
        serve(sys.stdin.buffer, stream)
