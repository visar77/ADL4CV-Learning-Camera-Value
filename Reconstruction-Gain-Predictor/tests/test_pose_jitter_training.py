"""Exercise live jitter, clean evaluation and exact resumption through the CLI."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import evaluate
from lvsm_features import extract_features
from src.data.lvsm_augmentation import JitteredLVSMFeatures
from src.data.records import GainSample
from src.data.splits import load_actions
from src.utils.checkpoints import load_run
from src.utils.file_io import file_sha256
from train import main as train


class RecordingBackbone(torch.nn.Module):
    feature_dim = 3
    observations = []
    queries = []

    def encode_context(self, images, poses, mask, intrinsics):
        self.observations.append((images.clone(), poses.clone()))
        return {"x": poses[:, 0, 3:4]}

    def decode_candidates(self, context, poses, intrinsics):
        self.queries.append(poses.clone())
        return torch.stack((poses[..., 3], poses[..., 7], context["x"].expand(poses.shape[:2])), dim=-1)


def fixture(root):
    views = root / "views"
    samples = []
    angles = torch.arange(12, dtype=torch.float64) * (2 * torch.pi / 12)
    radial = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), dim=1)
    tangent = torch.stack((-angles.sin(), angles.cos(), torch.zeros_like(angles)), dim=1)
    poses = torch.eye(4, dtype=torch.float64).repeat(len(angles), 1, 1)
    poses[:, :3, :3] = torch.stack((tangent, torch.linalg.cross(radial, tangent), radial), dim=-1)
    scenes = ("training", "validation", "test")
    for number, scene in enumerate(scenes):
        path = views / scene
        frames = path / "global_transforms"
        frames.mkdir(parents=True)
        image = path / "images" / "train" / "000.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8), (31 + number, 3, 7)).save(image)
        poses[:, :3, 3] = torch.tensor([.1 + number, -.2, .4]) + 2.5 * radial
        (frames / "transforms_train.json").write_text(json.dumps({"frames": [
            {"file_path": f"images/train/{index:03d}", "transform_matrix": pose.tolist()}
            for index, pose in enumerate(poses)
        ]}))
        intrinsics = (1., 1., .5, .5)
        for candidate in range(1, len(poses)):
            gain = .05 * candidate
            samples.append(GainSample(scene, "context", str(candidate), (str(image),),
                                      (tuple(poses[0].flatten().tolist()),),
                                      tuple(poses[candidate].flatten().tolist()), gain, "results.json",
                                      20., 20. + gain, (intrinsics,), intrinsics, "blender"))
    manifest = root / "dataset.jsonl"
    manifest.write_text("".join(json.dumps(s.to_json()) + "\n" for s in samples))
    split_file = root / "split.json"
    split_file.write_text(json.dumps(dict(zip(("train", "validation", "test"), ([s] for s in scenes)))))
    weights = root / "weights.pt"
    weights.write_bytes(b"fixture weights")
    cache = extract_features(load_actions(manifest, views), root / "cache.pt", RecordingBackbone,
                             {"name": "lvsm", "latent_tokens": 4, "checkpoint_sha256": file_sha256(weights)},
                             image_size=8, device="cpu", backbone_checkpoint=weights)
    return ["--dataset", str(manifest), "--views-root", str(views), "--split-file", str(split_file),
            "--features", str(cache), "--lvsm-checkpoint", str(weights), "--pose-jitter-degrees", "1.5",
            "--dropout", ".2", "--label-smoothing", ".1", "--batch-size", "4", "--epochs", "2",
            "--validation-metric", "rps", "--device", "cpu", "--lvsm-device", "cpu",
            "--jitter-candidate-batch-size", "3"]


class JitterTrainingTests(unittest.TestCase):
    def test_jittered_cli_changes_pose_only_on_train_and_resumes_exactly(self):
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()),                 patch("src.data.lvsm_augmentation.LVSMFeatureBackbone", side_effect=lambda *a: RecordingBackbone()):
            root = Path(temporary)
            args = fixture(root)
            RecordingBackbone.observations.clear()
            RecordingBackbone.queries.clear()
            full = root / "full" / "model.pt"
            train([*args, "--output", str(full)])
            contexts = RecordingBackbone.observations
            self.assertEqual(len(contexts), 2)
            self.assertTrue(torch.equal(contexts[0][0], contexts[1][0]))
            self.assertTrue((contexts[0][0][:, :, 0] == 31).all())
            self.assertFalse(torch.equal(contexts[0][1], contexts[1][1]))
            self.assertEqual(len(RecordingBackbone.queries), 8)
            self.assertFalse(torch.equal(RecordingBackbone.queries[0], RecordingBackbone.queries[4]))

            before_evaluation = len(contexts)
            report = evaluate.main(["--checkpoint", str(full), "--device", "cpu"])
            self.assertEqual(report["samples"], 11)
            self.assertEqual(len(contexts), before_evaluation)
            expected, model = load_run(full, "cpu")
            self.assertEqual(model[2].p, .2)
            self.assertEqual(expected["hyperparameters"]["validation_metric"], "rps")

            resumed = root / "resumed" / "model.pt"
            resume_args = [*args, "--output", str(resumed)]
            original = JitteredLVSMFeatures.__call__

            def interrupt(extractor, epoch):
                if epoch == 2:
                    raise RuntimeError("interrupted during extraction")
                return original(extractor, epoch)

            with patch.object(JitteredLVSMFeatures, "__call__", interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted during extraction"):
                    train(resume_args)
            receipt = torch.load(resumed.with_suffix(".resume.pt"), weights_only=True)
            self.assertEqual(receipt["epoch"], 1)
            with self.assertRaisesRegex(ValueError, "Resume state does not match"):
                train([*resume_args, "--resume", "--dropout", ".3"])
            train([*resume_args, "--resume"])
            actual, _ = load_run(resumed, "cpu")
            self.assertEqual(actual["best_epoch"], expected["best_epoch"])
            self.assertEqual(actual["validation_loss"], expected["validation_loss"])
            self.assertEqual(actual["optimizer_steps"], expected["optimizer_steps"])
            for name in expected["model"]:
                self.assertTrue(torch.equal(expected["model"][name], actual["model"][name]), name)


if __name__ == "__main__":
    unittest.main()
