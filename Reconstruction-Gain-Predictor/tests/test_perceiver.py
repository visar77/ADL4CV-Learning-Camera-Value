"""The backbone and Perceiver head, with random ConvNeXt weights so that nothing is downloaded."""
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from src.data.batches import collate_gain_samples
from src.data.records import GainSample
from src.models.classifier import CLASSES
from src.models.perceiver import MultiViewCandidatePredictor

SIZE = 64


def random_poses(*shape):
    rotation, _ = torch.linalg.qr(torch.randn(*shape, 3, 3))
    rotation[..., 0] *= torch.linalg.det(rotation)[..., None]
    poses = torch.eye(4).repeat(*shape, 1, 1)
    poses[..., :3, :3], poses[..., :3, 3] = rotation, torch.randn(*shape, 3)
    return poses


class PerceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        K = torch.tensor([[70., 0, SIZE / 2], [0, 70., SIZE / 2], [0, 0, 1]])
        cls.model = MultiViewCandidatePredictor(K, CLASSES, (SIZE, SIZE), scene_scale=2.0, pretrained_backbone=False,
                                                dim=32, num_queries=4, depth=2, num_heads=4, cand_chunk_size=2)

    def setUp(self):
        torch.manual_seed(1)
        self.model.eval()
        self.images = torch.rand(2, 3, 3, SIZE, SIZE)
        self.context, self.candidate = random_poses(2, 3), random_poses(2)
        self.mask = torch.ones(2, 3, dtype=torch.bool)

    def predict(self, images, context, candidate, mask):
        with torch.no_grad():
            return self.model(images, context, candidate, mask)

    def test_collated_batch_goes_straight_in(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = []
            for views in (1, 3):
                paths = [Path(directory) / f"{views}-{i}.png" for i in range(views)]
                for i, path in enumerate(paths):
                    Image.new("RGB", (80, 80), color=(80 * i, 90, 200)).save(path)
                samples.append(GainSample(
                    scene_id="scene", experiment_id=str(views), candidate_id="candidate",
                    context_image_paths=tuple(map(str, paths)),
                    context_poses=tuple(tuple(pose) for pose in random_poses(views).flatten(1).tolist()),
                    candidate_pose=tuple(random_poses(1).flatten().tolist()), psnr_gain=0.1,
                    source_results="results.json"))
            batch, alone = collate_gain_samples(samples, SIZE), collate_gain_samples(samples[:1], SIZE)
        names = ("images", "context_poses", "candidate_pose", "mask")
        output = self.predict(*(batch[name] for name in names))
        self.assertEqual(tuple(output.shape), (2, CLASSES))
        # The first sample is padded to three views in the batch, which must not change its prediction.
        torch.testing.assert_close(output[:1], self.predict(*(alone[name] for name in names)), atol=1e-5, rtol=1e-4)

    def test_world_frame_and_padding_do_not_matter_but_the_candidate_does(self):
        output = self.predict(self.images, self.context, self.candidate, self.mask)
        world = random_poses(1)
        moved = self.predict(self.images, world @ self.context, world @ self.candidate, self.mask)
        torch.testing.assert_close(moved, output, atol=1e-5, rtol=1e-4)
        self.assertGreater((self.predict(self.images, self.context, random_poses(2), self.mask) - output).abs().max(), 1e-3)

        self.mask[:, 2] = False
        padded = self.predict(self.images, self.context, self.candidate, self.mask)
        shorter = self.predict(self.images[:, :2], self.context[:, :2], self.candidate, self.mask[:, :2])
        torch.testing.assert_close(padded, shorter, atol=1e-5, rtol=1e-4)
        with self.assertRaisesRegex(ValueError, "at least one valid camera"):
            self.predict(self.images, self.context, self.candidate, torch.zeros_like(self.mask))

    def test_many_candidates_match_single_ones(self):
        candidates = random_poses(2, 5)
        together = self.predict(self.images, self.context, candidates, self.mask)
        single = [self.predict(self.images, self.context, candidates[:, i], self.mask) for i in range(5)]
        torch.testing.assert_close(together, torch.stack(single, dim=1), atol=1e-5, rtol=1e-4)
        flat = self.predict(self.images, self.context.flatten(2), candidates.flatten(2), self.mask)
        torch.testing.assert_close(flat, together)

    def test_only_the_head_trains(self):
        self.model.train()
        self.assertFalse(self.model.backbone.encoder.training)
        self.model(self.images, self.context, self.candidate, self.mask).sum().backward()
        self.assertTrue(all(p.grad is None for p in self.model.backbone.parameters()))
        self.assertTrue(all(p.grad is not None for p in self.model.head.parameters()))


if __name__ == "__main__":
    unittest.main()
