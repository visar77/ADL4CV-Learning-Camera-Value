"""Check ordinal semantics that the predictor's regression tests cannot exercise."""
import unittest

import torch
from torch import nn

from ordinal_models import (OrderedHead, calibrate, cumulative_logits, decode, decode_classifier,
                            ordered_log_probabilities, targets)


class OrdinalSemantics(unittest.TestCase):
    def test_positive_quintiles_are_nested_in_deciles_and_zero_is_fixed(self):
        train = torch.arange(-4., 101.)
        deciles = calibrate(train, 10)
        quintiles = calibrate(train, 5)
        test = torch.tensor([-20., -0.001, 0., .001, *deciles.cutoffs[1:].tolist(), 500.])
        classes = deciles.levels(test)
        self.assertEqual(classes[:4].tolist(), [0, 0, 0, 1])
        self.assertEqual(classes[-1].item(), 10)
        self.assertEqual(classes[4:-1].tolist(), list(range(2, 11)))
        torch.testing.assert_close(quintiles.levels(test), (classes + 1) // 2)

    def test_empty_no_gain_tier_and_ordered_probabilities_remain_finite(self):
        train = torch.arange(1., 101.)
        bins = calibrate(train, 10)
        model = OrderedHead(nn.Identity(), torch.linspace(-3, 3, 10))
        test = torch.tensor([[-1.], [0.], [1.]])
        output = model(test)
        probabilities, median, score, db = decode(output, bins)
        self.assertEqual(bins.representatives[0].item(), 0)
        self.assertTrue((probabilities >= 0).all())
        torch.testing.assert_close(probabilities.sum(1), torch.ones(3))
        self.assertTrue((median.diff() >= 0).all())
        self.assertTrue((score.diff() > 0).all())
        self.assertTrue((db.diff() > 0).all())
        self.assertTrue(torch.isfinite(probabilities).all())

    def test_ordered_cross_entropy_matches_class_probabilities_and_has_finite_gradients(self):
        bins = calibrate(torch.arange(-4., 101.), 5)
        logits = torch.tensor([[3., 1., 0., -.6, -2.], [102., 101., 100., 99., 98.],
                               [-98., -99., -100., -101., -102.]], requires_grad=True)
        probabilities, *_ = decode(logits, bins)
        log_probs = ordered_log_probabilities(logits)
        torch.testing.assert_close(log_probs.exp(), probabilities)
        torch.nn.functional.nll_loss(log_probs, torch.tensor([1, 0, 5])).backward()
        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_softmax_head_decodes_expected_tier_and_gain_from_same_probabilities(self):
        bins = calibrate(torch.arange(-4., 101.), 5)
        logits = torch.tensor([[0., 0., 0., 9., 0., 0.]])
        probabilities, median, tier, db = decode_classifier(logits, bins, "softmax_ce")
        self.assertEqual(median.item(), 3)
        torch.testing.assert_close(tier, probabilities @ torch.arange(6, dtype=torch.float32))
        torch.testing.assert_close(db, probabilities @ bins.representatives)

    def test_shared_categorical_head_cumulative_loss_is_stable(self):
        logits = torch.tensor([[1., 2., 3., 4.], [-1000., 800., 1000., -900.]], requires_grad=True)
        survival = logits.softmax(1).flip((1,)).cumsum(1).flip((1,))[:, 1:]
        thresholds = cumulative_logits(logits)
        torch.testing.assert_close(thresholds.sigmoid(), survival)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(thresholds, targets(torch.tensor([3, 0]), 3))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
