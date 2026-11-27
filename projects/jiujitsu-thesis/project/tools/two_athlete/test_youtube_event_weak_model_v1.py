import unittest
import torch
from youtube_event_weak_v1 import weak_loss


class WeakModelTests(unittest.TestCase):
    def test_unknown_channels_zero_gradient(self):
        logits = torch.zeros(1, 3, 4, requires_grad=True)
        weights = torch.zeros_like(logits)
        weights[:, :, 1] = .35
        weak_loss(logits, torch.ones_like(logits), weights).backward()
        self.assertEqual(logits.grad[:, :, [0, 2, 3]].count_nonzero().item(), 0)

    def test_weak_scale_preserved(self):
        value = weak_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), torch.full((1, 3, 4), .35))
        self.assertAlmostEqual(float(value), .35 * .69314718056, places=6)

    def test_unknown_only_refused(self):
        with self.assertRaises(ValueError):
            weak_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), torch.zeros(1, 3, 4))

    def test_full_confidence_not_weak_route(self):
        with self.assertRaises(ValueError):
            weak_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), torch.ones(1, 3, 4))


if __name__ == '__main__':
    unittest.main()
