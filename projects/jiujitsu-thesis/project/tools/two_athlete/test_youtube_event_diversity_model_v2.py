import unittest
import torch
from heel_hook_event_model_v1 import EventHead
from youtube_event_diversity_v2 import head_logits, prototype_contrast


class DiversityModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.model = EventHead(512).eval()
        self.features = torch.randn(5, 512)

    def test_reset_permutation_equivariant(self):
        perm = torch.tensor([2, 0, 4, 1, 3])
        first = head_logits(self.model, self.features, 'window_reset')
        second = head_logits(self.model, self.features[perm], 'window_reset')
        torch.testing.assert_close(first[perm], second)

    def test_same_head_capacity(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 22884)
        for arm in ('sequence', 'window_reset', 'window_cross_source'):
            self.assertEqual(head_logits(self.model, self.features, arm).shape, (5, 4))

    def test_one_source_contrast_zero(self):
        loss = prototype_contrast(self.model, self.features, torch.tensor([0, 1, 0, 1, 0]), ['a'] * 5)
        self.assertEqual(float(loss.detach()), 0)

    def test_two_source_contrast_has_gradient(self):
        loss = prototype_contrast(self.model, self.features, torch.tensor([0, 1, 0, 1, 0]), ['a', 'a', 'b', 'b', 'b'])
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.adapter.weight.grad).all())
        self.assertGreater(float(self.model.adapter.weight.grad.abs().sum()), 0)
        self.assertIsNone(self.model.classifier.weight.grad)

    def test_unknown_arm_refused(self):
        with self.assertRaises(ValueError):
            head_logits(self.model, self.features, 'production')


if __name__ == '__main__':
    unittest.main()
