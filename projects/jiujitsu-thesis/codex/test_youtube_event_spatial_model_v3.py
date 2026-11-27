import unittest
import torch
from youtube_event_spatial_model_v3 import SpatialHead


class SpatialModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(721)
        self.model = SpatialHead('fine_attention').eval()
        self.global_features = torch.randn(3, 512)
        self.regions = torch.randn(3, 20, 512)

    def test_attention_sums_to_one(self):
        logits, attention = self.model(self.global_features, self.regions)
        self.assertEqual(logits.shape, (3, 4))
        torch.testing.assert_close(attention.sum(1), torch.ones(3))
        self.assertTrue((attention > 0).all())

    def test_region_permutation_equivariance(self):
        order = torch.randperm(20)
        logits, attention = self.model(self.global_features, self.regions)
        permuted_logits, permuted_attention = self.model(self.global_features, self.regions[:, order])
        torch.testing.assert_close(logits, permuted_logits)
        torch.testing.assert_close(attention[:, order], permuted_attention)

    def test_window_permutation_equivariance(self):
        order = torch.tensor([2, 0, 1])
        logits, _ = self.model(self.global_features, self.regions)
        permuted, _ = self.model(self.global_features[order], self.regions[order])
        torch.testing.assert_close(logits[order], permuted)

    def test_parameters_capacity_disclosed(self):
        for arm, expected in (('fine_uniform', 22884), ('coarse_attention', 31101), ('fine_attention', 31101)):
            self.assertEqual(sum(p.numel() for p in SpatialHead(arm).parameters()), expected)

    def test_uniform_pool_is_uniform(self):
        _, attention = SpatialHead('fine_uniform')(self.global_features, self.regions)
        torch.testing.assert_close(attention, torch.full((3, 20), .05))

    def test_gate_receives_gradient(self):
        logits, _ = self.model(self.global_features, self.regions)
        logits[:, 1].sum().backward()
        self.assertGreater(float(self.model.gate_v.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.model.gate_score.weight.grad.abs().sum()), 0)

    def test_nonfinite_and_zero_refused(self):
        for regions in (torch.zeros_like(self.regions), torch.full_like(self.regions, float('nan'))):
            with self.assertRaises(ValueError):
                self.model(self.global_features, regions)

    def test_wrong_region_count_refused(self):
        with self.assertRaises(ValueError):
            self.model(self.global_features, self.regions[:, :6])


if __name__ == '__main__':
    unittest.main()
