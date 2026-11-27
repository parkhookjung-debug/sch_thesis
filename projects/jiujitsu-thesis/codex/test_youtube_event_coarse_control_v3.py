import unittest
import torch
from youtube_event_coarse_control_v3 import CoarseUniformHead
from youtube_event_spatial_model_v3 import SpatialHead


class CoarseControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(721)
        self.model = CoarseUniformHead().eval()
        self.context = torch.randn(3, 512)
        self.regions = torch.randn(3, 6, 512)

    def test_capacity_and_uniform(self):
        logits, attention = self.model(self.context, self.regions)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 22884)
        self.assertEqual(logits.shape, (3, 4))
        torch.testing.assert_close(attention, torch.full((3, 6), 1/6))

    def test_permutation_invariant(self):
        first, _ = self.model(self.context, self.regions)
        second, _ = self.model(self.context, self.regions[:, [4, 1, 0, 3, 2, 5]])
        torch.testing.assert_close(first, second)

    def test_agrees_with_zero_gate_attention(self):
        model = SpatialHead('coarse_attention').eval()
        model.head.load_state_dict(self.model.head.state_dict())
        with torch.no_grad():
            model.gate_score.weight.zero_()
            model.gate_score.bias.zero_()
        first, _ = self.model(self.context, self.regions)
        second, _ = model(self.context, self.regions)
        torch.testing.assert_close(first, second)

    def test_zero_inputs_refused(self):
        with self.assertRaises(ValueError):
            self.model(self.context, torch.zeros_like(self.regions))


if __name__ == '__main__':
    unittest.main()
