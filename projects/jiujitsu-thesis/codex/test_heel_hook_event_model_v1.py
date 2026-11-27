import unittest
import torch
from heel_hook_event_model_v1 import EventHead, masked_loss


class ModelTests(unittest.TestCase):
    def test_channels_and_lengths(self):
        self.assertEqual(EventHead(12)(torch.zeros(2, 7, 12)).shape, (2, 7, 4))

    def test_unknown_has_zero_gradient(self):
        logits = torch.zeros(1, 3, 4, requires_grad=True)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[0, 0, 2] = True
        masked_loss(logits, torch.ones_like(logits), mask).backward()
        self.assertEqual(logits.grad[~mask].count_nonzero().item(), 0)

    def test_all_unknown_refuses_training(self):
        with self.assertRaises(ValueError):
            masked_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), torch.zeros(1, 3, 4, dtype=torch.bool))

    def test_gru_prefix_not_using_future_steps(self):
        torch.manual_seed(71)
        model = EventHead(12).eval()
        data = torch.randn(1, 8, 12)
        original = model(data)[:, :4].detach()
        data[:, 4:] += 10
        self.assertTrue(torch.equal(model(data)[:, :4], original))

    def test_state_reset_per_clip(self):
        torch.manual_seed(71)
        model = EventHead(12).eval()
        data = torch.randn(1, 8, 12)
        original = model(data).detach()
        model(torch.randn(1, 10, 12))
        self.assertTrue(torch.equal(model(data), original))

    def test_multiple_events_not_softmax_exclusive(self):
        model = EventHead(12)
        torch.nn.init.zeros_(model.classifier.weight)
        torch.nn.init.constant_(model.classifier.bias, 4)
        self.assertTrue(torch.all(torch.sigmoid(model(torch.zeros(1, 3, 12))) > .9))


if __name__ == '__main__':
    unittest.main()
