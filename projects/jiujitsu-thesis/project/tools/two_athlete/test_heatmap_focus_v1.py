"""Loss math and leakage safety tests; no downloaded models required."""
import math
import unittest
import torch
import heatmap_focus_v1 as exp


class HeatmapFocusTests(unittest.TestCase):
    def maps(self):
        target = torch.zeros(2, 2, 9, 9)
        target[:, :, 4, 4] = 1
        return torch.zeros_like(target, requires_grad=True), target, torch.ones_like(target)

    def test_scalar_formula(self):
        for target in (0., .2, 1.):
            for error in (0., .01, .49, .5, .7, 1.5):
                exponent = 2.1-target
                slope = 14*exponent*.5**(exponent-1)/(1+.5**exponent)
                offset = .5*slope-14*math.log1p(.5**exponent)
                expected = 14*math.log1p(error**exponent) if error < .5 else slope*error-offset
                actual = exp.awing_elements(torch.tensor(target+error, dtype=torch.float64),
                                            torch.tensor(target, dtype=torch.float64))
                self.assertAlmostEqual(float(actual), expected, places=12)

    def test_exact_zero_and_finite_gradient(self):
        y = torch.tensor([0., .3, 1.], dtype=torch.float64)
        x = y.clone().requires_grad_()
        value = exp.awing_elements(x, y).sum(); value.backward()
        self.assertEqual(float(value), 0.)
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_threshold_value_continuity(self):
        y = torch.tensor([0., .3, 1.], dtype=torch.float64)
        low = exp.awing_elements(y+.5-1e-9, y)
        high = exp.awing_elements(y+.5+1e-9, y)
        self.assertLess(float((low-high).abs().max()), 1e-7)

    def test_threshold_gradient_continuity(self):
        y = torch.tensor([0., .3, 1.], dtype=torch.float64)
        grads = []
        for delta in (-1e-8, 1e-8):
            x = (y+.5+delta).requires_grad_()
            exp.awing_elements(x, y).sum().backward(); grads.append(x.grad)
        self.assertLess(float((grads[0]-grads[1]).abs().max()), 1e-5)

    def test_double_gradient(self):
        y = torch.tensor([0., .3, 1.], dtype=torch.float64)
        x = torch.tensor([.15, .55, 1.7], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z: exp.awing_elements(z, y), (x,)))

    def test_mse_matches_masked_mean(self):
        x, y, mask = self.maps(); mask[:, :, :2] = 0
        actual = exp.partial_objective(x, y, mask, 'mse')
        self.assertTrue(torch.equal(actual, ((x-y).square()*mask).sum()/mask.sum()))

    def test_unobserved_pixels_have_zero_supervised_gradient(self):
        for arm in exp.ARMS:
            x, y, mask = self.maps(); mask[:, :, :3] = 0
            exp.partial_objective(x, y, mask, arm).backward()
            self.assertTrue(torch.equal(x.grad[:, :, :3], torch.zeros_like(x.grad[:, :, :3])))
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_masked_prediction_change_has_no_effect(self):
        for arm in exp.ARMS:
            x, y, mask = self.maps(); mask[:, :, :3] = 0
            changed = x.detach().clone(); changed[:, :, :3] = 100
            self.assertEqual(float(exp.partial_objective(x, y, mask, arm)),
                             float(exp.partial_objective(changed, y, mask, arm)))

    def test_weighted_focus(self):
        x, y, mask = self.maps()
        self.assertGreater(float(exp.partial_objective(x, y, mask, 'weighted_mse')),
                           float(exp.partial_objective(x, y, mask, 'mse')))

    def test_constant_error_normalized_weights(self):
        x, y, mask = self.maps()
        self.assertAlmostEqual(float(exp.partial_objective(y+.3, y, mask, 'weighted_mse')), .09, places=6)

    def test_empty_mask_rejected(self):
        x, y, mask = self.maps()
        with self.assertRaises(ValueError): exp.partial_objective(x, y, mask*0, 'weighted_awing')

    def test_nonbinary_mask_rejected(self):
        x, y, mask = self.maps()
        with self.assertRaises(ValueError): exp.partial_objective(x, y, mask*.5, 'mse')

    def test_target_out_of_range_rejected(self):
        x, y, mask = self.maps()
        with self.assertRaises(ValueError): exp.partial_objective(x, y*2, mask, 'weighted_awing')

    def test_nan_rejected(self):
        x, y, mask = self.maps(); y[0,0,0,0] = float('nan')
        with self.assertRaises(ValueError): exp.partial_objective(x, y, mask, 'mse')

    def test_unknown_arm_rejected(self):
        x, y, mask = self.maps()
        with self.assertRaises(ValueError): exp.partial_objective(x, y, mask, 'other')

    def test_heldout_optimizer_blocked(self):
        for role in ('source_held_out_development', 'external_development'):
            with self.assertRaises(ValueError):
                exp.update(None, None, dict(role=role, independent_ground_truth=False), 'mse')

    def test_false_groundtruth_promotion_blocked(self):
        with self.assertRaises(ValueError):
            exp.update(None, None, dict(role='licensed_AI_weak_train', independent_ground_truth=True), 'mse')

    def test_identical_schedule(self):
        orders = [exp.prior.input_order('expanded18') for _ in exp.ARMS]
        self.assertTrue(all(o == orders[0] for o in orders))
        self.assertEqual(sum(i >= 28 for i in orders[0]), 20)


if __name__ == '__main__':
    unittest.main()
