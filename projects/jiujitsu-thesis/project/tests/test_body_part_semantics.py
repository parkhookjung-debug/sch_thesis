import unittest
import numpy as np
import torch
from body_part_semantics import family_maps, sample_mass, surface_evidence
from schp_inference_adapter import EvalABN


class SurfaceTests(unittest.TestCase):
    def test_family_taxonomy(self):
        p = np.zeros((5, 9, 7)); p[:, :, 4] = .7; p[:, :, 5] = .3
        maps = family_maps(p)
        np.testing.assert_allclose(maps['arm'], .7); np.testing.assert_allclose(maps['leg'], .3)
    def test_invalid_probabilities(self):
        for p in (np.zeros((2, 2, 7)), np.ones((2, 2, 29)), np.full((2, 2, 7), np.nan)):
            with self.assertRaises(ValueError): family_maps(p)
    def test_bilinear_and_edge(self):
        field = np.array([[0., 1.], [2., 3.]])
        self.assertEqual(sample_mass(field, [[.5, .5]]), 1.5)
        self.assertEqual(sample_mass(field, [[1., 1.]]), 3.)
        self.assertIsNone(sample_mass(field, [[-1, 1]]))
    def evidence(self, arm, leg):
        return surface_evidence({'arm': np.full((20, 20), arm), 'leg': np.full((20, 20), leg)}, [2, 8], [16, 8])
    def test_arm_surface_never_proves_wrong_ownership(self):
        r = self.evidence(.7, .1)
        self.assertEqual(r['status'], 'incompatible_arm_surface')
        self.assertFalse(r['identity_verified']); self.assertFalse(r['visibility_verified']); self.assertFalse(r['measurement_eligible'])
    def test_leg_support_not_measurement(self):
        r = self.evidence(.1, .6)
        self.assertEqual(r['status'], 'leg_surface_supported_unverified'); self.assertFalse(r['measurement_eligible'])
    def test_mixed_or_background_indeterminate(self):
        for arm, leg in ((.4, .3), (0, 0), (.6, .3)):
            self.assertEqual(self.evidence(arm, leg)['status'], 'indeterminate_surface')
    def test_degenerate(self):
        r = surface_evidence({'arm': np.ones((20, 20)), 'leg': np.zeros((20, 20))}, [8, 8], [8, 8])
        self.assertEqual(r['status'], 'surface_unavailable')
    def test_abn_eval_abs_weight_and_epsilon(self):
        m = EvalABN(2, activation='none').eval()
        with torch.no_grad():
            m.weight.copy_(torch.tensor([-2., 0.])); m.bias.copy_(torch.tensor([.5, -.5]))
            m.running_mean.copy_(torch.tensor([3., -1.])); m.running_var.copy_(torch.tensor([4., 9.]))
        x = torch.arange(8.).reshape(1, 2, 2, 2)
        expected = (x-torch.tensor([3., -1.])[None, :, None, None])*torch.tensor([(2.+1e-5)/(4.+1e-5)**.5, 1e-5/(9.+1e-5)**.5])[None, :, None, None]+torch.tensor([.5, -.5])[None, :, None, None]
        torch.testing.assert_close(m(x), expected)
        self.assertEqual(set(m.state_dict()), {'weight', 'bias', 'running_mean', 'running_var'})
    def test_abn_no_training_and_activation(self):
        m = EvalABN(1)
        with self.assertRaises(RuntimeError): m(torch.ones((1, 1, 2, 2)))
        self.assertLess(float(m.eval()(torch.tensor([[[[-1.]]]])).detach()), 0)


if __name__ == '__main__': unittest.main()
