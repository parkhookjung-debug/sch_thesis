import unittest
import numpy as np
from heel_score_fusion_v59 import PROTOCOL, head_key, mix, scaled_margin


class ScoreFusionTest(unittest.TestCase):
    def test_scoring_dependency_present(self):
        from heel_score_fusion_v59 import score
        self.assertTrue(callable(score))

    def test_scale_training_only(self):
        train = np.array([[0., -2.], [0., 2.]])
        a, scale = scaled_margin(np.array([[0., 1.]]), train)
        b, other = scaled_margin(np.array([[0., 100.]]), train)
        self.assertEqual(scale, other); self.assertEqual(scale, 2.)
        self.assertEqual(a[0], .5); self.assertEqual(b[0], 50.)

    def test_scale_floor(self):
        scores, scale = scaled_margin(np.array([[1., 2.]]), np.ones((3, 2)))
        self.assertEqual(scale, .1); self.assertEqual(scores[0], 10.)

    def test_no_centering_preserves_nonzero_sign(self):
        logits = np.array([[1., 2.], [4., 1.]])
        scores, _ = scaled_margin(logits, logits)
        np.testing.assert_array_equal(scores >= 0, logits.argmax(1) == 1)

    def test_bad_logit_shapes(self):
        with self.assertRaises(ValueError): scaled_margin(np.ones((2, 3)), np.ones((2, 2)))
        with self.assertRaises(ValueError): scaled_margin(np.ones((2, 2)), np.ones((0, 2)))

    def test_nonfinite_logits(self):
        with self.assertRaises(ValueError): scaled_margin(np.full((2, 2), np.nan), np.ones((2, 2)))

    def test_fusion_endpoints(self):
        a = np.array([1., 2.]); b = -a
        np.testing.assert_array_equal(mix(a, b, 1.), a)
        np.testing.assert_array_equal(mix(a, b, 0.), b)

    def test_equal_fusion(self):
        np.testing.assert_array_equal(mix([2., -2.], [0., 0.], .5), [1., -1.])

    def test_invalid_fusion(self):
        with self.assertRaises(ValueError): mix([0.], [0., 1.], .5)
        with self.assertRaises(ValueError): mix([0.], [0.], .33)
        with self.assertRaises(ValueError): mix([np.nan], [0.], .5)

    def test_head_key_distinguishes_seed_feature_and_order(self):
        key = head_key([0, 1], 2701, 'video')
        self.assertNotEqual(key, head_key([0, 1], 2702, 'video'))
        self.assertNotEqual(key, head_key([0, 1], 2701, 'resnet'))
        self.assertNotEqual(key, head_key([1, 0], 2701, 'video'))

    def test_head_key_shared_only_for_same_training_rows(self):
        self.assertEqual(head_key([0, 1], 2701, 'video'), head_key([0, 1], 2701, 'video'))

    def test_inputs_not_modified(self):
        a = np.array([[1., 2.], [3., 0.]]); before = a.copy()
        scaled_margin(a, a); mix(a[:, 0], a[:, 1], .5)
        np.testing.assert_array_equal(a, before)

    def test_training_budget_and_no_outer_updates(self):
        self.assertEqual(PROTOCOL['expected_unique_inner_heads'], 28*2*3)
        self.assertEqual(PROTOCOL['expected_inner_optimizer_steps'], 168*100)
        self.assertEqual(PROTOCOL['outer_heads_reused'], 48)
        self.assertEqual(PROTOCOL['new_encoder_examples'], 0); self.assertFalse(PROTOCOL['production_model_modified'])


if __name__ == '__main__': unittest.main()
