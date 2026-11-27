"""Training-only transform, preserved baseline and fixed sensitivity protocol."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import heel_feature_scale_v63 as m


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(9).normal(size=(4, 768)).astype(np.float32)
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)
        self.y = np.array([0, 1, 0, 1], np.int64)

    def test_baseline_identity(self):
        mean, scale = m.conditioning(self.x, 'baseline')
        np.testing.assert_array_equal(m.transform(self.x, mean, scale), self.x)
        self.assertEqual(scale, 1.)

    def test_fixed_scale(self):
        mean, scale = m.conditioning(self.x, 'scale_sqrt_d')
        self.assertEqual(scale, float(np.float32(np.sqrt(768.))))
        np.testing.assert_array_equal(m.transform(self.x, mean, scale), self.x*np.float32(scale))

    def test_training_mean(self):
        mean, scale = m.conditioning(self.x, 'train_center')
        np.testing.assert_array_equal(mean, self.x.mean(0, dtype=np.float64).astype(np.float32))
        self.assertEqual(scale, 1.)

    def test_centered_train_zero_mean(self):
        mean, scale = m.conditioning(self.x, 'train_center')
        np.testing.assert_allclose(m.transform(self.x, mean, scale).mean(0), 0., atol=1e-8)

    def test_combined(self):
        mean, scale = m.conditioning(self.x, 'train_center_scale')
        np.testing.assert_array_equal(m.transform(self.x, mean, scale), (self.x-mean)*np.float32(scale))

    def test_unknown_mode(self):
        with self.assertRaises(ValueError): m.conditioning(self.x, 'test_center')

    def test_wrong_dimension(self):
        with self.assertRaises(ValueError): m.conditioning(self.x[:, :512], 'baseline')

    def test_empty_train(self):
        with self.assertRaises(ValueError): m.conditioning(self.x[:0], 'baseline')

    def test_nonfinite_fit_input(self):
        x = self.x.copy(); x[0, 0] = np.nan
        with self.assertRaises(ValueError): m.conditioning(x, 'train_center')

    def test_nonfinite_transform(self):
        x = self.x.copy(); x[0, 0] = np.inf
        with self.assertRaises(ValueError): m.transform(x, np.zeros(768), 1.)

    def test_bad_mean(self):
        with self.assertRaises(ValueError): m.transform(self.x, np.zeros(512), 1.)
        mean = np.zeros(768); mean[0] = np.nan
        with self.assertRaises(ValueError): m.transform(self.x, mean, 1.)

    def test_invalid_scale(self):
        for value in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError): m.transform(self.x, np.zeros(768), value)

    def test_no_input_mutation(self):
        original = self.x.copy(); mean, scale = m.conditioning(self.x, 'train_center_scale')
        before = mean.copy(); m.transform(self.x, mean, scale)
        np.testing.assert_array_equal(self.x, original); np.testing.assert_array_equal(mean, before)

    def test_held_shift_not_centered_away(self):
        mean, scale = m.conditioning(self.x, 'train_center')
        h = self.x[:2]+10.; z = m.transform(h, mean, scale)
        self.assertGreater(float(z.mean()), 9.)
        np.testing.assert_array_equal(mean, m.conditioning(self.x, 'train_center')[0])

    def test_positive_scale_distance(self):
        mean, scale = m.conditioning(self.x, 'train_center_scale'); z = m.transform(self.x, mean, scale)
        self.assertAlmostEqual(float(np.linalg.norm(z[0]-z[1])/np.linalg.norm(self.x[0]-self.x[1])), scale, places=4)

    def test_affine_invertible(self):
        mean, scale = m.conditioning(self.x, 'train_center_scale')
        np.testing.assert_allclose(m.transform(self.x, mean, scale)/np.float32(scale)+mean, self.x, atol=1e-8)

    def test_deterministic_head(self):
        mean, scale = m.conditioning(self.x, 'train_center_scale'); z = m.transform(self.x, mean, scale)
        a = m.fit(z, self.y, z[:2], 2701); b = m.fit(z, self.y, z[:2], 2701)
        np.testing.assert_array_equal(a['logits'], b['logits'])
        np.testing.assert_array_equal(a['logits'], m.forward(z[:2], a['weight'], a['bias']))

    def test_baseline_exact_fit(self):
        mean, scale = m.conditioning(self.x, 'baseline'); z = m.transform(self.x, mean, scale)
        a = m.fit(self.x, self.y, self.x[:2], 2701); b = m.fit(z, self.y, z[:2], 2701)
        for k in ('weight', 'bias', 'logits', 'predictions'): np.testing.assert_array_equal(a[k], b[k])

    def test_paired_initial_parameters(self):
        mean, scale = m.conditioning(self.x, 'train_center_scale'); z = m.transform(self.x, mean, scale)
        a = m.fit(self.x, self.y, self.x[:2], 2702); b = m.fit(z, self.y, z[:2], 2702)
        self.assertEqual(a['initial_sha256'], b['initial_sha256'])
        self.assertEqual(a['train_class_weights'], b['train_class_weights'])

    def test_protocol(self):
        self.assertEqual(m.PROTOCOL['expected_new_heads']*100, 14400)
        self.assertEqual(m.PROTOCOL['expected_new_heads']+m.PROTOCOL['expected_reused_heads'], 192)
        for k in ('threshold_tuning', 'model_selection', 'independent_test', 'production_model_modified'): self.assertFalse(m.PROTOCOL[k])
        self.assertEqual(m.PROTOCOL['encoder_updates'], 0)

    def test_report_scoring_dependencies(self):
        scope = dict(windows=dict(balanced_accuracy=.5, positive_recall=.5, specificity=.5),
            group_macro_balanced_accuracy=.5, group_macro_auc=.5, constant_both_class_groups=2, both_class_groups=7)
        rows = [dict(seed=s, feature=f, mode=t, train_fold_mean_source_macro=.5, train_fold_mean_constant_groups=2,
            scopes={k: scope for k in ('old216', 'new350', 'all566')}) for s in m.PROTOCOL['seeds'] for f in m.FEATURES for t in m.MODES]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder); m.write(p/'comparison.json', dict(summaries=rows))
            for n in ('plan.json',): m.write(p/n, {})
            m.report(p); self.assertIn('video_baseline', (p/'report.md').read_text(encoding='utf-8'))
            m.report(p)


if __name__ == '__main__': unittest.main()
