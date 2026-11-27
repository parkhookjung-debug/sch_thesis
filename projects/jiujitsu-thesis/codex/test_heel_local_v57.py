"""Fixed local views and paired, equal-width classifier controls."""
import copy
import unittest

import numpy as np
from heel_local_compare_v57 import CONDITIONS, PROTOCOL
from heel_local_views_v57 import BOXES, METHOD, VIEWS, crop_pixels, normalize_rows, representations
from heel_videomae_compare_v54 import fit, PROTOCOL as OLD_PROTOCOL


def features():
    rng = np.random.default_rng(10)
    g = normalize_rows(rng.normal(size=(4, 768)))
    local = normalize_rows(rng.normal(size=(12, 768))).reshape(4, 3, 768)
    return g, local


class LocalViewsTest(unittest.TestCase):
    def test_views_fixed_and_square(self):
        self.assertEqual(len(VIEWS), 3)
        self.assertEqual(BOXES, ((0, 0, 360, 360), (140, 0, 500, 360), (280, 0, 640, 360)))
        self.assertTrue(all(b[2]-b[0] == b[3]-b[1] == 360 for b in BOXES))

    def test_complete_horizontal_coverage(self):
        covered = np.zeros(640, bool)
        for x0, _, x1, _ in BOXES: covered[x0:x1] = True
        self.assertTrue(covered.all())

    def test_no_vertical_cut(self):
        self.assertTrue(all(b[1] == 0 and b[3] == 360 for b in BOXES))

    def test_pixel_location(self):
        pixels = np.zeros((360, 640, 3), np.int32)
        pixels[:, :, 0] = np.arange(640)
        for view, b in zip(VIEWS, BOXES):
            result = crop_pixels(pixels, view)
            self.assertEqual(result.shape, (360, 360, 3))
            self.assertEqual(result[0, 0, 0], b[0]); self.assertEqual(result[0, -1, 0], b[2]-1)

    def test_crop_is_copy(self):
        pixels = np.zeros((360, 640, 3), np.uint8)
        crop_pixels(pixels, 'left')[:] = 255
        self.assertFalse(pixels.any())

    def test_bad_crop_contract(self):
        with self.assertRaises(ValueError): crop_pixels(np.zeros((224, 224, 3)), 'left')
        with self.assertRaises(ValueError): crop_pixels(np.zeros((360, 640, 3)), 'pose_selected')

    def test_local_scale(self):
        self.assertAlmostEqual(METHOD['local_linear_scale_vs_full_scene'], 16/9)
        self.assertFalse(METHOD['label_inputs'])

    def test_shapes_and_equal_capacity(self):
        g, local = features(); r = representations(g, local)
        self.assertEqual(tuple(r), CONDITIONS)
        self.assertTrue(all(a.shape == (4, 768) for a in r.values()))
        self.assertEqual(PROTOCOL['parameters'], 1538)

    def test_global_exact_reuse(self):
        g, local = features()
        np.testing.assert_array_equal(representations(g, local)['global_baseline'], g)

    def test_center_index(self):
        g, local = features()
        np.testing.assert_array_equal(representations(g, local)['center_only'], local[:, 1])

    def test_mean_and_fusion_formula(self):
        g, local = features(); r = representations(g, local)
        mean = normalize_rows(local.mean(1))
        np.testing.assert_array_equal(r['three_view_mean'], mean)
        np.testing.assert_array_equal(r['global_plus_local'], normalize_rows(g+mean))

    def test_unit_norms(self):
        g, local = features()
        for a in representations(g, local).values(): np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)

    def test_inputs_unchanged(self):
        g, local = features(); before = (g.copy(), local.copy())
        r = representations(g, local)
        for a in r.values(): a[:] = 0
        np.testing.assert_array_equal(g, before[0]); np.testing.assert_array_equal(local, before[1])

    def test_mean_permutation_invariant(self):
        g, local = features()
        np.testing.assert_allclose(representations(g, local)['three_view_mean'], representations(g, local[:, ::-1])['three_view_mean'], atol=1e-7)

    def test_shape_mismatch_rejected(self):
        g, local = features()
        with self.assertRaises(ValueError): representations(g, local[:3])
        with self.assertRaises(ValueError): representations(g[:, :512], local[:, :, :512])

    def test_nonfinite_and_bad_norm_rejected(self):
        g, local = features(); bad = local.copy(); bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError): representations(g, bad)
        with self.assertRaises(ValueError): representations(g, local*2)

    def test_zero_and_nan_normalization_rejected(self):
        with self.assertRaises(ValueError): normalize_rows(np.zeros((2, 768)))
        with self.assertRaises(ValueError): normalize_rows(np.full((2, 768), np.nan))
        with self.assertRaises(ValueError): normalize_rows(np.ones(768))

    def test_training_protocol_unchanged(self):
        for key in ('steps', 'lr', 'weight_decay'): self.assertEqual(PROTOCOL[key], OLD_PROTOCOL[key])
        self.assertFalse(PROTOCOL['model_selection']); self.assertFalse(PROTOCOL['threshold_tuning'])

    def test_fitting_deterministic_and_paired_initialization(self):
        g, local = features(); r = representations(g, local); y = np.array([0, 1, 0, 1], np.int64)
        a = fit(r['global_baseline'], y, g, 2701)
        b = fit(r['center_only'], y, g, 2701)
        repeated = fit(r['global_baseline'], y, g, 2701)
        self.assertEqual(a['initial_sha256'], b['initial_sha256'])
        np.testing.assert_array_equal(a['logits'], repeated['logits'])
        self.assertEqual(a['train_class_weights'], b['train_class_weights']); self.assertEqual(a['steps'], 100)

    def test_no_clinical_or_owner_claim(self):
        self.assertIsNone(PROTOCOL['clinical_results'])
        self.assertFalse(METHOD['athlete_owner_validated']); self.assertEqual(METHOD['encoder_updates'], 0)
        self.assertFalse(PROTOCOL['independent_test']); self.assertFalse(PROTOCOL['production_model_modified'])


if __name__ == '__main__': unittest.main()
