"""Nested selection must never fit or tune on an outer held source."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from heel_nested_svm_v58 import PROTOCOL, GRID, cached_fit, choose, combine, inner_schedule, runtime, selection_stats, unit_rows
from heel_setup_geometry_probe_v1 import write


def fixture():
    units = [dict(source_group=str(g)) for g in range(4) for _ in range(2)]
    return units, np.array([0, 1]*4, np.int64), list(range(6)), [6, 7]


class NestedSVMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): runtime()

    def test_combined_shape(self):
        r = combine(np.ones((3, 2)), np.ones((3, 4)))
        self.assertEqual(r['dual'].shape, (3, 6))

    def test_combined_norm(self):
        r = combine(np.ones((3, 2)), np.ones((3, 4)))
        for a in r.values(): np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.)

    def test_inputs_unchanged(self):
        a = np.ones((2, 3)); b = a.copy(); combine(a, b)
        np.testing.assert_array_equal(a, b)

    def test_bad_feature_input(self):
        with self.assertRaises(ValueError): unit_rows(np.zeros((2, 3)))
        with self.assertRaises(ValueError): unit_rows(np.full((2, 3), np.nan))
        with self.assertRaises(ValueError): combine(np.ones((2, 3)), np.ones((3, 3)))

    def test_dual_distance_equal_weight(self):
        a = np.array([[1., 0.], [0., 1.]])
        b = np.array([[1., 1.], [-1., 1.]])
        r = combine(a, b)
        d = lambda x: np.square(x[0]-x[1]).sum()
        self.assertAlmostEqual(d(r['dual']), (d(r['resnet'])+d(r['video']))/2)

    def test_kernel_training_block_sample_local(self):
        from sklearn.metrics.pairwise import rbf_kernel
        x = unit_rows(np.random.default_rng(1).normal(size=(6, 10)))
        k = rbf_kernel(x, gamma=4.)
        changed = x.copy(); changed[4:] *= -1
        np.testing.assert_allclose(k[:4, :4], rbf_kernel(changed, gamma=4.)[:4, :4], atol=1e-12)

    def test_inner_source_disjointness(self):
        units, y, train, held = fixture()
        for f in inner_schedule(units, y, train, held):
            self.assertFalse(set(f['train']) & set(f['held']))
            self.assertFalse(set(f['train']+f['held']) & set(held))
            self.assertTrue(all(units[i]['source_group'] != f['group'] for i in f['train']))

    def test_inner_coverage(self):
        units, y, train, held = fixture()
        folds = inner_schedule(units, y, train, held)
        self.assertEqual(sorted(i for f in folds for i in f['held']), train)

    def test_unknown_inner_training_rejected(self):
        units, y, train, held = fixture(); y[0] = -100
        with self.assertRaises(ValueError): inner_schedule(units, y, train, held)

    def test_duplicate_or_overlap_rejected(self):
        units, y, train, held = fixture()
        with self.assertRaises(ValueError): inner_schedule(units, y, train+[0], held)
        with self.assertRaises(ValueError): inner_schedule(units, y, train+[6], held)

    def test_partial_outer_source_leakage_rejected(self):
        units, y, train, held = fixture()
        with self.assertRaises(ValueError): inner_schedule(units, y, train+[6], [7])

    def test_insufficient_inner_groups_rejected(self):
        units, y, _, held = fixture()
        with self.assertRaises(ValueError): inner_schedule(units, y, [0, 1], held)

    def test_single_class_inner_fit_rejected(self):
        units, y, _, held = fixture(); y[:2] = 0; y[2:4] = 1
        with self.assertRaises(ValueError): inner_schedule(units, y, [0, 1, 2, 3], held)

    def test_outer_labels_do_not_affect_schedule(self):
        units, y, train, held = fixture()
        before = inner_schedule(units, y, train, held); y[held] = -100
        self.assertEqual(before, inner_schedule(units, y, train, held))

    def test_unknown_selection_label_rejected(self):
        with self.assertRaises(ValueError): selection_stats([-100, 0, 1], ['a']*3, [0., 0., 1.], 0.)

    def test_nonfinite_selection_rejected(self):
        with self.assertRaises(ValueError): selection_stats([0, 1], ['a']*2, [np.nan, 1.], 0.)

    def test_negative_only_group_excluded_only_from_macro(self):
        r = selection_stats([0, 1, 0], ['a', 'a', 'b'], [-1., 1., 1.], 0.)
        self.assertEqual(r['both_class_groups'], 1); self.assertEqual(r['group_macro_balanced_accuracy'], 1.)
        self.assertEqual(r['pooled']['specificity'], .5)

    def test_always_warning_not_feasible(self):
        r = selection_stats([0, 1], ['a']*2, [1., 1.], 0.)
        self.assertFalse(r['feasible']); self.assertEqual(r['pooled']['positive_recall'], 1.)

    def test_feasible_selection_priority(self):
        s = selection_stats([0, 1], ['a']*2, [-1., 1.], 0.)
        a = dict(config=GRID[0], threshold=0., scores=s)
        b = copy.deepcopy(a); b['scores']['feasible'] = False; b['scores']['group_macro_balanced_accuracy'] = 1.1
        self.assertIs(choose([b, a]), a)

    def test_tie_prefers_zero_and_smaller_C(self):
        s = selection_stats([0, 1], ['a']*2, [-1., 1.], 0.)
        a = dict(config=dict(C=.1, gamma=1.), threshold=0., scores=s)
        b = dict(config=dict(C=100., gamma=1.), threshold=0., scores=s)
        c = dict(config=dict(C=.1, gamma=1.), threshold=-.5, scores=s)
        self.assertIs(choose([c, b, a]), a)

    def test_threshold_equality_is_positive(self):
        s = selection_stats([0, 1], ['a']*2, [-1., 0.], 0.)
        self.assertEqual(s['pooled']['positive_recall'], 1.)

    def test_cached_fit_and_zero_new_fit_replay(self):
        from sklearn.metrics.pairwise import rbf_kernel
        x = np.array([[-1.], [1.], [-2.], [2.], [-.9], [.9]])
        y = np.array([0, 1, 0, 1, 0, 1], np.int64); k = rbf_kernel(x)
        with tempfile.TemporaryDirectory() as name:
            p = Path(name); write(p/'plan.json', {})
            args = (p/'job', p/'plan.json', k, y, [0, 1, 2, 3], [4, 5], GRID[0], dict(test=True))
            a, n = cached_fit(*args); b, m = cached_fit(*args)
            self.assertEqual((n, m), (1, 0)); np.testing.assert_array_equal(a, b)

    def test_tampered_cache_rejected(self):
        from sklearn.metrics.pairwise import rbf_kernel
        x = np.array([[-1.], [1.], [-2.], [2.], [-.9], [.9]])
        y = np.array([0, 1, 0, 1, 0, 1], np.int64); k = rbf_kernel(x)
        with tempfile.TemporaryDirectory() as name:
            p = Path(name); write(p/'plan.json', {})
            args = (p/'job', p/'plan.json', k, y, [0, 1, 2, 3], [4, 5], GRID[0], dict(test=True))
            cached_fit(*args); np.save(p/'job/decision.npy', np.zeros(2))
            with self.assertRaises(ValueError): cached_fit(*args)

    def test_accounting_and_nonclinical_contract(self):
        self.assertEqual(PROTOCOL['expected_inner_fits'], 3*8*12*7)
        self.assertFalse(PROTOCOL['solver']['probability']); self.assertIsNone(PROTOCOL['clinical_results'])
        self.assertFalse(PROTOCOL['production_model_modified']); self.assertEqual(PROTOCOL['new_encoder_examples'], 0)


if __name__ == '__main__': unittest.main()
