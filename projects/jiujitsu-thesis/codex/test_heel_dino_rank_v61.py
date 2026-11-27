"""Focused regression checks for ranking, unchanged CE, and source isolation."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
import heel_dino_rank_v61 as m
from heel_videomae_compare_v54 import fit


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 1, 0, 1], np.int64)
        self.units = [dict(source_group='s'+str(i//2), reference_set='r', clip='c') for i in range(4)]
        self.x = np.random.default_rng(8).normal(size=(4, 768)).astype(np.float32)
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)

    def test_source_pairs(self):
        pairs, counts = m.pair_groups(self.y, self.units, 'source_pair')
        self.assertEqual(len(pairs), 2); self.assertEqual(sum(c['pair_terms'] for c in counts), 2)
        self.assertEqual(pairs[0][0].tolist(), [0]); self.assertEqual(pairs[0][1].tolist(), [1])

    def test_clip_pairs(self):
        pairs, _ = m.pair_groups(self.y, self.units, 'clip_pair')
        self.assertEqual(len(pairs), 2)

    def test_separate_clips_not_paired(self):
        u = copy.deepcopy(self.units); u[0]['clip'] = 'other'
        p, c = m.pair_groups(self.y, u, 'clip_pair')
        self.assertEqual(len(p), 1); self.assertEqual(len(c), 3)

    def test_reference_sets_separated(self):
        u = copy.deepcopy(self.units); u[0]['reference_set'] = 'other'
        p, _ = m.pair_groups(self.y, u, 'clip_pair'); self.assertEqual(len(p), 1)

    def test_negative_only_group(self):
        y = np.array([0, 0, 0, 1]); p, c = m.pair_groups(y, self.units, 'source_pair')
        self.assertEqual(len(p), 1); self.assertEqual(c[0]['pair_terms'], 0)

    def test_unknown_rejected(self):
        with self.assertRaises(ValueError): m.pair_groups(np.array([-100, 1, 0, 1]), self.units, 'source_pair')

    def test_float_labels_rejected(self):
        with self.assertRaises(ValueError): m.pair_groups(self.y.astype(float), self.units, 'source_pair')

    def test_missing_identity_rejected(self):
        u = copy.deepcopy(self.units); u[0]['clip'] = ''
        with self.assertRaises(ValueError): m.pair_groups(self.y, u, 'clip_pair')

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValueError): m.pair_groups(self.y, self.units[:-1], 'source_pair')

    def test_no_pair_rejected(self):
        u = [dict(source_group=str(i)) for i in range(4)]
        with self.assertRaises(ValueError): m.pair_groups(self.y, u, 'source_pair')

    def test_gradient_direction(self):
        p, _ = m.pair_groups(self.y, self.units, 'source_pair')
        s = torch.zeros(4, requires_grad=True); m.pair_loss(s, p).backward()
        self.assertTrue((s.grad[[0, 2]] > 0).all()); self.assertTrue((s.grad[[1, 3]] < 0).all())

    def test_rank_offset_invariant(self):
        p, _ = m.pair_groups(self.y, self.units, 'source_pair')
        s = torch.tensor([0., 1., 2., 3.]); offsets = torch.tensor([2., 2., -3., -3.])
        self.assertEqual(float(m.pair_loss(s, p)), float(m.pair_loss(s+offsets, p)))

    def test_zero_coefficient_exact_ce(self):
        a = fit(self.x, self.y, self.x[:2], 2701)
        b = m.fit_rank(self.x, self.y, self.x[:2], self.units, 2701, 'source_pair', 0.)
        for key in ('weight', 'bias', 'logits', 'predictions'): np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a['initial_sha256'], b['initial_sha256'])
        self.assertEqual(a['train_class_weights'], b['train_class_weights'])

    def test_deterministic_exact_forward(self):
        a = m.fit_rank(self.x, self.y, self.x[:2], self.units, 2702, 'clip_pair')
        b = m.fit_rank(self.x, self.y, self.x[:2], self.units, 2702, 'clip_pair')
        np.testing.assert_array_equal(a['logits'], b['logits'])
        np.testing.assert_array_equal(a['logits'], m.forward(self.x[:2], a['weight'], a['bias']))
        self.assertEqual(a['steps'], 100)

    def test_nonfinite_features_rejected(self):
        x = self.x.copy(); x[0, 0] = np.nan
        with self.assertRaises(ValueError): m.fit_rank(x, self.y, x[:1], self.units, 1, 'source_pair')

    def test_wrong_dimension_rejected(self):
        with self.assertRaises(ValueError): m.fit_rank(self.x[:, :10], self.y, self.x[:1], self.units, 1, 'source_pair')

    def test_negative_coefficient_rejected(self):
        with self.assertRaises(ValueError): m.fit_rank(self.x, self.y, self.x[:1], self.units, 1, 'source_pair', -.1)

    def test_source_isolation(self):
        fold = dict(group='s1', held=[2, 3], training=dict(add_submitted_candidates=[0, 1]))
        m.split_check(self.units, self.y, fold)
        bad = copy.deepcopy(fold); bad['training']['add_submitted_candidates'].append(2)
        with self.assertRaises(ValueError): m.split_check(self.units, self.y, bad)
        bad = copy.deepcopy(fold); bad['held'] = [3, 3]
        with self.assertRaises(ValueError): m.split_check(self.units, self.y, bad)

    def test_scoring_dependency_and_denominator(self):
        units = [dict(cohort='old216'), dict(cohort='new350'), dict(cohort='new350')]
        groups = [dict(cohort='old216', scores=dict(windows=dict(balanced_accuracy=.5)),
                       diagnostic=dict(within_source_auc=.7, constant_known_output=True, positive_blind=True)),
                  dict(cohort='new350', scores=dict(windows=dict(balanced_accuracy=.8)),
                       diagnostic=dict(within_source_auc=.9, constant_known_output=False, positive_blind=False)),
                  dict(cohort='new350', scores=dict(windows=dict(balanced_accuracy=None)),
                       diagnostic=dict(within_source_auc=None, constant_known_output=True, positive_blind=False))]
        with patch.object(m, 'score', return_value=dict(windows={})) as scorer:
            s = m.scope_scores(dict(units=units), [0, 1, 2], [0, 1, 0], groups)
        self.assertEqual(scorer.call_count, 3)
        self.assertEqual(s['all566']['both_class_groups'], 2)
        self.assertEqual(s['all566']['constant_both_class_groups'], 1)
        self.assertAlmostEqual(s['all566']['group_macro_auc'], .8)

    def test_frozen_protocol(self):
        self.assertEqual(m.PROTOCOL['expected_new_heads']*100, m.PROTOCOL['expected_optimizer_steps'])
        self.assertEqual(m.PROTOCOL['expected_new_heads']+m.PROTOCOL['expected_reused_heads'], 144)
        self.assertFalse(m.PROTOCOL['independent_test']); self.assertFalse(m.PROTOCOL['threshold_tuning'])
        self.assertEqual(m.PROTOCOL['pair_weight'], .25); self.assertEqual(m.PROTOCOL['new_encoder_examples'], 0)


if __name__ == '__main__': unittest.main()
