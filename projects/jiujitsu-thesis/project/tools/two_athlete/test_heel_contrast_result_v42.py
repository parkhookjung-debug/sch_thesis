import copy
import unittest
from pathlib import Path

import numpy as np

from heel_contrast_result_v42 import diagnose, report, prepared_protection
from test_heel_new_result_v39 import fixture


class ContrastResultTests(unittest.TestCase):
    def test_relative_preparation_path_scoped_and_not_cwd_dependent(self):
        root = Path('D:/Assign/JIUJITSU')
        source = {'output/heel_hard_negative_v41/review/cobrinha_metadata_audit.json': 'hash'}
        r = prepared_protection(root, source)
        self.assertEqual(r, {str(root/'data/derived/two_athlete/heel_hard_negative_v41/review/cobrinha_metadata_audit.json'): 'hash'})
        with self.assertRaises(ValueError):
            prepared_protection(root, {'../other.json': 'hash'})
    def test_domains_separate(self):
        r = diagnose(*fixture())
        self.assertEqual(r['domains']['BJJ']['seconds'], 4)
        self.assertEqual(r['domains']['Sambo_auxiliary']['seconds'], 2)
        self.assertNotIn('pooled_accuracy', r)

    def test_constants_share_same_known_centers(self):
        r = diagnose(*fixture())
        c = r['domains']['BJJ']['comparisons']
        self.assertEqual({v['center_metrics']['known_centers'] for v in c.values()}, {4})
        self.assertEqual(c['always_positive']['center_metrics']['confusion'], [[0, 2], [0, 2]])
        self.assertEqual(c['always_negative']['center_metrics']['confusion'], [[2, 0], [2, 0]])
        self.assertEqual(c['frozen_pre_review']['center_metrics']['balanced_accuracy'], 1.)

    def test_constant_time_rates(self):
        r = diagnose(*fixture())
        c = r['domains']['BJJ']['comparisons']
        self.assertEqual(c['always_positive']['non_target_time_specificity'], 0.)
        self.assertEqual(c['always_negative']['non_target_time_specificity'], 1.)
        self.assertEqual(c['always_negative']['interval_diagnostic']['target_time_recall'], 0.)

    def test_duplicate_center_rule_matches_pre_review(self):
        args = list(fixture())
        extra = dict(args[3][0], key='alias', end_s=2.5)
        args[3].append(extra)
        args[4] = np.append(args[4], 1)
        r = diagnose(*args)
        self.assertEqual(r['raw_centers'], 7)
        self.assertEqual(r['unique_centers'], 6)
        self.assertEqual(r['center_aliases'][0]['retained_key'], 'alias')
        self.assertEqual(r['domains']['BJJ']['center_metrics']['confusion'], [[1, 1], [0, 2]])

    def test_identical_times_across_clips_not_merged(self):
        r = diagnose(*fixture())
        self.assertEqual(r['unique_centers'], 6)
        self.assertEqual(r['center_aliases'], [])

    def test_unknown_not_negative(self):
        args = fixture()
        args[1]['clips']['bjj1']['segments'][0]['label'] = 'unassessable'
        r = diagnose(*args)
        self.assertEqual(r['unknown_centers'], 1)
        self.assertEqual(r['domains']['BJJ']['center_metrics']['known_centers'], 3)

    def test_excluded_scene_not_scored(self):
        args = fixture()
        c = args[1]['clips']['aux1']
        c['scene'] = 'unassessable_scene'
        for row in c['segments']:
            row.update(label='unassessable', evidence=[])
        r = diagnose(*args)
        self.assertEqual(r['domains']['Sambo_auxiliary']['center_metrics']['known_centers'], 0)
        self.assertIsNone(r['domains']['Sambo_auxiliary']['comparisons']['always_positive']['non_target_time_specificity'])

    def test_negative_only_balanced_accuracy_undefined(self):
        args = fixture()
        for row in args[1]['clips']['aux1']['segments']:
            row.update(label='other_or_none', evidence=[])
        r = diagnose(*args)
        m = r['domains']['Sambo_auxiliary']['comparisons']['always_positive']['center_metrics']
        self.assertIsNone(m['balanced_accuracy'])
        self.assertIsNone(m['positive_recall'])
        self.assertEqual(m['specificity'], 0.)

    def test_inputs_private_and_unchanged(self):
        args = fixture()
        before = copy.deepcopy(args)
        r = diagnose(*args)
        self.assertEqual(args[1], before[1])
        self.assertEqual(args[3], before[3])
        self.assertNotIn('PRIVATE', str(r) + report(r))

    def test_unsubmitted_and_qa_rejected(self):
        args = fixture()
        args[1]['submitted'] = False
        with self.assertRaises(ValueError):
            diagnose(*args)
        args = fixture()
        args[1]['qa_fixture'] = True
        with self.assertRaises(ValueError):
            diagnose(*args)

    def test_semantic_negatives_not_multiclass_proof(self):
        args = fixture()
        args[1]['clips']['bjj1']['segments'][0]['label'] = 'other_foot_control'
        r = diagnose(*args)
        self.assertFalse(r['readiness']['other_foot_classification_ready'])
        self.assertEqual(r['domains']['BJJ']['non_target_state_diagnostic']['other_foot_control']['centers'], 1)

    def test_no_train_independence_or_tap_claim(self):
        r = diagnose(*fixture())
        self.assertFalse(r['independent_test'])
        self.assertFalse(r['promoted_model'])
        self.assertFalse(r['tap_release_delay_ready'])
        self.assertEqual(r['optimizer_steps'], 0)
        self.assertIn('삼보 보조 자료는 주짓수 성적에 합산하지 않는다', report(r))


if __name__ == '__main__':
    unittest.main()
