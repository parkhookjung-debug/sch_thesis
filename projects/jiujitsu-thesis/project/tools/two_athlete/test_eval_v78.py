"""Synthetic-only tests for eval_v78 additions (ordered side matching, metadata strata, agreement)."""
import copy
import unittest

import eval_v78 as e8
from test_eval_v77 import GT, frame, pred

META = {f'G{i}': dict(condition='leg_entanglement' if i < 3 else 'comparison', attire='gi' if i % 2 else 'no_gi',
                      activity='demo', camera='fixed_or_steady', flag_background_people=i == 0, flag_referee=False,
                      flag_text_overlay=False, flag_handheld=False) for i in range(4)}


def review(f):
    return dict(frames=[f])


def preds_doc(people):
    return dict(frames=[dict(source_frame_index=0, people=people)])


class OrderedTests(unittest.TestCase):
    def setUp(self):
        a = dict(GT['A']); a['left_knee'], a['right_knee'] = a['right_knee'], a['left_knee']
        self.preds = preds_doc([pred(GT['A']['box'], a), pred(GT['B']['box'], GT['B'])])

    def test_side_swap_correct_unordered_but_not_ordered(self):
        ann, p = {'G0': review(frame())}, {'G0': self.preds}
        un = {(r['athlete'], r['joint']): r['outcome'] for r in e8.evaluate(ann, p, META, 0.05)}
        od = {(r['athlete'], r['joint']): r['outcome'] for r in e8.evaluate(ann, p, META, 0.05, matching='ordered')}
        self.assertEqual(un[('A', 'left_knee')], 'correct')
        self.assertNotEqual(od[('A', 'left_knee')], 'correct')
        self.assertEqual(od[('A', 'left_ankle')], 'correct')

    def test_ordered_excludes_lr_uncertain_athletes(self):
        rows = e8.evaluate({'G0': review(frame(lr=True))}, {'G0': self.preds}, META, 0.05, matching='ordered')
        self.assertEqual(rows, [])

    def test_unordered_matching_restored_after_ordered_run(self):
        e8.evaluate({'G0': review(frame())}, {'G0': self.preds}, META, 0.05, matching='ordered')
        self.assertIs(e8.ev.unordered.__name__, 'unordered')


class StrataTests(unittest.TestCase):
    def test_metadata_fields_and_ci_rule(self):
        p = preds_doc([pred(GT['A']['box'], GT['A']), pred(GT['B']['box'], GT['B'])])
        ann = {g: review(frame()) for g in META}
        rows = e8.evaluate(ann, {g: p for g in META}, META, 0.05)
        s = e8.summarize(rows, 'synthetic')
        self.assertEqual(s['primary_axis'], 'occlusion')
        self.assertIsNotNone(s['secondary']['by_condition']['leg_entanglement']['ci'])      # 3 groups
        self.assertIsNone(s['secondary']['by_condition']['comparison']['ci'])                 # 1 group
        self.assertIn('descriptive', s['secondary']['by_condition']['comparison']['ci_note'])
        self.assertIn('True', s['flags']['flag_background_people'])


class AgreementTests(unittest.TestCase):
    def test_kappa_known_values(self):
        self.assertAlmostEqual(e8.kappa([('a', 'a'), ('b', 'b')], ['a', 'b']), 1.0)
        self.assertAlmostEqual(e8.kappa([('a', 'b'), ('b', 'a')], ['a', 'b']), -1.0)

    def test_identical_reviews_agree(self):
        r = review(frame())
        a = e8.agreement(r, copy.deepcopy(r))
        self.assertEqual(a['occlusion_exact'], 1.0)
        self.assertEqual(a['coord_within_threshold'], 1.0)
        self.assertEqual(a['ab_label_swaps'], 0)

    def test_ab_label_swap_is_detected_and_aligned(self):
        r1 = review(frame()); r2 = copy.deepcopy(r1)
        r2['frames'][0]['athletes'][0]['athlete_id'], r2['frames'][0]['athletes'][1]['athlete_id'] = 'B', 'A'
        a = e8.agreement(r1, r2)
        self.assertEqual(a['ab_label_swaps'], 1)
        self.assertEqual(a['coord_within_threshold'], 1.0)

    def test_coordinate_disagreement(self):
        r1 = review(frame()); r2 = copy.deepcopy(r1)
        for k in r2['frames'][0]['athletes'][0]['keypoints'].values(): k['xy'] = [k['xy'][0] + 100, k['xy'][1]]
        a = e8.agreement(r1, r2)
        self.assertEqual(a['coord_within_threshold'], 0.5)


if __name__ == '__main__':
    unittest.main()
