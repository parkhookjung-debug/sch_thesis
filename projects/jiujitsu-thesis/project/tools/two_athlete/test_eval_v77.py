"""Synthetic-only tests for eval_v77 and the v77 annotation schema (no real labels involved)."""
import copy
import unittest

import eval_v77 as ev
from landmark_review_v77 import blank_review, validate_review

MANIFEST = dict(source_sha256='x'*64, images=[dict(source_frame_index=0, decoded_pts_s=0.0, width=1000, height=600, sha256='y'*64)])
GT = {'A': dict(box=[100, 100, 400, 500], left_knee=[200, 300], right_knee=[300, 300], left_ankle=[200, 450], right_ankle=[300, 450]),
      'B': dict(box=[500, 100, 800, 500], left_knee=[600, 300], right_knee=[700, 300], left_ankle=[600, 450], right_ankle=[700, 450])}


def frame(occ='L0', transition=False, lr=False):
    return dict(source_frame_index=0, decoded_pts_s=0.0, image='frames/00000.png', review_status='complete',
                shot_or_replay_transition=transition, position_name='saddle', notes='',
                athletes=[dict(athlete_id=a, identity_visibility='identifiable', body_box=GT[a]['box'], lr_uncertain=lr,
                               keypoints={j: dict(xy=GT[a][j], occlusion=occ) for j in ('left_knee', 'right_knee', 'left_ankle', 'right_ankle')})
                          for a in ('A', 'B')])


def pred(box, pts, score=0.9):
    return dict(box_xyxy=box, lower={j: dict(xy=list(pts[j]), score=score) for j in ('left_knee', 'right_knee', 'left_ankle', 'right_ankle')})


def outcomes(recs, athlete=None):
    return [r['outcome'] for r in recs if athlete is None or r['athlete'] == athlete]


class ScoringTests(unittest.TestCase):
    def test_perfect_predictions_are_correct(self):
        preds = [pred(GT['A']['box'], GT['A']), pred(GT['B']['box'], GT['B'])]
        self.assertEqual(set(outcomes(ev.score_frame(frame(), preds, 0.05))), {'correct'})

    def test_left_right_swap_within_athlete_is_still_correct(self):
        a = dict(GT['A']); a['left_knee'], a['right_knee'] = a['right_knee'], a['left_knee']
        preds = [pred(GT['A']['box'], a), pred(GT['B']['box'], GT['B'])]
        self.assertEqual(set(outcomes(ev.score_frame(frame(), preds, 0.05))), {'correct'})

    def test_opponent_leg_is_swap_not_drift(self):
        wrong = dict(GT['A']); wrong['left_ankle'] = GT['B']['left_ankle']; wrong['right_ankle'] = GT['B']['right_ankle']
        preds = [pred(GT['A']['box'], wrong), pred(GT['B']['box'], GT['B'])]
        rec = {(r['athlete'], r['joint']): r['outcome'] for r in ev.score_frame(frame(), preds, 0.05)}
        self.assertEqual(rec[('A', 'left_ankle')], 'opponent_swap')
        self.assertEqual(rec[('A', 'left_knee')], 'correct')

    def test_drift_and_missing(self):
        far = {j: [x + 120, y] for j, (x, y) in ((j, GT['A'][j]) for j in ('left_knee', 'right_knee', 'left_ankle', 'right_ankle'))}
        recs = ev.score_frame(frame(), [pred(GT['A']['box'], far), pred(GT['B']['box'], GT['B'], score=0.1)], 0.05)
        self.assertIn('position_drift', outcomes(recs, 'A'))
        self.assertEqual(set(outcomes(recs, 'B')), {'missing'})

    def test_undecidable_cases(self):
        preds = [pred(GT['A']['box'], GT['A']), pred(GT['B']['box'], GT['B'])]
        self.assertEqual(set(outcomes(ev.score_frame(frame(occ='L3'), preds, 0.05))), {'undecidable'})
        f = frame(); f['athletes'][0]['keypoints']['left_knee'] = dict(xy=None, occlusion='L2')
        self.assertEqual(outcomes(ev.score_frame(f, preds, 0.05), 'A')[0], 'undecidable')
        self.assertEqual(set(outcomes(ev.score_frame(frame(transition=True), preds, 0.05))), {'undecidable'})

    def test_no_detection_is_missing_not_dropped(self):
        recs = ev.score_frame(frame(), [], 0.05)
        self.assertEqual(len(recs), 8)
        self.assertEqual(set(outcomes(recs)), {'missing'})

    def test_oracle_assignment_never_worse_than_auto(self):
        merged = [0, 0, 1000, 600]   # one box covering both athletes, as seen in entangled scenes
        preds = [pred(merged, GT['B']), pred(GT['A']['box'], GT['A'])]
        auto = sum(o == 'correct' for o in outcomes(ev.score_frame(frame(), preds, 0.05)))
        oracle = sum(o == 'correct' for o in outcomes(ev.score_frame(frame(), preds, 0.05, mode='oracle_assignment')))
        self.assertGreaterEqual(oracle, auto)

    def test_bootstrap_bounds_and_determinism(self):
        rows = [dict(group=f'G{i % 5}', outcome='correct' if i % 3 else 'missing') for i in range(60)]
        a, b = ev.bootstrap(rows, n=300, seed=1), ev.bootstrap(rows, n=300, seed=1)
        self.assertEqual(a, b)
        self.assertTrue(0 <= a['lo'] <= a['hi'] <= 1)
        self.assertEqual(a['groups'], 5)

    def test_confidence_curve_coverage_monotone(self):
        rows = [dict(outcome='correct', score=s / 10) for s in range(10)] + [dict(outcome='undecidable', score=None)]
        cov = [c['coverage'] for c in ev.confidence_curve(rows)]
        self.assertEqual(cov, sorted(cov, reverse=True))


class SchemaTests(unittest.TestCase):
    def test_blank_review_passes(self):
        stats = validate_review(blank_review(MANIFEST), MANIFEST)
        self.assertFalse(stats['ground_truth_approved'])

    def test_complete_frame_requirements(self):
        r = blank_review(MANIFEST); r['reviewer_id'] = 'qa'; r['frames'][0] = frame()
        validate_review(r, MANIFEST)
        bad = copy.deepcopy(r); bad['frames'][0]['athletes'][0]['keypoints']['left_knee'] = dict(xy=None, occlusion='L0')
        self.assertRaises(ValueError, validate_review, bad, MANIFEST)
        bad = copy.deepcopy(r); bad['frames'][0]['athletes'][0]['keypoints']['left_knee'] = dict(xy=[1, 1], occlusion='L3')
        self.assertRaises(ValueError, validate_review, bad, MANIFEST)
        bad = copy.deepcopy(r); bad['frames'][0]['athletes'][0]['body_box'] = None
        self.assertRaises(ValueError, validate_review, bad, MANIFEST)
        bad = copy.deepcopy(r); bad['frames'][0]['position_name'] = 'heel_hook'
        self.assertRaises(ValueError, validate_review, bad, MANIFEST)

    def test_pending_l0_without_xy_is_allowed(self):
        r = blank_review(MANIFEST); r['frames'][0]['athletes'][0]['keypoints']['left_knee']['occlusion'] = 'L0'
        validate_review(r, MANIFEST)


if __name__ == '__main__':
    unittest.main()
