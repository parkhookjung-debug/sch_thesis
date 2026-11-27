"""Synthetic-only tests for eval_v79 (hips in metrics, 2D knee angle, ownership-induced angle errors) and the v79 schema."""
import copy
import unittest

import eval_v77 as ev
import eval_v79 as e9
from landmark_review_v79 import blank_review, validate_review

GT = {'A': dict(box=[100, 100, 400, 500], left_hip=[200, 180], right_hip=[300, 180], left_knee=[200, 300], right_knee=[300, 300],
                left_ankle=[150, 450], right_ankle=[390, 400]),
      'B': dict(box=[500, 100, 800, 500], left_hip=[600, 180], right_hip=[700, 180], left_knee=[600, 300], right_knee=[700, 300],
                left_ankle=[600, 450], right_ankle=[700, 450])}
NAMES = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
IDX = dict(left_hip=11, right_hip=12, left_knee=13, right_knee=14, left_ankle=15, right_ankle=16)
META = {'G0': dict(condition='leg_entanglement', activity='demo', attire='gi', camera='fixed_or_steady', flag_background_people=False,
                   flag_referee=False, flag_text_overlay=False, flag_handheld=False)}
MANIFEST = dict(source_sha256='x'*64, images=[dict(source_frame_index=0, decoded_pts_s=0.0, width=1000, height=600, sha256='y'*64)])


def frame(occ='L0', lr=False):
    return dict(source_frame_index=0, decoded_pts_s=0.0, image='frames/00000.png', review_status='complete', shot_or_replay_transition=False,
                position_name='saddle', notes='',
                athletes=[dict(athlete_id=a, identity_visibility='identifiable', body_box=GT[a]['box'], lr_uncertain=lr,
                               keypoints={j: dict(xy=GT[a][j], occlusion=occ) for j in NAMES}) for a in ('A', 'B')])


def person(box, pts, score=0.9):
    xy = [[0., 0.]]*17; sc = [0.]*17
    xy = [list(p) for p in xy]
    for n, i in IDX.items(): xy[i] = list(pts[n]); sc[i] = score
    return dict(box_xyxy=box, xy=xy, scores=sc, lower={n: dict(xy=list(pts[n]), score=score) for n in NAMES if 'hip' not in n})


def preds(*people):
    return {'G0': dict(frames=[dict(source_frame_index=0, people=list(people))])}


class HipMetricTests(unittest.TestCase):
    def test_hips_scored_and_source_untouched(self):
        p = preds(person(GT['A']['box'], GT['A']), person(GT['B']['box'], GT['B']))
        before = copy.deepcopy(p)
        rows = e9.evaluate({'G0': dict(frames=[frame()])}, p, META, 0.05)
        self.assertEqual(len(rows), 12)
        self.assertEqual({r['joint_type'] for r in rows}, {'hip', 'knee', 'ankle'})
        self.assertEqual({r['outcome'] for r in rows}, {'correct'})
        self.assertEqual(p, before)
        self.assertNotIn('hip', ev.JOINT_TYPES)          # module constant restored


class KneeAngleTests(unittest.TestCase):
    def test_perfect_prediction_zero_error(self):
        recs = e9.knee_angles({'G0': dict(frames=[frame()])}, preds(person(GT['A']['box'], GT['A']), person(GT['B']['box'], GT['B'])), META)
        self.assertEqual(len(recs), 4)
        self.assertTrue(all(r['available'] and r['abs_error'] < 1e-6 and not r['opponent_sourced'] for r in recs))

    def test_opponent_ankle_makes_ownership_induced_error(self):
        wrong = dict(GT['A']); wrong['left_ankle'] = GT['B']['left_ankle']
        recs = e9.knee_angles({'G0': dict(frames=[frame()])}, preds(person(GT['A']['box'], wrong), person(GT['B']['box'], GT['B'])), META)
        r = next(x for x in recs if x['athlete'] == 'A' and x['side'] == 'left')
        self.assertTrue(r['opponent_sourced']); self.assertGreater(r['abs_error'], 10)
        s = e9.angle_summary(recs)
        self.assertEqual(s['all']['opponent_sourced'], 1)

    def test_missing_joint_makes_angle_unavailable(self):
        p = person(GT['A']['box'], GT['A']); p['scores'][11] = 0.1
        recs = e9.knee_angles({'G0': dict(frames=[frame()])}, preds(p, person(GT['B']['box'], GT['B'])), META)
        r = next(x for x in recs if x['athlete'] == 'A' and x['side'] == 'left')
        self.assertFalse(r['available'])

    def test_lr_uncertain_uses_best_side_chain(self):
        sw = dict(GT['A'])
        for j in ('hip', 'knee', 'ankle'): sw[f'left_{j}'], sw[f'right_{j}'] = GT['A'][f'right_{j}'], GT['A'][f'left_{j}']
        p = preds(person(GT['A']['box'], sw), person(GT['B']['box'], GT['B']))
        certain = e9.knee_angles({'G0': dict(frames=[frame()])}, p, META)
        uncertain = e9.knee_angles({'G0': dict(frames=[frame(lr=True)])}, p, META)
        a_c = next(x for x in certain if x['athlete'] == 'A' and x['side'] == 'left')
        a_u = next(x for x in uncertain if x['athlete'] == 'A' and x['side'] == 'left')
        self.assertLess(a_u['abs_error'], 1e-6); self.assertGreater(a_c['abs_error'], 1e-6)

    def test_l3_joint_excludes_angle(self):
        f = frame(); f['athletes'][0]['keypoints']['left_hip'] = dict(xy=None, occlusion='L3')
        recs = e9.knee_angles({'G0': dict(frames=[f])}, preds(person(GT['A']['box'], GT['A'])), META)
        self.assertFalse(any(r['athlete'] == 'A' and r['side'] == 'left' for r in recs))

    def test_angle_level_is_worst_joint(self):
        f = frame(); f['athletes'][0]['keypoints']['left_knee']['occlusion'] = 'L2'
        recs = e9.knee_angles({'G0': dict(frames=[f])}, preds(person(GT['A']['box'], GT['A'])), META)
        self.assertEqual(next(r for r in recs if r['athlete'] == 'A' and r['side'] == 'left')['occlusion'], 'L2')


class SchemaV79Tests(unittest.TestCase):
    def test_blank_and_complete(self):
        validate_review(blank_review(MANIFEST), MANIFEST)
        r = blank_review(MANIFEST); r['reviewer_id'] = 'qa'; r['frames'][0] = frame()
        validate_review(r, MANIFEST)
        bad = copy.deepcopy(r); del bad['frames'][0]['athletes'][0]['keypoints']['left_hip']
        self.assertRaises(ValueError, validate_review, bad, MANIFEST)

    def test_agreement_includes_hips(self):
        r = dict(frames=[frame()])
        a = e9.agreement(r, copy.deepcopy(r))
        self.assertEqual(a['occlusion_exact'], 1.0)
        self.assertEqual(sum(int(v) for k, v in a['occlusion_confusion'].items()), 12)


if __name__ == '__main__':
    unittest.main()
