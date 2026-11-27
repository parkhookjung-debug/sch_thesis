"""Synthetic-only tests for the v86 judgement schema, aggregation and point-vs-judgement agreement."""
import copy
import unittest

import judge_v86 as J

MAN = dict(source_sha256='x' * 64, source_group='G00', images=[dict(source_frame_index=0), dict(source_frame_index=1)])
INST = {0: [dict(box=[0, 50, 10, 60], score=0.9, joints={}), dict(box=[0, 10, 10, 20], score=0.8, joints={})], 1: []}
DEF = {'0': dict(shot_or_replay_transition=False, position_name='other_entanglement'), '1': dict(shot_or_replay_transition=False, position_name='other_entanglement')}


def full(review, verdict='correct', occ='L0'):
    for f in review['frames']:
        for a in f['athletes'].values():
            for j in a.values(): j.update(occlusion=occ, verdict=verdict)
    return review


class SchemaTests(unittest.TestCase):
    def test_blank_defaults_and_head_up_rule(self):
        r = J.blank_review(MAN, INST, DEF)
        J.validate(r, MAN, INST)
        self.assertEqual(r['frames'][0]['athlete_instance'], {'A': 1, 'B': 0})       # higher box (smaller y1) is A
        self.assertEqual(r['frames'][1]['athlete_instance'], {'A': None, 'B': None})
        self.assertEqual(r['frames'][0]['shot_or_replay_transition'], False)

    def test_rules(self):
        r = J.blank_review(MAN, INST, DEF); r['reviewer_id'] = 'qa'
        f = r['frames'][0]; f['review_status'] = 'complete'; full({'frames': [f]})
        J.validate(r, MAN, INST)
        bad = copy.deepcopy(r); bad['frames'][0]['athletes']['A']['left_knee'] = dict(occlusion='L3', verdict='correct')
        self.assertRaises(ValueError, J.validate, bad, MAN, INST)
        bad = copy.deepcopy(r); bad['frames'][1]['athletes']['A']['left_knee'] = dict(occlusion='L0', verdict='correct')
        self.assertRaises(ValueError, J.validate, bad, MAN, INST)          # frame 1 has no instance
        bad = copy.deepcopy(r); bad['frames'][0]['athlete_instance'] = {'A': 0, 'B': 0}
        self.assertRaises(ValueError, J.validate, bad, MAN, INST)


class AggregationTests(unittest.TestCase):
    def test_records_and_summary(self):
        r = J.blank_review(MAN, INST, DEF); r['frames'][0]['review_status'] = 'complete'; full({'frames': [r['frames'][0]]}, 'opponent', 'L2')
        r['frames'][0]['athletes']['B']['left_hip'] = dict(occlusion='L3', verdict='undecidable')
        recs = J.records(r, 'leg_entanglement', 'G00')
        self.assertEqual(len(recs), 12)
        s = J.summarize(recs)
        self.assertEqual(s['all']['scored'], 11)
        self.assertEqual(s['all']['outcomes']['opponent_swap'], 11)
        self.assertEqual(s['by_occlusion']['L2']['correct_rate'], 0.0)

    def test_agreement_aligns_by_instance_not_label(self):
        r = J.blank_review(MAN, INST, DEF); r['frames'][0]['review_status'] = 'complete'; full({'frames': [r['frames'][0]]})
        # point eval called the athlete on instance 1 "B" (labels swapped vs judge) -> must still align
        pts = [dict(source_frame_index=0, instance=1, joint='left_knee', outcome='correct'),
               dict(source_frame_index=0, instance=0, joint='left_knee', outcome='position_drift')]
        a = J.agreement_with_points(r, pts)
        self.assertEqual(a['pairs'], 2)
        self.assertEqual(a['exact_agreement'], 0.5)

    def test_kappa(self):
        self.assertAlmostEqual(J.cohen_kappa([('a', 'a'), ('b', 'b')]), 1.0)


if __name__ == '__main__':
    unittest.main()
