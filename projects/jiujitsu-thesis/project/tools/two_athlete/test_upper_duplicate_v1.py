import unittest
import copy
import numpy as np
from upper_duplicate_v1 import suppress


def person(x=100.,score=.8):
    xy=np.tile([x,100.],(17,1));xy[5,0]-=20;xy[6,0]+=20
    return dict(xy=xy.tolist(),scores=np.ones(17).tolist(),detector_score=score,box=[0,0,640,360])


class DuplicateTests(unittest.TestCase):
    def test_same_upper_keeps_high_score(self):
        self.assertEqual(suppress([person(score=.5),person(score=.9)])['kept_indices'],[1])
    def test_distinct_people_not_removed(self):
        self.assertEqual(suppress([person(100),person(400)])['kept_indices'],[0,1])
    def test_third_distinct_person_not_forced_out(self):
        self.assertEqual(len(suppress([person(100),person(300),person(500)])['candidates']),3)
    def test_small_offset_duplicate(self):
        self.assertEqual(len(suppress([person(100),person(102)])['candidates']),1)
    def test_far_offset_retained(self):
        self.assertEqual(len(suppress([person(100),person(107)])['candidates']),2)
    def test_max_anchor_limit(self):
        p=person();p['xy'][0][0]+=7
        self.assertEqual(len(suppress([person(),p])['candidates']),2)
    def test_two_anchors_required(self):
        p=person();p['scores'][5]=p['scores'][6]=0
        self.assertEqual(len(suppress([person(),p])['candidates']),2)
    def test_lower_overlap_not_upper_duplicate(self):
        p=person(400);p['xy'][13:]=person()['xy'][13:]
        self.assertEqual(len(suppress([person(),p])['candidates']),2)
    def test_original_order_restored(self):
        self.assertEqual(suppress([person(100,.5),person(400,.9),person(401,.6)])['kept_indices'],[0,1])
    def test_input_unchanged(self):
        data=[person(),person(101)];old=copy.deepcopy(data);suppress(data);self.assertEqual(data,old)
    def test_empty_safe(self):self.assertEqual(suppress([])['candidates'],[])
    def test_nan_score_rejected(self):
        with self.assertRaises(ValueError):suppress([person(score=float('nan'))])


if __name__=='__main__':unittest.main()
