import copy
import unittest
import numpy as np
from heel_setup_video_v1 import InteractionCandidates
from heel_setup_upper_pair_v1 import UpperPairCandidates, anchor_cost


def person(x):
    xy = [[x, 100] for _ in range(17)]
    xy[5], xy[6] = [x-15,100], [x+15,100]
    xy[11], xy[12] = [x-15,180], [x+15,180]
    xy[13], xy[14] = [x-15,220], [x+15,220]
    xy[15], xy[16] = [x-15,270], [x+15,270]
    return dict(xy=xy, scores=[.9]*17, detector_score=.9)


class Tests(unittest.TestCase):
    def test_missing_nose_is_not_imputed(self):
        people = [person(100),person(300)]
        for p in people:p['scores'][0]=0
        original = copy.deepcopy(people)
        self.assertEqual(InteractionCandidates().step(people,0)['status'],'unknown_upper_anchors')
        self.assertEqual(UpperPairCandidates().step(people,0)['status'],'geometry_only_unverified')
        self.assertEqual(original,people)

    def test_one_torso_chain(self):
        people = [person(100),person(300)]
        for p in people:
            for j in (0,6,12):p['scores'][j]=0
        self.assertEqual(UpperPairCandidates().step(people,0)['status'],'geometry_only_unverified')

    def test_no_shoulders(self):
        people = [person(100),person(300)]
        for p in people:p['scores'][5]=p['scores'][6]=0
        self.assertEqual(UpperPairCandidates().step(people,0)['status'],'unknown_upper_anchors')

    def test_no_torso_chain(self):
        people = [person(100),person(300)]
        for p in people:p['scores'][11]=p['scores'][12]=0
        self.assertEqual(UpperPairCandidates().step(people,0)['status'],'unknown_torso_scale')

    def test_not_force_two(self):
        for n in (0,1,3):
            self.assertEqual(UpperPairCandidates().step([person(100+i*100) for i in range(n)],0)['status'],'unknown_person_count')

    def test_detection_permutation(self):
        tracker = UpperPairCandidates()
        tracker.step([person(100),person(300)],0)
        row = tracker.step([person(302),person(102)],.24)
        self.assertTrue(row['continued'])
        self.assertEqual(row['detection_order'],[1,0])

    def test_ambiguous_association_abstains(self):
        tracker = UpperPairCandidates()
        tracker.step([person(100),person(160)],0)
        self.assertEqual(tracker.step([person(129),person(131)],.24)['status'],'unknown_temporal_association')

    def test_large_motion_abstains(self):
        tracker = UpperPairCandidates()
        tracker.step([person(100),person(300)],0)
        self.assertEqual(tracker.step([person(150),person(350)],.24)['status'],'unknown_temporal_association')

    def test_gap_resets_pending(self):
        tracker = UpperPairCandidates()
        tracker.step([person(100),person(300)],0)
        tracker.pending[(0,1,'left')]=0
        row = tracker.step([person(100),person(300)],1)
        self.assertFalse(row['continued'])
        self.assertEqual(tracker.generation,1)

    def test_nonmonotone(self):
        tracker = UpperPairCandidates()
        tracker.step([],1)
        with self.assertRaises(ValueError):tracker.step([],1)
        with self.assertRaises(ValueError):tracker.step([],float('nan'))

    def test_hidden_legs_remain_unknown(self):
        people = [person(100),person(300)]
        for p in people:
            for j in (13,14,15,16):p['scores'][j]=0
        result = UpperPairCandidates().step(people,0)
        self.assertEqual(len(result['rows']),4)
        self.assertTrue(all(r['pair_relational_temporal'] is None for r in result['rows']))
        self.assertFalse(result['setup_determined'])
        self.assertIsNone(result['injury_probability'])
        self.assertFalse(result['identity_verified'])

    def test_common_names_required(self):
        xy=np.zeros((17,2));left=np.zeros(17,bool);right=np.zeros(17,bool)
        left[[5,11]]=True;right[[6,12]]=True
        self.assertTrue(np.isinf(anchor_cost((xy,left),(xy,right))))


if __name__=='__main__':unittest.main()
