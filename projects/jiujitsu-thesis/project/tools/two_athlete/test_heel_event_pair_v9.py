import unittest
from heel_event_pair_v9 import select_pair,guard_ownership
from test_heel_event_body_v8 import pose


class PairTests(unittest.TestCase):
    def test_background_not_score_top_two(self):
        people=[pose(offset=0),pose(offset=60),pose(offset=400)]
        for i,p in enumerate(people):p['detector_score']=[.3,.4,.99][i]
        self.assertEqual(select_pair(people)['selected_indices'],[0,1])
    def test_missing_person_no_force(self):self.assertIsNone(select_pair([pose()])['selected_indices'])
    def test_indistinguishable_duplicate(self):self.assertIsNone(select_pair([pose(),pose(offset=1)])['selected_indices'])
    def test_equal_pair_cost_abstains(self):
        self.assertEqual(select_pair([pose(offset=120),pose(offset=60),pose(offset=180)])['status'],'unknown_ambiguous_pair')
    def test_incomplete_upper_abstains(self):
        p=pose();p['scores']=[0]*17;self.assertIsNone(select_pair([p,pose(offset=60)])['selected_indices'])
    def test_no_hands_abstains(self):
        p=pose();p['scores'][9]=0;p['scores'][10]=0
        self.assertIsNone(select_pair([p,pose(offset=60)])['selected_indices'])
    def test_order_permutation(self):
        self.assertEqual(select_pair([pose(offset=400),pose(offset=0),pose(offset=60)])['selected_indices'],[1,2])
    def test_unverified_not_physical_id(self):
        self.assertFalse(select_pair([pose(),pose(offset=60)])['physical_pair_verified'])
    def test_unknown_guard(self):
        m=dict(usable=False,target_candidate_track='c:g0:T0',side_unverified='left')
        self.assertFalse(guard_ownership([m],[pose(),pose(offset=60)],[pose(133),pose(133,60)],[0,1],80)['measurements'][0]['ownership_guard_passed'])
    def test_distinct_hip_supported(self):
        m=dict(usable=True,target_candidate_track='c:g0:T0',side_unverified='left')
        r=guard_ownership([m],[pose(),pose(offset=60)],[pose(133),pose(133,60)],[0,1],80)
        self.assertTrue(r['measurements'][0]['ownership_guard_passed']);self.assertFalse(r['measurements'][0]['physical_owner_verified'])
    def test_shared_joint_withholds_both(self):
        body=[pose(),pose(offset=60)];whole=[pose(133),pose(133,60)]
        whole[1]['xy'][13]=whole[0]['xy'][13]
        m=[dict(usable=True,target_candidate_track=f'c:g0:T{i}',side_unverified='left') for i in (0,1)]
        r=guard_ownership(m,body,whole,[0,1],80)
        self.assertEqual(len(r['conflicts']),1)
        self.assertTrue(all(not x['ownership_guard_passed'] for x in r['measurements']))
    def test_owner_ambiguity_withheld(self):
        m=dict(usable=True,target_candidate_track='c:g0:T0',side_unverified='left')
        r=guard_ownership([m],[pose(),pose(offset=1)],[pose(133),pose(133,1)],[0,1],80)
        self.assertFalse(r['measurements'][0]['ownership_guard_passed'])


if __name__=='__main__':unittest.main()
