"""Synthetic contracts only, not evidence of BJJ pose accuracy."""
import copy
import unittest
import numpy as np
import heel_mask_candidates_v69 as m


class CandidateContracts(unittest.TestCase):
    def setUp(self):
        self.cost=np.ones((2,2304)); self.cost[0,:32]=.1
        self.poses=[]; self.people=[]
        for shift in (0,250):
            xy=np.full((23,2),[100+shift,100.]); xy[13:17]=[120+shift,220.]
            self.poses.append(dict(xy=xy.tolist(),scores=np.ones(23).tolist()))
            self.people.append(dict(xy=xy[:17].tolist(),scores=np.ones(17).tolist(),
                box_xyxy=[50+shift,50,200+shift,300]))

    def test_mask_shape_dtype(self):
        a=m.rival_suppression(self.cost); self.assertEqual(a.shape,(2,360,640)); self.assertEqual(a.dtype,np.uint8)
    def test_rival_only_suppression(self):
        a=m.rival_suppression(self.cost); self.assertEqual(a[0,0,0],1); self.assertEqual(a[1,0,0],0)
    def test_ambiguous_kept(self):
        a=m.rival_suppression(np.ones_like(self.cost)); self.assertTrue(a.all())
    def test_unreachable_kept(self):
        self.cost[:,0]=np.inf; self.assertTrue(m.rival_suppression(self.cost)[:,0,0].all())
    def test_one_unreachable_kept(self):
        self.cost[1,0]=np.inf; self.assertTrue(m.rival_suppression(self.cost)[:,0,0].all())
    def test_negative_rejected(self):
        self.cost[0,0]=-1
        with self.assertRaises(ValueError): m.rival_suppression(self.cost)
    def test_nan_rejected(self):
        self.cost[0,0]=np.nan
        with self.assertRaises(ValueError): m.rival_suppression(self.cost)
    def test_bad_grid_rejected(self):
        with self.assertRaises(ValueError): m.rival_suppression(self.cost[:,:20])
    def test_slot_exchange_mask_symmetry(self):
        np.testing.assert_array_equal(m.rival_suppression(self.cost[::-1]),m.rival_suppression(self.cost)[::-1])
    def test_boxes_unchanged(self):
        self.assertEqual(m.boxes(self.people),[p['box_xyxy'] for p in self.people])
    def test_single_box_not_forced(self):
        with self.assertRaises(ValueError): m.boxes(self.people[:1])
    def test_invalid_box_rejected(self):
        self.people[0]['box_xyxy']=[0,0,0,100]
        with self.assertRaises(ValueError): m.boxes(self.people)
    def test_lower_four_per_person(self):
        p=m.lower_points(self.poses); self.assertEqual(len(p),8); self.assertEqual([x['joint'] for x in p[:4]],[13,14,15,16])
    def test_outside_candidate_not_filled(self):
        self.poses[0]['xy'][13]=[-5,200]; self.assertEqual(len(m.lower_points(self.poses)),7)
    def test_nonpositive_response_not_visible(self):
        self.poses[0]['scores'][13]=0; self.assertEqual(len(m.lower_points(self.poses)),7)
    def test_bad_pose_shape_rejected(self):
        self.poses[0]['xy']=self.poses[0]['xy'][:17]
        with self.assertRaises(ValueError): m.lower_points(self.poses)
    def test_torso_match_is_not_identity(self):
        r=m.torso_consistency(self.poses,self.people); self.assertTrue(all(x['consistent'] for x in r)); self.assertFalse(r[0]['physical_identity_verified'])
    def test_torso_swap_rejected(self):
        self.assertFalse(any(x['consistent'] for x in m.torso_consistency(self.poses[::-1],self.people)))
    def test_torso_missing_rejected(self):
        for p in self.poses: p['scores'][5:13]=[0]*8
        self.assertFalse(any(x['consistent'] for x in m.torso_consistency(self.poses,self.people)))
    def test_no_pair_preserves_singleton(self):
        original=[dict(slot='unassigned',joint=13,kind='knee',xy=[100,100],raw_response=1)]
        r,g=m.predictions(original,[],{}); self.assertEqual(g,[])
        self.assertTrue(all(x==original for x in r.values())); r['no_mask'][0]['xy'][0]=1
        self.assertEqual(original[0]['xy'][0],100)
    def test_no_pair_conditioned_refused(self):
        with self.assertRaises(ValueError): m.predictions([],[],{'no_mask':self.poses})
    def test_full_conditions_required(self):
        with self.assertRaises(ValueError): m.predictions([],self.people,{'no_mask':self.poses})
    def test_gate_preserves_coordinates_and_types(self):
        r,g=m.predictions([],self.people,{n:copy.deepcopy(self.poses) for n in m.CONDITIONS})
        self.assertEqual(r['appearance_history_025'],r['appearance_history_025_torso_gate'])
    def test_no_kinematic_or_clinical_claim(self):
        self.assertFalse(m.SETTINGS['measurement_eligible']); self.assertFalse(m.SETTINGS['independent_test']); self.assertFalse(m.SETTINGS['clinical_warning'])


if __name__=='__main__': unittest.main()
