"""Synthetic prompt and abstention contracts, not measured segmentation accuracy."""
import copy
import unittest
import numpy as np
import heel_instance_masks_v70 as m


class InstanceContracts(unittest.TestCase):
    def setUp(self):
        self.people=[]; self.pm=[]
        for shift in (0,200):
            xy=np.asarray([[50+shift+10*j,50+4*j] for j in range(23)],float)
            self.people.append(dict(xy=xy[:17].tolist(),scores=np.linspace(.3,.9,17).tolist()))
            self.pm.append(dict(xy=xy.tolist(),presence=np.ones(23).tolist(),visibility=np.linspace(.5,.99,23).tolist()))

    def test_rtmo_upper_only(self): self.assertEqual(m.ranked_points(self.people[0],'rtmo')['joints'],[12,11,10])
    def test_pm_visibility_upper_only(self): self.assertEqual(m.ranked_points(self.pm[0],'pmpose')['joints'],[12,11,10])
    def test_pm_all23(self): self.assertEqual(m.ranked_points(self.pm[0],'pmpose',False)['joints'],[22,21,20])
    def test_presence_excludes(self):
        self.pm[0]['presence'][12]=.1; self.assertNotIn(12,m.ranked_points(self.pm[0],'pmpose')['joints'])
    def test_visibility_excludes(self):
        self.pm[0]['visibility'][12]=.1; self.assertNotIn(12,m.ranked_points(self.pm[0],'pmpose')['joints'])
    def test_score_not_visibility(self): self.assertEqual(m.ranked_points(self.people[0],'rtmo')['basis'],'raw_response_not_visibility')
    def test_probability_no_fallback(self):
        self.pm[0]['visibility'][0]=2
        with self.assertRaises(ValueError): m.ranked_points(self.pm[0],'pmpose')
    def test_invalid_source(self):
        with self.assertRaises(ValueError): m.ranked_points(self.people[0],'unknown')
    def test_wrong_shape(self):
        self.people[0]['xy']=self.people[0]['xy'][:12]
        with self.assertRaises(ValueError): m.ranked_points(self.people[0],'rtmo')
    def test_single_point_supported(self):
        self.people[0]['scores']=[0]*17; self.people[0]['scores'][5]=.9
        self.assertEqual(m.ranked_points(self.people[0],'rtmo')['joints'],[5])
    def test_empty_prompts_unknown(self):
        self.people[0]['scores']=[0]*17
        self.assertFalse(m.prompt_pair(self.people,self.pm,'rtmo_upper')[0]['valid'])
    def test_duplicates_removed(self):
        self.pm[0]['xy'][11]=self.pm[0]['xy'][12]
        self.assertNotIn(11,m.ranked_points(self.pm[0],'pmpose')['joints'])
    def test_outside_point_removed(self):
        self.pm[0]['xy'][12]=[640,40]; self.assertNotIn(12,m.ranked_points(self.pm[0],'pmpose')['joints'])
    def test_tie_uses_joint_order(self):
        self.pm[0]['visibility']=[.9]*23; self.assertEqual(m.ranked_points(self.pm[0],'pmpose')['joints'],[0,1,2])
    def test_positive_only(self):
        p=m.prompt_pair(self.people,self.pm,'pmpose_upper'); self.assertEqual(p[0]['labels'],[1,1,1])
    def test_negative_other_only(self):
        p=m.prompt_pair(self.people,self.pm,'pmpose_upper_negative'); self.assertEqual(p[0]['labels'],[1,1,1,0,0,0])
    def test_contradictory_negatives_removed(self):
        p=m.prompt_pair(self.people,[self.pm[0],copy.deepcopy(self.pm[0])],'pmpose_upper_negative')
        self.assertEqual(p[0]['negative_joints'],[])
    def test_condition_unknown(self):
        with self.assertRaises(ValueError): m.prompt_pair(self.people,self.pm,'bad')
    def test_pair_not_forced(self):
        with self.assertRaises(ValueError): m.prompt_pair(self.people[:1],self.pm,'rtmo_upper')
    def test_overlapping_masks_allowed(self):
        p=m.prompt_pair(self.people,self.pm,'pmpose_upper'); masks=np.ones((2,360,640),np.uint8)
        d=m.mask_diagnostics(masks,p); self.assertEqual(d['pair_iou'],1); self.assertTrue(d['pose_available']); self.assertIsNone(d['segmentation_accuracy'])
    def test_empty_mask_no_pose(self):
        p=m.prompt_pair(self.people,self.pm,'pmpose_upper'); self.assertFalse(m.mask_diagnostics(np.zeros((2,360,640),np.uint8),p)['pose_available'])
    def test_missing_prompt_no_pose_even_nonempty_mask(self):
        p=m.prompt_pair(self.people,self.pm,'pmpose_upper'); p[0]['valid']=False
        self.assertFalse(m.mask_diagnostics(np.ones((2,360,640),np.uint8),p)['pose_available'])
    def test_mask_nonbinary_rejected(self):
        p=m.prompt_pair(self.people,self.pm,'pmpose_upper')
        with self.assertRaises(ValueError): m.mask_diagnostics(np.full((2,360,640),2,np.uint8),p)
    def test_no_pair_preserves_original(self):
        old={n:[dict(slot='unknown',xy=[10,20])] for n in m.METHODS[:3]}
        r=m.combine(old,[],{}); self.assertTrue(all(v==old['input_rtmw'] for v in r.values()))
        r['pmpose_all'][0]['xy'][0]=1; self.assertEqual(old['input_rtmw'][0]['xy'][0],10)
    def test_no_mask_fallback_on_failed_pair(self):
        old={n:[] for n in m.METHODS[:3]}; r=m.combine(old,self.people,{n:None for n in m.CONDITIONS})
        self.assertEqual(r['rtmo_upper'],[])
    def test_no_pair_with_pose_refused(self):
        with self.assertRaises(ValueError): m.combine({n:[] for n in m.METHODS[:3]},[],{'pmpose_all':[]})
    def test_no_measurement_claim(self):
        self.assertFalse(m.SETTINGS['measurement_eligible']); self.assertFalse(m.SETTINGS['persistent_ids'])
    def test_no_model_promotion(self): self.assertFalse(m.SETTINGS['model_promoted']); self.assertEqual(m.SETTINGS['training_steps'],0)
    def test_pmpose_baseline_same_decoded_points(self):
        pm=[dict(xy=p['xy'],scores=[1]*23) for p in self.pm]
        r=m.combine({n:[] for n in m.METHODS[:3]},self.people,{n:None for n in m.CONDITIONS},pm)
        self.assertEqual(len(r['pmpose_no_mask']),8); self.assertEqual(r['pmpose_no_mask'][0]['xy'],pm[0]['xy'][13])
        self.assertEqual(r['pmpose_no_mask'][0]['source'],'current_pmpose_box_slot_not_verified_athlete')
    def test_missing_one_condition_refused(self):
        with self.assertRaises(ValueError): m.combine({n:[] for n in m.METHODS[:3]},self.people,{'rtmo_upper':None})


if __name__=='__main__': unittest.main()
