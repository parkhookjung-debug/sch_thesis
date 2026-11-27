import copy
import unittest
import numpy as np

from joint_shank_decoder import options,decode,solve,same_shank,weak_counts,to_image,peaks


class JointShankTests(unittest.TestCase):
    def maps(self):
        return np.zeros((2,23,64,48),np.float32)

    def candidate(self,x,quality=.4,owner=.5):
        return dict(xy=[[x,20],[x,30]],quality=quality,ownership_evidence=owner)

    def test_same_shank_conflict_allows_single_contact_joint(self):
        a=self.candidate(10);b=self.candidate(10);b['xy'][1][0]=20
        self.assertFalse(same_shank(a,b));self.assertTrue(same_shank(a,self.candidate(11)))

    def test_joint_assignment_uses_alternative_not_duplicate(self):
        pools=[[self.candidate(10)],[],[self.candidate(10,.3),self.candidate(30,.25)],[]]
        out=solve(pools,'exclusive')
        self.assertEqual(out['accepted'],2)
        self.assertEqual(out['decisions'][2]['xy'],[[30,20],[30,30]])

    def test_equal_owner_tie_does_not_invent_ownership(self):
        c=self.candidate(10)
        out=solve([[c],[],[copy.deepcopy(c)],[]],'exclusive')
        self.assertEqual(out['accepted'],0)

    def test_ownership_contrast_changes_decision_with_same_pool(self):
        pools=[[self.candidate(10,.4,-.5)],[],[self.candidate(10,.4,.5)],[]]
        out=solve(pools,'ownership')
        self.assertEqual(out['accepted'],1);self.assertIsNotNone(out['decisions'][2]['xy'])

    def test_zero_maps_all_null(self):
        result=decode(self.maps())
        self.assertTrue(all(x['accepted']==0 for x in result['arms'].values()))

    def test_scores_below_threshold_not_filled(self):
        data=self.maps();data[0,13,10,10]=.9;data[0,15,20,10]=.29
        self.assertEqual(len(options(data)[0][0]),0)

    def test_current_peak_coordinates_preserved(self):
        data=self.maps();data[0,13,10,10]=.9;data[0,15,20,10]=.8
        original=data.copy();pools,_=options(data)
        self.assertEqual(pools[0][0]['xy'],[[10,10],[10,20]])
        np.testing.assert_array_equal(data,original)

    def test_no_zero_length_shanks(self):
        data=self.maps();data[0,13,10,10]=.9;data[0,15,10,10]=.9
        self.assertFalse(options(data)[0][0])

    def test_invalid_input_and_arm_rejected(self):
        data=self.maps();data[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):decode(data)
        with self.assertRaises(ValueError):solve([[],[],[],[]],'unknown')

    def test_peaks_bounded_and_spatially_suppressed(self):
        a=np.ones((64,48),np.float32)
        out=peaks(a);self.assertEqual(len(out),3)
        self.assertTrue(all(np.linalg.norm(np.asarray(x['xy'])-y['xy'])>3 for i,x in enumerate(out) for y in out[:i]))

    def test_weak_denominator_keeps_missing_outputs(self):
        data=self.maps();data[0,13,10,10]=1.;data[0,15,20,10]=1.
        weights=np.zeros((2,23));weights[0,[13,15]]=1
        out=weak_counts(decode(self.maps())['arms']['ownership'],data,weights)
        self.assertEqual(out['weak_points'],2);self.assertEqual(out['within4_including_withheld_as_miss'],0)

    def test_exact_integer_udp_restore(self):
        meta=dict(input_size=[192,256],input_scale=[192,256],input_center=[96,128])
        self.assertEqual(to_image([[0,0],[47,63]],meta),[[0.,0.],[192.,256.]])

    def test_person_swap_is_equivariant(self):
        data=self.maps()
        for p,x in ((0,10),(1,30)):
            data[p,13,10,x]=.9;data[p,15,20,x]=.8
        a=decode(data);b=decode(data[::-1].copy())
        for arm in a['arms']:
            aa=a['arms'][arm]['decisions'];bb=b['arms'][arm]['decisions']
            self.assertEqual([d['xy'] for d in aa],[d['xy'] for d in bb[2:]+bb[:2]])

    def test_candidate_ceiling_counts_null_as_missing_not_inaccessible(self):
        from joint_shank_audit import pool_ceiling
        data=self.maps();data[0,13,10,10]=1.;data[0,15,20,10]=1.
        weights=np.zeros((2,23));weights[0,[13,15]]=1
        result=decode(data);ceiling=pool_ceiling(result,data,weights)
        self.assertEqual(ceiling['accessible_points_within4'],2)
        self.assertEqual(ceiling['accessible_complete_shanks_within4'],1)

    def test_frame_bounds_filter_is_shared_between_arms(self):
        from joint_shank_experiment import run_decoder
        data=self.maps();data[0,13,10,10]=1.;data[0,15,20,10]=1.
        meta=dict(input_size=[192,256],input_scale=[192,256],input_center=[96,128])
        result=run_decoder(data,meta,[192,256],(20,20))
        self.assertEqual(result['pool_counts'][0]['outside_image'],1)
        self.assertTrue(all(a['accepted']==0 for a in result['arms'].values()))

    def test_accepted_prediction_is_not_measurement(self):
        data=self.maps();data[0,13,10,10]=1.;data[0,15,20,10]=1.
        out=decode(data)['arms']['ownership']['decisions'][0]
        self.assertIsNotNone(out['xy']);self.assertFalse(out['measurement_eligible'])
        self.assertIsNone(out['hip']);self.assertIsNone(out['risk_warning'])

    def test_comparison_image_has_stable_dimensions(self):
        from joint_shank_experiment import picture
        source=dict(video_id='example',frame=1,predictions={},status='withheld')
        self.assertEqual(picture(np.zeros((200,300,3),np.uint8),source,None,[192,256]).size,(1440,820))

    def test_score_diagnosis_separates_location_from_confidence(self):
        from joint_shank_diagnostics import score_counts
        h=self.maps();t=self.maps();h[0,13,10,10]=.2;t[0,13,10,10]=1.
        w=np.zeros((2,23));w[0,13]=1
        out=score_counts(h,t,w)
        self.assertEqual(out['strongest_peak_within4'],1);self.assertEqual(out['near_peak_below_score03'],1)
        self.assertIsNone(out['independent_accuracy'])

    def test_score_diagnosis_rejects_invalid_labels(self):
        from joint_shank_diagnostics import score_counts
        w=np.zeros((2,23));w[0,13]=.5
        with self.assertRaises(ValueError):score_counts(self.maps(),self.maps(),w)


if __name__=='__main__':unittest.main()
