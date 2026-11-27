"""Synthetic contracts only; these are not extra BJJ annotations or research fits."""
import copy
import unittest
import numpy as np
import heel_interaction_features_v67 as f
import heel_interaction_compare_v67 as c
from test_heel_wholebody_contact_v66 import example


class InteractionContracts(unittest.TestCase):
    def setUp(self):
        self.people=example()[0]
        self.x,self.m,self.available=f.window([self.people]*3)

    def test_dimensions_and_names(self):
        self.assertEqual(len(f.ANCHOR_NAMES),25); self.assertEqual(len(f.NAMES),101)
        self.assertEqual(self.x.shape,(101,)); self.assertTrue(self.available)

    def test_exchange_invariance(self):
        x,m,a=f.window([list(reversed(self.people))]*3)
        np.testing.assert_allclose(x,self.x,atol=1e-6); np.testing.assert_array_equal(m,self.m); self.assertEqual(a,self.available)

    def test_translation_invariance_inside_gates(self):
        people=copy.deepcopy(self.people)
        for p in people: p['xy']=(np.asarray(p['xy'])+[10,10]).tolist()
        x,m,a=f.window([people]*3)
        np.testing.assert_allclose(x,self.x,atol=1e-6); self.assertTrue(a)

    def test_scale_invariance_inside_gates(self):
        people=copy.deepcopy(self.people)
        for p in people: p['xy']=(np.asarray(p['xy'])*.8).tolist()
        x,m,a=f.window([people]*3)
        np.testing.assert_allclose(x,self.x,atol=1e-6); self.assertTrue(a)

    def test_reflection_invariance(self):
        people=copy.deepcopy(self.people)
        for p in people:
            xy=np.asarray(p['xy']); xy[:,0]=639-xy[:,0]; p['xy']=xy.tolist()
        x,m,a=f.window([people]*3)
        np.testing.assert_allclose(x,self.x,atol=1e-6); self.assertTrue(a)

    def test_missing_one_person_unknown(self):
        x,m,a=f.window([self.people[:1]]*3)
        self.assertFalse(a); self.assertFalse(m.any()); self.assertFalse(x.any())

    def test_extra_person_not_forced(self):
        extra=copy.deepcopy(self.people[0])
        extra['xy']=(np.asarray(extra['xy'])+[0,-60]).tolist()
        x,m,a=f.window([[*self.people,extra]]*3)
        self.assertFalse(a)

    def test_missing_hips_rejected(self):
        people=copy.deepcopy(self.people)
        for j in (11,12): people[0]['scores'][j]=.1
        self.assertFalse(f.window([people]*3)[2])

    def test_degenerate_torso_rejected(self):
        people=copy.deepcopy(self.people)
        for p in people:
            p['xy'][11]=p['xy'][5]; p['xy'][12]=p['xy'][6]
        self.assertFalse(f.window([people]*3)[2])

    def test_single_valid_anchor_not_enough(self):
        self.assertFalse(f.window([self.people,[],[]])[2])

    def test_two_anchors_endpoint_not_invented(self):
        x,m,a=f.window([self.people,self.people,[]])
        self.assertTrue(a); self.assertFalse(m[50:75].any()); self.assertFalse(x[50:75].any())

    def test_wrong_anchor_count_rejected(self):
        with self.assertRaises(ValueError): f.window([self.people])

    def test_projected_angle_not_torque(self):
        self.assertAlmostEqual(f.angle(np.array([1.,0]),np.zeros(2),np.array([0.,1])),.5)
        self.assertIsNone(f.METHOD['injury_probability']); self.assertFalse(f.METHOD['physical_owner_verified'])

    def test_degenerate_joint_angle_unknown(self):
        self.assertIsNone(f.angle(np.zeros(2),np.zeros(2),np.ones(2)))

    def test_low_joint_score_masks_distance(self):
        people=copy.deepcopy(self.people)
        for p in people:
            for j in (9,10): p['scores'][j]=.49
        x,m,a=f.anchor(people)
        self.assertTrue(a); self.assertFalse(m[1]); self.assertEqual(x[1],0)

    def test_no_tracking_or_label_inputs(self):
        self.assertFalse(f.METHOD['athlete_ids']); self.assertFalse(f.METHOD['temporal_tracking'])
        self.assertFalse(f.METHOD['feature_extraction_labels'])

    def test_train_only_observed_stats(self):
        x=np.zeros((3,101),np.float32); m=np.zeros_like(x,bool); a=np.ones(3,bool)
        x[:2,0]=[1,3]; m[:2,0]=True
        mean,scale=f.standardize_fit(x,m,a)
        self.assertEqual(mean[0],2); self.assertEqual(scale[0],1)
        self.assertEqual(mean[1],0); self.assertEqual(scale[1],1)

    def test_insufficient_stats_no_held_value(self):
        x=np.zeros((1,101),np.float32); m=np.zeros_like(x,bool); x[0,0]=100; m[0,0]=True
        mean,scale=f.standardize_fit(x,m,np.ones(1,bool))
        self.assertEqual(mean[0],0); self.assertEqual(scale[0],1)

    def test_unobserved_placeholder_rejected(self):
        x=np.zeros((1,101),np.float32); x[0,0]=1
        with self.assertRaises(ValueError): f.validate(x,np.zeros_like(x,bool),np.ones(1,bool))

    def test_wrong_mask_dtype_rejected(self):
        with self.assertRaises(ValueError): f.validate(self.x[None,:],self.m[None,:].astype(int),np.ones(1,bool))

    def test_quality_control_excludes_geometry(self):
        x=np.ones((2,101),np.float32); m=np.ones_like(x,bool); a=np.ones(2,bool)
        z=f.transform(x,m,a,np.zeros(101),np.ones(101),'quality_only')
        geometry=[i for i in range(101) if i not in f.QUALITY_COLUMNS]
        self.assertFalse(z[:,geometry].any()); self.assertTrue(z[:,f.QUALITY_COLUMNS].all())
        self.assertEqual(z.shape,(2,203))

    def test_quality_masks_matched(self):
        x=self.x[None,:]; m=self.m[None,:]; a=np.ones(1,bool)
        mean,scale=f.standardize_fit(x,m,a)
        q=f.transform(x,m,a,mean,scale,'quality_only'); z=f.transform(x,m,a,mean,scale,'interaction')
        np.testing.assert_array_equal(q[:,101:],z[:,101:])

    def test_missing_transform_zero(self):
        x=np.zeros((2,101),np.float32); m=np.zeros_like(x,bool); a=np.zeros(2,bool)
        self.assertFalse(f.transform(x,m,a,np.ones(101),np.ones(101),'interaction').any())

    def test_invalid_scale_rejected(self):
        with self.assertRaises(ValueError): f.transform(self.x[None,:],self.m[None,:],np.ones(1,bool),np.zeros(101),np.zeros(101),'interaction')

    def test_transform_clip(self):
        x=np.ones((1,101),np.float32)*100; m=np.ones_like(x,bool)
        z=f.transform(x,m,np.ones(1,bool),np.zeros(101),np.ones(101),'interaction')
        self.assertEqual(z[0,0],5)

    def test_zero_residual_exact_teacher(self):
        z=np.ones((4,203),np.float32); base=np.arange(8,dtype=np.float32).reshape(4,2)
        ll=c.auxiliary_forward(z,base,np.ones(4,bool),np.zeros((1,203)),np.zeros(1))
        np.testing.assert_array_equal(ll,base)

    def test_nonzero_missing_exact_teacher(self):
        z=np.ones((4,203),np.float32); base=np.arange(8,dtype=np.float32).reshape(4,2)
        ll=c.auxiliary_forward(z,base,np.zeros(4,bool),np.ones((1,203)),np.ones(1))
        np.testing.assert_array_equal(ll,base)

    def test_large_margin_preservation(self):
        base=np.asarray([[0,1],[1,0],[0,.01]],np.float32)
        ll=c.auxiliary_forward(np.ones((3,203),np.float32),base,np.ones(3,bool),-np.ones((1,203)),np.zeros(1))
        p=c.preservation(np.asarray([1,0,1]),base,ll,np.ones(3,bool))
        self.assertEqual(p['large_margin_predictions_preserved'],2); self.assertEqual(p['lost_positive'],1)

    def test_wrong_logit_shapes_rejected(self):
        with self.assertRaises(ValueError): c.auxiliary_forward(np.zeros((1,200)),np.zeros((1,2)),np.ones(1,bool),np.zeros((1,203)),np.zeros(1))

    def test_change_audit_both_directions(self):
        y=np.asarray([1,0]); base=np.asarray([[.1,0],[.1,0]],np.float32); ll=np.asarray([[0,.1],[0,.1]],np.float32)
        p=c.preservation(y,base,ll,np.ones(2,bool))
        self.assertEqual(p['corrected'],1); self.assertEqual(p['introduced'],1)
        self.assertEqual(p['recovered_positive'],1); self.assertEqual(p['added_false_positive'],1)

    def test_training_contracts(self):
        self.assertEqual(c.PROTOCOL['expected_new_auxiliaries']*c.PROTOCOL['steps'],9600)
        self.assertEqual(c.PROTOCOL['expected_new_auxiliaries']+c.PROTOCOL['expected_reused_teachers'],144)
        self.assertEqual(c.PROTOCOL['teacher_updates'],0); self.assertFalse(c.PROTOCOL['independent_test'])

    def test_synthetic_fit_missing_safe(self):
        rng=np.random.default_rng(4); z=rng.normal(size=(8,203)).astype(np.float32)
        base=np.zeros((8,2),np.float32); y=np.asarray([0,1]*4); available=np.ones(8,bool)
        result=c.fit(z,y,base,available,z,base,np.zeros(8,bool))
        np.testing.assert_array_equal(result['logits'],base); self.assertEqual(result['steps'],100)


if __name__=='__main__': unittest.main()
