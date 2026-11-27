"""Upper-condition corruption and learning isolation safety tests."""
import unittest
import numpy as np
import torch
import upper_robust_v1 as exp


class UpperRobustTests(unittest.TestCase):
    def prompts(self):
        xy=np.full((2,17,2),[320.,180.]);valid=np.zeros((2,17),bool);valid[:,:11]=True
        return xy,valid

    def test_deterministic(self):
        xy,v=self.prompts();a=exp.corrupt(xy,v,3);b=exp.corrupt(xy,v,3)
        self.assertTrue(np.array_equal(a[0],b[0]));self.assertTrue(np.array_equal(a[1],b[1]));self.assertEqual(a[2],b[2])

    def test_originals_unchanged(self):
        xy,v=self.prompts();before=xy.copy();valid=v.copy();exp.corrupt(xy,v,2)
        self.assertTrue(np.array_equal(xy,before));self.assertTrue(np.array_equal(v,valid))

    def test_lower_coordinates_not_changed_or_used(self):
        xy,v=self.prompts();q,use,_=exp.corrupt(xy,v,5)
        self.assertTrue(np.array_equal(xy[:,11:],q[:,11:]));self.assertFalse(use[:,11:].any())

    def test_jitter_bound(self):
        xy,v=self.prompts();q,_,_=exp.corrupt(xy,v,5)
        self.assertLessEqual(float(np.abs(q-xy).max()),8.)

    def test_stress_distinct_seed(self):
        xy,v=self.prompts();q,_,_=exp.corrupt(xy,v,5);z,_,_=exp.corrupt(xy,v,5,True)
        self.assertFalse(np.array_equal(q,z));self.assertLessEqual(float(np.abs(z-xy).max()),12.)

    def test_drops_one_arm_point_each(self):
        xy,v=self.prompts();_,use,meta=exp.corrupt(xy,v,5)
        self.assertEqual(use.sum(1).tolist(),[10,10]);self.assertEqual(len(meta['dropped_upper']),2)

    def test_stress_drops_two_each(self):
        xy,v=self.prompts();_,use,meta=exp.corrupt(xy,v,5,True)
        self.assertEqual(use.sum(1).tolist(),[9,9]);self.assertEqual(len(meta['dropped_upper']),4)

    def test_minimum_two_retained(self):
        xy,v=self.prompts();v[:]=False;v[:,[5,7]]=True
        _,use,meta=exp.corrupt(xy,v,5,True)
        self.assertEqual(use.sum(1).tolist(),[2,2]);self.assertFalse(meta['dropped_upper'])

    def test_no_new_valid_points(self):
        xy,v=self.prompts();_,use,_=exp.corrupt(xy,v,5)
        self.assertFalse((use & ~v).any())

    def test_coordinates_in_bounds(self):
        xy,v=self.prompts();xy[0]=[0.,0.];xy[1]=[639.,359.]
        q,use,_=exp.corrupt(xy,v,5,True)
        self.assertTrue((q[use]>=0).all());self.assertTrue((q[use,0]<=639).all());self.assertTrue((q[use,1]<=359).all())

    def test_lower_leak_rejected(self):
        xy,v=self.prompts();v[0,13]=True
        with self.assertRaises(ValueError):exp.corrupt(xy,v,5)

    def test_missing_person_rejected(self):
        xy,v=self.prompts();v[0]=False
        with self.assertRaises(ValueError):exp.corrupt(xy,v,5)

    def test_nonfinite_rejected(self):
        xy,v=self.prompts();xy[0,0,0]=np.nan
        with self.assertRaises(ValueError):exp.corrupt(xy,v,5)

    def test_shape_rejected(self):
        xy,v=self.prompts()
        with self.assertRaises(ValueError):exp.corrupt(xy[:1],v[:1],5)

    def test_external_update_blocked(self):
        with self.assertRaises(ValueError):
            exp.update(None,None,dict(role='development_only',independent_ground_truth=False,upper_only=True,upper_valid=torch.zeros(2,17,dtype=torch.bool)))

    def test_groundtruth_promotion_blocked(self):
        with self.assertRaises(ValueError):
            exp.update(None,None,dict(role='licensed_AI_weak_train',independent_ground_truth=True,upper_only=True,upper_valid=torch.zeros(2,17,dtype=torch.bool)))

    def test_lower_update_blocked(self):
        valid=torch.zeros(2,17,dtype=torch.bool);valid[:,13]=True
        with self.assertRaises(ValueError):
            exp.update(None,None,dict(role='licensed_AI_weak_train',independent_ground_truth=False,upper_only=True,upper_valid=valid))


if __name__=='__main__':unittest.main()
