import unittest
import numpy as np
import torch
import upper_prompt_diagnostic_v1 as exp


class CorePromptTests(unittest.TestCase):
    def setUp(self):
        self.xy=np.zeros((2,17,2));self.valid=np.zeros((2,17),bool);self.valid[:,:11]=True

    def test_core_retains_original_points(self):
        q,v=exp.core_prompt(self.xy,self.valid)
        self.assertTrue(np.array_equal(q,self.xy));self.assertTrue(v[:,:7].all());self.assertFalse(v[:,7:].any())

    def test_no_mutation(self):
        q,v=exp.core_prompt(self.xy,self.valid);q[:]=99;v[:]=False
        self.assertEqual(self.xy.sum(),0);self.assertTrue(self.valid[:,:11].all())

    def test_missing_core_rejected_not_fallback(self):
        self.valid[1,:7]=False;self.valid[1,5]=True
        with self.assertRaises(ValueError):exp.core_prompt(self.xy,self.valid)

    def test_exactly_two_permitted(self):
        self.valid[:]=False;self.valid[:,[5,6]]=True
        _,v=exp.core_prompt(self.xy,self.valid);self.assertEqual(v.sum(),4)

    def test_lower_leak_rejected(self):
        self.valid[0,13]=True
        with self.assertRaises(ValueError):exp.core_prompt(self.xy,self.valid)

    def test_nonfinite_rejected_even_invalid_point(self):
        self.xy[0,16,0]=np.nan
        with self.assertRaises(ValueError):exp.core_prompt(self.xy,self.valid)

    def test_bad_shapes_rejected(self):
        with self.assertRaises(ValueError):exp.core_prompt(self.xy[0],self.valid)


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.full=torch.zeros(2,6,384,288);self.full[:,3:]=255
        self.core=self.full.clone();self.core[:,3:]=100

    def test_full_copy(self):
        x=exp.input_variant(self.full,self.core,'full');x.zero_();self.assertEqual(float(self.full.max()),255)

    def test_core_copy(self):
        x=exp.input_variant(self.full,self.core,'head_shoulders');x.zero_();self.assertEqual(float(self.core.max()),100)

    def test_zero_preserves_RGB(self):
        self.full[:,:3]=2;self.core[:,:3]=2
        x=exp.input_variant(self.full,self.core,'zero')
        self.assertTrue(torch.equal(x[:,:3],self.full[:,:3]));self.assertFalse(x[:,3:].any())
        self.assertTrue(self.full[:,3:].any())

    def test_changed_RGB_blocked(self):
        self.core[0,0,0,0]=1
        with self.assertRaises(ValueError):exp.input_variant(self.full,self.core,'full')

    def test_invalid_variant_blocked(self):
        with self.assertRaises(ValueError):exp.input_variant(self.full,self.core,'average')

    def test_invalid_shape_blocked(self):
        with self.assertRaises(ValueError):exp.input_variant(self.full[0],self.core,'zero')

    def test_nonfinite_input_blocked(self):
        self.full[0,5,0,0]=float('inf')
        with self.assertRaises(ValueError):exp.input_variant(self.full,self.core,'zero')

    def test_equal_weight_fusion(self):
        a=torch.ones(2,2,96,72);b=a*3
        self.assertTrue(torch.equal(exp.fuse(a,b),a*2));self.assertTrue(torch.equal(a,torch.ones_like(a)))

    def test_fusion_batch_permutation(self):
        a=torch.arange(2*2*96*72).reshape(2,2,96,72).float();b=a*.3
        self.assertTrue(torch.equal(exp.fuse(a,b).flip(0),exp.fuse(a.flip(0),b.flip(0))))

    def test_fusion_nonfinite_blocked(self):
        a=torch.ones(2,2,96,72);b=a.clone();b[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):exp.fuse(a,b)

    def test_zero_weak_contrast(self):
        maps=torch.zeros(2,2,96,72)
        p=[dict(owner=0,kind=0,heatmap_xy=torch.tensor([10.,20.]),ranking_eligible=True)]
        self.assertEqual(exp.contrast(maps,p)['values'],[0.])

    def test_ambiguous_point_excluded(self):
        p=[dict(ranking_eligible=False)]
        self.assertEqual(exp.contrast(torch.zeros(2,2,96,72),p)['eligible_weak_points'],0)


if __name__=='__main__':unittest.main()
