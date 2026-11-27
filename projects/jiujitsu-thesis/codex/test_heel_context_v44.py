import unittest

import numpy as np

from heel_context_prepare_v44 import valid_box,crop_key,METHOD
from heel_context_compare_v44 import compose,PROTOCOL


class ContextTests(unittest.TestCase):
    def test_box_limits_and_integer_contract(self):
        self.assertEqual(valid_box([0,0,640,360]),[0,0,640,360])
        for b in ([0,0,641,360],[2,0,1,300],[0.,0,100,100]):
            with self.assertRaises(ValueError):valid_box(b)

    def test_crop_key_bounds_and_source_content(self):
        self.assertEqual(crop_key('a',[0,0,100,100]),crop_key('a',[0,0,100,100]))
        self.assertNotEqual(crop_key('a',[0,0,100,100]),crop_key('a',[0,0,101,100]))
        self.assertNotEqual(crop_key('a',[0,0,100,100]),crop_key('b',[0,0,100,100]))

    def test_global_exact_not_reencoded(self):
        g=np.ones((4,512),np.float32);c=np.zeros((2,512),np.float32)
        self.assertTrue(np.array_equal(compose(g,c,[0,2],np.array([True,True]),'global_scene'),g))

    def test_fallback_exact_for_both_variants(self):
        g=np.arange(4*512,dtype=np.float32).reshape(4,512);c=np.zeros((2,512),np.float32)
        for variant in ('interaction_context','global_context_mean'):
            self.assertTrue(np.array_equal(compose(g,c,[0,2],np.array([False,False]),variant),g))

    def test_fusion_dimension_and_fixed_weight(self):
        g=np.ones((4,512),np.float32);c=np.full((2,512),3.,np.float32)
        r=compose(g,c,[0,2],np.array([True,False]),'global_context_mean')
        self.assertEqual(r.shape,g.shape)
        self.assertTrue(np.array_equal(r[0],np.full(512,2.,np.float32)))
        self.assertTrue(np.array_equal(r[2],g[2]))

    def test_context_only_uses_matching_row(self):
        g=np.ones((4,512),np.float32);c=np.vstack([np.full(512,4.,np.float32),np.full(512,8.,np.float32)])
        r=compose(g,c,[3,0],np.array([True,True]),'interaction_context')
        self.assertEqual(r[3,0],4.);self.assertEqual(r[0,0],8.)

    def test_inputs_not_mutated(self):
        g=np.ones((4,512),np.float32);c=np.full((2,512),3.,np.float32)
        before=g.copy();compose(g,c,[0,2],np.array([True,True]),'interaction_context')
        self.assertTrue(np.array_equal(g,before))

    def test_duplicate_row_rejected(self):
        with self.assertRaises(ValueError):compose(np.ones((4,512)),np.ones((2,512)),[0,0],np.array([True,True]),'interaction_context')

    def test_invalid_mask_or_row_rejected(self):
        for indices,mask in [([0,9],np.array([True,True])),([0,2],np.array([1,0]))]:
            with self.assertRaises(ValueError):compose(np.ones((4,512)),np.ones((2,512)),indices,mask,'interaction_context')

    def test_nonfinite_rejected(self):
        c=np.ones((2,512));c[0,0]=np.nan
        with self.assertRaises(ValueError):compose(np.ones((4,512)),c,[0,2],np.array([True,True]),'interaction_context')

    def test_no_tracking_or_gnn_claim(self):
        self.assertFalse(METHOD['physical_identity_verified'])
        self.assertFalse(METHOD['temporal_tracking'])
        self.assertFalse(PROTOCOL['relation_network_implemented'])
        self.assertFalse(PROTOCOL['promoted_model'])
        self.assertEqual(PROTOCOL['head_parameters'],1026)


if __name__=='__main__':unittest.main()
