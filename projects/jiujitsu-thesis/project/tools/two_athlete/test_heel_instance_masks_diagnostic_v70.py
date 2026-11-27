"""Sparse reference lookup semantics only, never segmentation benchmark accuracy."""
import unittest
import numpy as np
from heel_instance_masks_diagnostic_v70 import point_membership


class SparseMembership(unittest.TestCase):
    def setUp(self):
        self.m=np.zeros((2,360,640),np.uint8)
        self.p=[dict(owner='A',kind='knee',xy=[10.9,20.9])]
        self.mapping={0:'A',1:'B'}
    def state(self): return point_membership(self.m,self.p,self.mapping)[0]['state']
    def test_own_only_and_floor(self): self.m[0,20,10]=1; self.assertEqual(self.state(),'own_only')
    def test_rival_only(self): self.m[1,20,10]=1; self.assertEqual(self.state(),'rival_only')
    def test_both(self): self.m[:,20,10]=1; self.assertEqual(self.state(),'both')
    def test_neither(self): self.assertEqual(self.state(),'neither')
    def test_unknown_mapping(self): self.assertEqual(point_membership(self.m,self.p,None)[0]['state'],'unmapped')
    def test_invalid_mapping(self):
        with self.assertRaises(ValueError): point_membership(self.m,self.p,{0:'A',1:'A'})
    def test_outside_reference(self):
        self.p[0]['xy']=[640,1]
        with self.assertRaises(ValueError): self.state()
    def test_nonbinary(self):
        self.m[0,20,10]=2
        with self.assertRaises(ValueError): self.state()


if __name__=='__main__': unittest.main()
