import unittest
from copy import deepcopy
import numpy as np
from lower_owner_temporal_raw_prepare_v19 import raw_queries
from test_lower_owner_temporal_v19 import pair


class TestRawSeeds(unittest.TestCase):
    def setUp(self):self.pair=pair();self.frame=np.full((360,640,3),80,np.uint8)
    def test_raw_all(self):self.assertEqual(len(raw_queries(self.pair,self.frame,0)),8)
    def test_no_agreement_required(self):
        self.pair['selected_people'][0]['xy'][13][0]+=100
        self.assertEqual(len(raw_queries(self.pair,self.frame,0)),8)
    def test_nonfinite_filtered(self):
        self.pair['wholebody'][0]['xy'][13][0]=float('nan')
        self.assertEqual(len(raw_queries(self.pair,self.frame,0)),7)
    def test_unknown_anatomy(self):
        q=raw_queries(self.pair,self.frame,0)
        self.assertFalse(any(x['identity_verified'] or x['seed_anatomy_verified'] for x in q))
    def test_no_mutation(self):
        before=deepcopy(self.pair);raw_queries(self.pair,self.frame,0);self.assertEqual(self.pair,before)


if __name__=='__main__':unittest.main()
