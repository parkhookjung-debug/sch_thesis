import unittest
from copy import deepcopy
from lower_owner_supervised_score_v20 import decode
from test_lower_owner_reassociate_v18 import predictions


class TestOwnerDecode(unittest.TestCase):
    def test_identity_scores(self):
        p=predictions();r=decode(p,[-4 if x['slot']==0 else 4 for x in p]);self.assertEqual([x['slot'] for x in r],[x['slot'] for x in p])
    def test_swapped_scores(self):
        p=predictions();r=decode(p,[4 if x['slot']==0 else -4 for x in p]);self.assertEqual([x['slot'] for x in r],[1-x['slot'] for x in p])
    def test_capacity_even_same_logit(self):
        r=decode(predictions(),[10]*8)
        for kind in ('knee','ankle'):
            for slot in (0,1):self.assertEqual(sum(x['kind']==kind and x['slot']==slot for x in r),2)
    def test_no_coordinate_or_kind_change(self):
        p=predictions();before=deepcopy(p);r=decode(p,[4 if x['slot']==0 else -4 for x in p])
        self.assertEqual(p,before);self.assertEqual([(x['xy'],x['kind']) for x in r],[(x['xy'],x['kind']) for x in p])
    def test_missing_feature_kind_fallback(self):
        p=predictions();v=[4]*8;v[0]=None;r=decode(p,v)
        self.assertEqual([x['slot'] for x in r if x['kind']=='knee'],[x['slot'] for x in p if x['kind']=='knee'])
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):decode(predictions(),[float('inf')]*8)
    def test_count_rejected(self):
        with self.assertRaises(ValueError):decode(predictions(),[])
    def test_no_verified_identity(self):
        self.assertFalse(any(x['identity_verified'] or x['measurement_eligible'] for x in decode(predictions(),[0]*8)))


if __name__=='__main__':unittest.main()
