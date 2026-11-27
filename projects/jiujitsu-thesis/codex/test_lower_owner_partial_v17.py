import copy
import unittest
import numpy as np
from lower_owner_partial_v17 import choose,lower,merge


def person(count=17):return dict(xy=np.full((count,2),[100,100]).tolist(),scores=[.8]*count,box_xyxy=[0,0,200,300])


class PartialTests(unittest.TestCase):
    def setUp(self):
        self.pair=dict(task={'key':'f'},scope='unknown',selected_people=[])
        self.native=dict(task={'key':'f'},retained_people=[person()])
    def test_single(self):self.assertEqual(choose(self.pair,self.native)['status'],'auxiliary_single_unverified')
    def test_pair_preserved(self):
        self.pair.update(scope='baseline_preserved',selected_people=[person(),person()]);self.assertIsNone(choose(self.pair,self.native)['person'])
    def test_future_or_other_frame(self):
        self.native['task']['key']='future'
        with self.assertRaises(ValueError):choose(self.pair,self.native)
    def test_none(self):self.native['retained_people']=[];self.assertIsNone(choose(self.pair,self.native)['person'])
    def test_multiple_no_force(self):self.native['retained_people']=[person(),person(),person()];self.assertIsNone(choose(self.pair,self.native)['person'])
    def test_search_rejected(self):
        self.native['retained_people'][0]['search_only']=True
        with self.assertRaises(ValueError):choose(self.pair,self.native)
    def test_impute_rejected(self):
        self.native['retained_people'][0]['imputed_measurement']=True
        with self.assertRaises(ValueError):choose(self.pair,self.native)
    def test_deepcopy(self):
        r=choose(self.pair,self.native);r['person']['xy'][0][0]=3;self.assertEqual(self.native['retained_people'][0]['xy'][0][0],100)
    def test_four_current_points(self):self.assertEqual(len(lower(person(),'f')),4)
    def test_133(self):self.assertEqual(len(lower(person(133),'f')),4)
    def test_unknown_owner(self):self.assertTrue(all(p['owner'] is None for p in lower(person(),'f')))
    def test_no_identity_or_measurement(self):self.assertTrue(all(not p['identity_verified'] and not p['measurement_eligible'] and p['velocity'] is None for p in lower(person(),'f')))
    def test_frame_namespace(self):self.assertNotEqual(lower(person(),'f')[0]['slot'],lower(person(),'g')[0]['slot'])
    def test_no_coordinate_average(self):
        p=person();p['xy'][13]=[23,41];self.assertEqual(lower(p,'f')[0]['xy'],[23.,41.])
    def test_bounds(self):
        p=person();p['xy'][13]=[640,30];self.assertEqual(len(lower(p,'f')),3)
    def test_nonpositive(self):
        p=person();p['scores'][13]=0;self.assertEqual(len(lower(p,'f')),3)
    def test_keep_original(self):
        p=[{'slot':0,'xy':[3,4]}];r=merge(p,[],'baseline_preserved');self.assertEqual(r,p);r[0]['xy'][0]=0;self.assertEqual(p[0]['xy'][0],3)
    def test_forbid_aux_primary(self):
        with self.assertRaises(ValueError):merge([{'slot':0}],[{'slot':'aux'}],'baseline_preserved')
    def test_auxiliary_allowed_unknown(self):self.assertEqual(len(merge([],lower(person(),'f'),'unknown')),4)
    def test_scope_rejected(self):
        with self.assertRaises(ValueError):merge([],lower(person(),'f'),'baseline_preserved')


if __name__=='__main__':unittest.main()
