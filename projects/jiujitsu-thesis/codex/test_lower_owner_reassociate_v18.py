import unittest
from copy import deepcopy
import numpy as np
from lower_owner_reassociate_v18 import reassociate,anchors,shared_scale,whole_assignment,hip_assignment,METHODS


def person(x):
    xy=np.zeros((17,2));scores=np.zeros(17)
    for j,loc in {5:(x,60),6:(x+20,60),11:(x,160),12:(x+20,160)}.items():xy[j]=loc;scores[j]=1
    return dict(xy=xy.tolist(),scores=scores.tolist())


def predictions():
    return [dict(slot=i,joint=j,kind='knee' if j<15 else 'ankle',xy=[40.+j,180.+i],raw_response=1.)
            for i in (0,1) for j in (13,14,15,16)]


class TestReassociate(unittest.TestCase):
    def setUp(self):self.people=[person(100),person(400)];self.pred=predictions()
    def test_identity(self):
        r=reassociate(self.people,self.people,self.pred,[])
        self.assertEqual(r['whole']['mapping'],[0,1])
        for m in METHODS:self.assertEqual([p['slot'] for p in r['methods'][m]],[p['slot'] for p in self.pred])
    def test_whole_swap(self):
        r=reassociate(self.people,self.people[::-1],self.pred,[])
        for m in ('whole_supported','whole_selective','hip_selective'):
            self.assertEqual([p['slot'] for p in r['methods'][m]],[1-p['slot'] for p in self.pred])
    def test_coordinates_exact(self):
        r=reassociate(self.people,self.people[::-1],self.pred,[])
        for pp in r['methods'].values():self.assertEqual([p['xy'] for p in pp],[p['xy'] for p in self.pred])
    def test_no_mutation(self):
        before=deepcopy((self.people,self.pred));reassociate(self.people,self.people[::-1],self.pred,[])
        self.assertEqual(before,(self.people,self.pred))
    def test_same_output_ambiguous(self):
        r=reassociate(self.people,[self.people[0]]*2,self.pred,[])
        self.assertIsNone(r['whole']['mapping'])
        self.assertTrue(all(p['slot'] is None for p in r['methods']['whole_selective']))
        self.assertEqual([p['slot'] for p in r['methods']['whole_supported']],[p['slot'] for p in self.pred])
    def test_hip_capacity(self):
        r=reassociate(self.people,[self.people[0]]*2,self.pred,[])
        self.assertTrue(all(p['slot'] is None for p in r['methods']['hip_selective']))
        self.assertEqual({x['status'] for x in r['hip']},{'owner_chain_capacity_conflict'})
    def test_missing_hip(self):
        outputs=deepcopy(self.people);outputs[0]['scores'][11]=0
        r=reassociate(self.people,outputs,self.pred,[])
        self.assertIsNone(r['methods']['hip_selective'][0]['slot'])
        self.assertIsNone(r['methods']['hip_selective'][2]['slot'])
    def test_missing_whole_anchors(self):
        outputs=deepcopy(self.people);outputs[0]['scores'][5]=outputs[0]['scores'][6]=0
        self.assertIsNone(reassociate(self.people,outputs,self.pred,[])['whole']['mapping'])
    def test_nonfinite_anchor_filtered(self):
        p=person(100);p['xy'][5][0]=float('nan');self.assertNotIn(5,anchors(p))
    def test_out_of_frame_anchor(self):
        p=person(100);p['xy'][5][0]=640;self.assertNotIn(5,anchors(p))
    def test_nonfinite_score(self):
        p=person(100);p['scores'][5]=float('inf');self.assertNotIn(5,anchors(p))
    def test_zero_scale(self):
        p=person(100);p['xy'][11]=p['xy'][5];p['xy'][12]=p['xy'][6]
        self.assertIsNone(shared_scale([anchors(p)]))
    def test_far_output_withheld(self):
        out=[person(245),person(245)];r=reassociate(self.people,out,self.pred,[])
        self.assertIsNone(r['whole']['mapping'])
    def test_auxiliary_exact(self):
        aux=[dict(slot='aux_single/frame',joint=13,kind='knee',xy=[1,2],owner=None,identity_verified=False)]
        r=reassociate([],[],[],aux)
        for m in METHODS:self.assertEqual(r['methods'][m],aux)
    def test_auxiliary_cannot_get_owner(self):
        with self.assertRaises(ValueError):reassociate([],[],[],[dict(slot=0,owner='A')])
    def test_pair_and_single_rejected(self):
        with self.assertRaises(ValueError):reassociate(self.people,self.people,self.pred,[dict(slot='aux')])
    def test_length_contract(self):
        with self.assertRaises(ValueError):reassociate(self.people[:1],self.people[:1],[],[])
    def test_primary_without_pair(self):
        with self.assertRaises(ValueError):reassociate([],[],self.pred,[])
    def test_bad_shape(self):
        with self.assertRaises(ValueError):anchors(dict(xy=[[1,2]],scores=[1]))
    def test_no_verified_identity(self):
        r=reassociate(self.people,self.people[::-1],self.pred,[])
        self.assertFalse(any(p['identity_verified'] or p['measurement_eligible'] for pp in r['methods'].values() for p in pp))
    def test_kind_capacity(self):
        r=reassociate(self.people,self.people[::-1],self.pred,[])
        for pp in r['methods'].values():
            for owner in (0,1):
                for kind in ('knee','ankle'):self.assertLessEqual(sum(p['slot']==owner and p['kind']==kind for p in pp),2)
    def test_no_ground_truth_api(self):
        import inspect
        self.assertEqual(list(inspect.signature(reassociate).parameters),['people','wholebody','primary','auxiliary'])


if __name__=='__main__':unittest.main()
