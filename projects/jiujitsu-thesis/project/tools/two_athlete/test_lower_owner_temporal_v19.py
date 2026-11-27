import unittest
from copy import deepcopy
import inspect
import numpy as np
from lower_owner_temporal_v19 import patch,appearance,seed_queries,valid_sequence,validate_queries,lk_tracks,proposals,apply_proposal,SETTINGS
from test_lower_owner_reassociate_v18 import person,predictions


def pair():
    pp=[person(100),person(400)]
    for i,p in enumerate(pp):
        for j in (13,14,15,16):p['xy'][j]=[110.+i*300+j,220.+j];p['scores'][j]=1.
    return dict(task=dict(key='old'),selected_people=pp,wholebody=deepcopy(pp))


class TestTemporal(unittest.TestCase):
    def setUp(self):self.frame=np.full((360,640,3),80,np.uint8);self.pair=pair()
    def test_descriptor_normalized(self):self.assertAlmostEqual(sum(x*x for x in patch(self.frame,[100,100])),1.)
    def test_descriptor_same(self):self.assertEqual(appearance(patch(self.frame,[100,100]),patch(self.frame,[200,200])),0.)
    def test_descriptor_different(self):
        a=self.frame.copy();a[:]=[0,0,255];b=a.copy();b[:]=[255,0,0]
        self.assertAlmostEqual(appearance(patch(a,[100,100]),patch(b,[100,100])),1.)
    def test_descriptor_boundary(self):self.assertIsNone(patch(self.frame,[2,100]))
    def test_missing_appearance(self):self.assertIsNone(appearance(None,[1.]))
    def test_seed_pair(self):
        q=seed_queries(self.pair,self.frame,0);self.assertEqual(len(q),16)
        self.assertTrue(all(not x['identity_verified'] for x in q))
    def test_no_seed_from_one_person(self):
        p=deepcopy(self.pair);p['selected_people']=p['selected_people'][:1]
        self.assertEqual(seed_queries(p,self.frame,0),[])
    def test_disagreeing_lower_not_seed(self):
        p=deepcopy(self.pair);p['wholebody'][0]['xy'][13][0]+=20
        q=seed_queries(p,self.frame,0);self.assertFalse(any(x['slot']==0 and x['joint']==13 for x in q))
    def test_rival_duplicate_not_seed(self):
        p=deepcopy(self.pair);p['selected_people'][1]['xy'][13]=p['selected_people'][0]['xy'][13]
        q=seed_queries(p,self.frame,0);self.assertFalse(any(x['slot']==0 and x['joint']==13 for x in q))
    def test_future_query_rejected(self):
        q=seed_queries(self.pair,self.frame,1)
        with self.assertRaises(ValueError):validate_queries(q,2)
    def test_query_budget(self):
        q=seed_queries(self.pair,self.frame,0)*4
        with self.assertRaises(ValueError):validate_queries(q,2)
    def test_reverse_time(self):
        with self.assertRaises(ValueError):valid_sequence([self.frame]*2,[1,0])
    def test_ttl(self):
        with self.assertRaises(ValueError):valid_sequence([self.frame]*2,[0,1.1])
    def test_gap_withheld(self):self.assertEqual(valid_sequence([self.frame]*2,[0,.2])[1],'native_gap')
    def test_gray_jump_withheld(self):
        other=np.full_like(self.frame,255)
        self.assertEqual(valid_sequence([self.frame,other],[0,.1])[1],'gray_change_reset_not_verified_cut')
    def test_empty_lk(self):self.assertEqual(lk_tracks([self.frame]*2,[0,.1],[])['xy'],[])
    def test_texture_translation_lk(self):
        a=np.zeros_like(self.frame);a[130:194,130:194]=np.random.RandomState(17).randint(0,255,(64,64,3)).astype(np.uint8)
        b=np.zeros_like(a);b[130:194,133:197]=a[130:194,130:194]
        q=[dict(start=0,xy=[160,160],slot=0,kind='knee')];r=lk_tracks([a,b],[0,.1],q)
        self.assertTrue(r['valid'][0]);np.testing.assert_allclose(r['xy'][0],[163,160],atol=.2)
    def test_motion_owner_proposal(self):
        q=seed_queries(self.pair,self.frame,0);track=dict(xy=[x['xy'] for x in q],valid=[True]*len(q))
        p=[dict(slot=1,joint=13,kind='knee',xy=self.pair['wholebody'][0]['xy'][13])]
        result=proposals(self.pair['selected_people'],p,q,track,self.frame,False)
        self.assertEqual(result['slots'],[0])
    def test_rgb_owner_proposal(self):
        q=seed_queries(self.pair,self.frame,0);track=dict(xy=[x['xy'] for x in q],valid=[True]*len(q))
        p=[dict(slot=1,joint=13,kind='knee',xy=self.pair['wholebody'][0]['xy'][13])]
        self.assertEqual(proposals(self.pair['selected_people'],p,q,track,self.frame,True)['slots'],[0])
    def test_no_competitor_not_proof(self):
        q=seed_queries(self.pair,self.frame,0);valid=[not(x['kind']!='upper' and x['slot']==1) for x in q]
        p=[dict(slot=0,joint=13,kind='knee',xy=self.pair['wholebody'][0]['xy'][13])]
        self.assertEqual(proposals(self.pair['selected_people'],p,q,dict(xy=[x['xy'] for x in q],valid=valid),self.frame,False)['slots'],[None])
    def test_lost_upper_bridge(self):
        q=seed_queries(self.pair,self.frame,0);track=dict(xy=[x['xy'] for x in q],valid=[x['kind']!='upper' for x in q])
        self.assertEqual(proposals(self.pair['selected_people'],predictions(),q,track,self.frame,False)['usable_lower_queries'],0)
    def test_track_contract(self):
        with self.assertRaises(ValueError):proposals(self.pair['selected_people'],[],[{}],dict(xy=[],valid=[]),self.frame,False)
    def test_exact_coordinates_and_no_mutation(self):
        p=predictions();before=deepcopy(p);r=apply_proposal(p,[1-x['slot'] for x in p],False)
        self.assertEqual(p,before);self.assertEqual([x['xy'] for x in r],[x['xy'] for x in p])
    def test_supported_swap(self):
        p=predictions();r=apply_proposal(p,[1-x['slot'] for x in p],False)
        self.assertEqual([x['slot'] for x in r],[1-x['slot'] for x in p])
    def test_partial_collision_baseline(self):
        p=predictions();slots=[None]*len(p);slots[0]=1;r=apply_proposal(p,slots,False)
        self.assertEqual([x['slot'] for x in r],[x['slot'] for x in p])
    def test_selective_unknown(self):self.assertTrue(all(x['slot'] is None for x in apply_proposal(predictions(),[None]*8,True)))
    def test_selective_collision(self):
        r=apply_proposal(predictions(),[0]*8,True);self.assertTrue(all(x['slot'] is None for x in r))
    def test_no_ground_truth_api(self):self.assertNotIn('reference',inspect.signature(proposals).parameters)
    def test_no_verified_measurement(self):
        r=apply_proposal(predictions(),[None]*8,False)
        self.assertFalse(any(x['identity_verified'] or x['measurement_eligible'] for x in r))
    def test_count_contract(self):
        with self.assertRaises(ValueError):apply_proposal(predictions(),[],False)


if __name__=='__main__':unittest.main()
