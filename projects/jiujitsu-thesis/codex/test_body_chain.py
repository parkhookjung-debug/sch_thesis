import copy
import unittest

import numpy as np

from body_chain import (extend,weak_chain_labels,ceiling,marginalize,conflict,
    graph_solve,decode,chain_counts,FEATURE_NAMES,NODE_NAMES,edge_features,contexts)
from joint_shank_decoder import SLOTS
from shank_quality import candidate_pools,features_for
from body_chain_diagnostics import category


def source():
    h=np.zeros((2,23,64,48),np.float32)
    for slot,(p,side,k,a) in enumerate(SLOTS):
        x=4+slot*10;h[p,k,25,x]=.8;h[p,a,45,x]=.8;h[p,11 if side=='left' else 12,10,x]=.7
    f=np.ones((1,384,16,12));m=np.zeros((2,2,16,12));m[0,0,2,3]=1;m[0,1,2,8]=1;m[1]=m[0,::-1]
    pools=candidate_pools(h);rows,_=features_for(pools,h,f,m)
    return h,f,m,pools,rows


def extended():
    h,f,m,pools,rows=source();triplets,x,refs=extend(pools,rows,h,f,m)
    return h,triplets,x,refs


def score_model(n=51,threshold=.5):
    return dict(n_features=n,mean=[0]*n,scale=[1]*n,coef=[0]*n,intercept=3.,threshold=threshold)


class BodyChainTests(unittest.TestCase):
    def test_shape(self):
        h,p,x,r=extended();self.assertEqual(x.shape,(4,51));self.assertEqual(len(NODE_NAMES),30)

    def test_no_mutation(self):
        h,f,m,p,x=source();before=copy.deepcopy(p);original=h.copy();extend(p,x,h,f,m)
        self.assertEqual(p,before);np.testing.assert_array_equal(h,original)

    def test_no_hip_no_chain(self):
        h,f,m,p,x=source();h[:,11:13]=0;q,y,r=extend(p,x,h,f,m)
        self.assertEqual(q,[[],[],[],[]]);self.assertEqual(y.shape,(0,51))

    def test_same_hip_knee_rejected(self):
        h,f,m,p,x=source();h[0,11]=0;h[0,11,25,4]=1;q,_,_=extend(p,x,h,f,m)
        self.assertEqual(q[0],[])

    def test_original_peak(self):
        h,p,x,r=extended()
        for pool in p:
            for c in pool:
                xx,yy=c['proposed_hip'];self.assertEqual(h[c['person'],c['hip_joint'],yy,xx],c['hip_score'])

    def test_partial_weight_unknown(self):
        h,p,x,r=extended();w=np.ones((2,23));w[0,11]=0
        self.assertEqual(weak_chain_labels(p,h,w)[0],-1)

    def test_positive_labels(self):
        h,p,x,r=extended();np.testing.assert_array_equal(weak_chain_labels(p,h,np.ones((2,23))),[1]*4)

    def test_negative_hip_label(self):
        h,p,x,r=extended();t=h.copy();t[0,11]=0;t[0,11,60,47]=1
        self.assertEqual(weak_chain_labels(p,t,np.ones((2,23)))[0],0)

    def test_ceiling(self):
        h,p,x,r=extended();self.assertEqual(ceiling(p,h,np.ones((2,23))),dict(known_weak_full_chains=4,accessible_weak_full_chains=4))

    def test_unknown_ceiling(self):
        h,p,x,r=extended();self.assertEqual(ceiling(p,h,np.zeros((2,23)))['known_weak_full_chains'],0)

    def test_invalid_context(self):
        h,f,m,p,x=source();f[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):extend(p,x,h,f,m)

    def test_bad_prompt(self):
        h,f,m,p,x=source();m[1]=m[0]
        with self.assertRaises(ValueError):contexts(f,m)

    def test_edge_finite(self):
        h,f,m,p,x=source();v,u,c=contexts(f,m);values=edge_features(v,[0,0],[47,63],u,0)
        self.assertEqual(len(values),7);self.assertTrue(np.isfinite(values).all())

    def test_local_hip_ambiguity(self):
        h,p,x,r=extended();q=copy.deepcopy(p[0][0]);q['proposed_hip']=[20,10];p[0].append(q)
        scores=[.9,.9,.9,.9,.9];result=marginalize(p,scores,.5)
        self.assertTrue(result[0][0]['hip_ambiguous'])

    def test_one_hip_null_margin(self):
        h,p,x,r=extended();result=marginalize(p,np.ones(4)*.53,.5)
        self.assertTrue(result[0][0]['hip_ambiguous'])

    def test_unique_hip(self):
        h,p,x,r=extended();result=marginalize(p,np.ones(4)*.9,.5)
        self.assertFalse(result[0][0]['hip_ambiguous'])

    def test_bad_score_count(self):
        h,p,x,r=extended()
        with self.assertRaises(ValueError):marginalize(p,[.9],.5)

    def test_conflicting_thigh(self):
        h,p,x,r=extended();a=marginalize(p,np.ones(4)*.9,.5)[0][0];b=copy.deepcopy(a);b['xy'][1]=[4,60]
        self.assertTrue(conflict(a,b))

    def test_contact_one_point_not_conflict(self):
        h,p,x,r=extended();a=marginalize(p,np.ones(4)*.9,.5)[0][0];b=copy.deepcopy(a);b['proposed_hip']=[40,10];b['xy'][1]=[40,60]
        self.assertFalse(conflict(a,b))

    def test_uncertain_hip_no_thigh_conflict(self):
        h,p,x,r=extended();a=marginalize(p,np.ones(4)*.9,.5)[0][0];b=copy.deepcopy(a);b['xy'][1]=[4,60];b['hip_ambiguous']=True
        self.assertFalse(conflict(a,b))

    def test_graph_tie_withheld(self):
        h,p,x,r=extended();q=marginalize(p,np.ones(4)*.9,.5);other=copy.deepcopy(q[0][0]);other['xy'][1]=[4,60]
        result=graph_solve([q[0],[],[other],[]])
        self.assertEqual(result['accepted'],0)

    def test_hip_hypothesis_not_observation(self):
        h,p,x,r=extended();result=decode(p,x,r,dict(hip_nodes=score_model(30),chain_edges=score_model()))
        for value in result.values():
            for d in value['decisions']:
                self.assertIsNone(d['hip']);self.assertFalse(d['hip_observed']);self.assertFalse(d['identity_verified']);self.assertFalse(d['measurement_eligible']);self.assertIsNone(d['risk_warning'])
                self.assertEqual(d['proposed_hip'],p[d['slot']][0]['proposed_hip'])

    def test_chain_metric(self):
        h,p,x,r=extended();result=decode(p,x,r,dict(hip_nodes=score_model(30),chain_edges=score_model()))
        self.assertEqual(chain_counts(result['chain_graph'],h,np.ones((2,23)))['within4_full_chain_miss_inclusive'],4)

    def test_order_rejected(self):
        h,p,x,r=extended();r.reverse()
        with self.assertRaises(ValueError):decode(p,x,r,dict(hip_nodes=score_model(30),chain_edges=score_model()))

    def test_diagnostic_no_raw(self):
        self.assertEqual(category([],[],{},np.zeros((3,2))),'no_raw_triplet_near_weak_target')

    def test_diagnostic_hip_ranking(self):
        h,p,x,r=extended();c=p[0][0];ref=np.array([c['proposed_hip'],*c['xy']])
        self.assertEqual(category([c],[],{},ref),'weak_match_lost_by_local_hip_ranking')

    def test_diagnostic_null(self):
        h,p,x,r=extended();c=p[0][0];ref=np.array([c['proposed_hip'],*c['xy']])
        self.assertEqual(category([c],[c],dict(xy=None,reason='null'),ref),'global_null')

    def test_diagnostic_hip_ambiguous(self):
        h,p,x,r=extended();c=p[0][0];ref=np.array([c['proposed_hip'],*c['xy']])
        self.assertEqual(category([c],[c],dict(xy=c['xy'],proposed_hip=None),ref),'emitted_shank_hip_ambiguous')

    def test_diagnostic_match(self):
        h,p,x,r=extended();c=p[0][0];ref=np.array([c['proposed_hip'],*c['xy']])
        self.assertEqual(category([c],[c],dict(xy=c['xy'],proposed_hip=c['proposed_hip'],candidate=c),ref),'emitted_near_weak_triplet')

    def test_diagnostic_other(self):
        h,p,x,r=extended();c=p[0][0];ref=np.array([c['proposed_hip'],*c['xy']]);q=copy.deepcopy(c);q['proposed_hip']=[40,50]
        self.assertEqual(category([c],[c],dict(xy=q['xy'],proposed_hip=q['proposed_hip'],candidate=q),ref),'selected_other_triplet')


if __name__=='__main__':unittest.main()
