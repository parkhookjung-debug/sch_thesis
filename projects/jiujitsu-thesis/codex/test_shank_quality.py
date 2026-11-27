import copy
import unittest

import numpy as np

from joint_shank_decoder import SLOTS
from shank_quality import (candidate_pools,features_for,weak_labels,probability,
    choose_threshold,decode_scores,sample_feature,QUALITY_NAMES,TORSO_NAMES)


def data():
    h=np.zeros((2,23,64,48),np.float32)
    for p,_,k,a in SLOTS:
        h[p,k,10+20*p,10+k-13]=.25;h[p,a,20+20*p,10+a-15]=.27
    return h


def context():
    f=np.arange(384*16*12,dtype=float).reshape(1,384,16,12)/1000
    maps=np.zeros((2,2,16,12));maps[0,0,2,3]=1;maps[0,1,10,8]=1;maps[1]=maps[0,::-1]
    return f,maps


def model(n=12,threshold=.5):
    return dict(n_features=n,mean=[0]*n,scale=[1]*n,coef=[0]*n,intercept=2.,threshold=threshold)


class QualityTests(unittest.TestCase):
    def test_low_score_candidates_retained(self):
        self.assertEqual(sum(map(len,candidate_pools(data()))),4)

    def test_empty(self):
        self.assertEqual(candidate_pools(np.zeros((2,23,64,48))),[[],[],[],[]])

    def test_nonfinite(self):
        h=data();h[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):candidate_pools(h)

    def test_shape(self):
        with self.assertRaises(ValueError):candidate_pools(np.zeros((1,23,64,48)))

    def test_no_mutation(self):
        h=data();before=h.copy();candidate_pools(h);np.testing.assert_array_equal(h,before)

    def test_min_length(self):
        h=np.zeros_like(data());h[0,13,3,3]=.8;h[0,15,3,3]=.8
        self.assertEqual(candidate_pools(h)[0],[])

    def test_bound(self):
        h=np.zeros_like(data())
        for j in (13,15):
            for i in range(5):h[0,j,2+i*10,5+(j==15)*10]=.9-i*.1
        self.assertEqual(len(candidate_pools(h)[0]),6)

    def test_feature_shape(self):
        h=data();p=candidate_pools(h);f,m=context();rows,refs=features_for(p,h,f,m)
        self.assertEqual(rows.shape,(4,23));self.assertEqual(refs,[[0,0],[1,0],[2,0],[3,0]])
        self.assertEqual(len(QUALITY_NAMES),12);self.assertEqual(len(TORSO_NAMES),11)

    def test_features_empty(self):
        h=np.zeros_like(data());f,m=context();rows,refs=features_for(candidate_pools(h),h,f,m)
        self.assertEqual(rows.shape,(0,23));self.assertEqual(refs,[])

    def test_prompt_swap_required(self):
        h=data();f,m=context();m[1]=m[0]
        with self.assertRaises(ValueError):features_for(candidate_pools(h),h,f,m)

    def test_missing_prompt(self):
        h=data();f,m=context();m[:]=0
        with self.assertRaises(ValueError):features_for(candidate_pools(h),h,f,m)

    def test_nonfinite_context(self):
        h=data();f,m=context();f[0,0,0,0]=np.inf
        with self.assertRaises(ValueError):features_for(candidate_pools(h),h,f,m)

    def test_bilinear_endpoints(self):
        f=np.arange(384*16*12).reshape(384,16,12)
        np.testing.assert_array_equal(sample_feature(f,[47,63]),f[:,15,11])

    def test_bilinear_middle(self):
        f=np.zeros((384,16,12));f[:,:,1]=2
        np.testing.assert_allclose(sample_feature(f,[47/22,0]),np.ones(384))

    def test_unknown_labels_ignored(self):
        h=data();labels=weak_labels(candidate_pools(h),h,np.zeros((2,23)))
        np.testing.assert_array_equal(labels,[-1]*4)

    def test_positive_weak_labels(self):
        h=data();labels=weak_labels(candidate_pools(h),h,np.ones((2,23)))
        np.testing.assert_array_equal(labels,[1]*4)

    def test_partial_weight_unknown(self):
        h=data();w=np.ones((2,23));w[0,13]=0
        self.assertEqual(weak_labels(candidate_pools(h),h,w)[0],-1)

    def test_negative_weak_label(self):
        h=data();t=h.copy();t[0,13]=0;t[0,13,60,45]=1
        self.assertEqual(weak_labels(candidate_pools(h),t,np.ones((2,23)))[0],0)

    def test_export_probability(self):
        np.testing.assert_allclose(probability(model(),np.zeros((3,23))),1/(1+np.exp(-2)))

    def test_reject_invalid_scale(self):
        m=model();m['scale'][0]=0
        with self.assertRaises(ValueError):probability(m,np.zeros((1,23)))

    def test_threshold_fallback(self):
        self.assertEqual(choose_threshold(np.zeros(20),np.ones(20)*.9)['threshold'],1.)

    def test_threshold_support(self):
        self.assertEqual(choose_threshold(np.ones(11),np.ones(11)*.9)['threshold'],1.)

    def test_threshold_selection(self):
        self.assertFalse(choose_threshold(np.ones(20),np.ones(20)*.9)['fallback'])

    def test_decode_rescores_only(self):
        h=data();p=candidate_pools(h);f,m=context();x,r=features_for(p,h,f,m);before=copy.deepcopy(p)
        result=decode_scores(p,x,r,dict(quality_score=model(),torso_score=model(23)))
        self.assertEqual(p,before)
        for arm in ('quality_score','torso_score'):
            for d in result[arm]['decisions']:
                self.assertFalse(d['identity_verified']);self.assertFalse(d['measurement_eligible'])
                self.assertIsNone(d['hip']);self.assertIsNone(d['risk_warning'])
                if d['xy'] is not None:self.assertEqual(d['xy'],p[d['slot']][0]['xy'])

    def test_decode_ref_order(self):
        h=data();p=candidate_pools(h);f,m=context();x,r=features_for(p,h,f,m);r.reverse()
        with self.assertRaises(ValueError):decode_scores(p,x,r,dict(quality_score=model(),torso_score=model(23)))


if __name__=='__main__':unittest.main()
