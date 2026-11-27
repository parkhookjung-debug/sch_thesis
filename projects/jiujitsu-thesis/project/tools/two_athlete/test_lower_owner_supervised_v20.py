import unittest
import inspect
import numpy as np
import torch
from lower_owner_supervised_v20 import group_folds,sample,evidence,fit_normalization,OwnerKindHead,training_indices,loss


class TestSupervised(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        self.records=[dict(key='a1',source_group='A',source_sha256='one'),dict(key='a2',source_group='A',source_sha256='one'),
            dict(key='b1',source_group='B',source_sha256='two'),dict(key='b2',source_group='B',source_sha256='two')]
        self.x=torch.randn(5,2,48)
    def test_source_folds(self):
        folds=group_folds(self.records);self.assertEqual(len(folds),2)
        self.assertEqual(folds[0]['train_frames'],['b1','b2']);self.assertEqual(folds[0]['test_frames'],['a1','a2'])
    def test_duplicate_source_rejected(self):
        self.records[2]['source_sha256']='one'
        with self.assertRaises(ValueError):group_folds(self.records)
    def test_one_group_rejected(self):
        with self.assertRaises(ValueError):group_folds(self.records[:2])
    def test_training_group_guard(self):
        metadata=[dict(frame='a1',source_group='A'),dict(frame='b1',source_group='B')]
        fold=dict(held_out_source='A',train_frames=['a1','b1'],test_frames=[])
        with self.assertRaises(ValueError):training_indices(metadata,fold)
    def test_train_test_overlap(self):
        metadata=[dict(frame='a1',source_group='A'),dict(frame='a2',source_group='A')]
        with self.assertRaises(ValueError):training_indices(metadata,dict(held_out_source='B',train_frames=['a1','a2'],test_frames=['a1']))
    def test_empty_train_rejected(self):
        with self.assertRaises(ValueError):fit_normalization(self.x[:0])
    def test_finite_normalization(self):
        x=self.x.clone();x[0,0,0]=float('nan')
        with self.assertRaises(ValueError):fit_normalization(x)
    def test_zero_variance_floor(self):
        mean,scale=fit_normalization(torch.ones_like(self.x));self.assertTrue((scale>0).all())
    def test_train_only_stats(self):
        mean,scale=fit_normalization(self.x[:2]);np.testing.assert_allclose(mean.numpy(),self.x[:2].mean((0,1)).numpy())
        self.assertFalse(torch.equal(mean,fit_normalization(torch.cat((self.x[:2],self.x[2:]+1000)))[0]))
    def test_owner_swap_equivariance(self):
        m=OwnerKindHead(48);norm=fit_normalization(self.x);a,k=m(self.x,*norm);b,l=m(self.x.flip(1),*norm)
        torch.testing.assert_close(a,-b,rtol=0,atol=0);torch.testing.assert_close(k,l,rtol=0,atol=0)
    def test_no_identity_numeric_inputs(self):self.assertEqual(list(inspect.signature(OwnerKindHead.forward).parameters),['self','x','mean','scale'])
    def test_owner_bias_free(self):self.assertIsNone(OwnerKindHead(48).owner.bias)
    def test_kind_two_classes_only(self):self.assertEqual(OwnerKindHead(48).kind.out_features,2)
    def test_gradients_both_heads(self):
        m=OwnerKindHead(48);v,_=loss(m,self.x,torch.tensor([0,1,0,1,0]),torch.tensor([0,1,0,1,0]),fit_normalization(self.x));v.backward()
        self.assertGreater(float(m.owner.weight.grad.abs().sum()),0);self.assertGreater(float(m.kind.weight.grad.abs().sum()),0)
    def test_patch_outside_no_clamp(self):
        features=torch.ones(2,48,96,72);self.assertIsNone(sample(features,0,[.9,20]));self.assertIsNone(sample(features,0,[71,20]))
    def test_constant_feature_patch(self):
        features=torch.ones(2,48,96,72);torch.testing.assert_close(sample(features,0,[20,20]),torch.ones(48))
    def test_evidence_local(self):
        f=torch.ones(2,48,96,72);affines=np.array([[[1,0,0],[0,1,0]]]*2)
        self.assertEqual(evidence(f,affines,[[80,80]]*2,[120,120],'local').shape,(2,48))
    def test_evidence_route(self):
        f=torch.ones(2,48,96,72);affines=np.array([[[1,0,0],[0,1,0]]]*2)
        self.assertEqual(evidence(f,affines,[[80,80]]*2,[120,120],'upper_route').shape,(2,144))
    def test_missing_model_shoulders(self):
        f=torch.ones(2,48,96,72);affines=np.array([[[1,0,0],[0,1,0]]]*2)
        self.assertIsNone(evidence(f,affines,[None,[80,80]],[120,120],'upper_route'))
    def test_no_reference_in_feature_api(self):self.assertNotIn('reference',inspect.signature(evidence).parameters)


if __name__=='__main__':unittest.main()
