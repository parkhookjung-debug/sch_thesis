"""Spatial pooling, exact baseline anchoring and leakage/frozen parameter tests."""
import unittest
import numpy as np
from heel_spatial_tokens_v55 import pool_tokens,tile_indices
from heel_spatial_attention_v55 import spatial_forward,fit,replay,PROTOCOL


def fixture():
    rng=np.random.default_rng(55);g=rng.normal(size=(6,768)).astype(np.float32);g/=np.linalg.norm(g,axis=-1,keepdims=True)
    t=rng.normal(size=(6,35,768)).astype(np.float32);t/=np.linalg.norm(t,axis=-1,keepdims=True)
    w=rng.normal(size=(2,768)).astype(np.float32)*.03;b=np.array([.02,-.02],np.float32)
    return g,t,np.array([0,1,0,1,0,1]),w,b


class SpatialAttentionTest(unittest.TestCase):
    def test_35_distinct_tiles(self):
        self.assertEqual(len(tile_indices()),35);self.assertEqual(len(set(tile_indices())),35)

    def test_fully_padded_rows_excluded(self):
        self.assertTrue(all(i//7 in range(1,6) for i in tile_indices()))

    def test_spatial_temporal_pool_order(self):
        import torch
        codes=torch.tensor([t*10000+y*100+x for t in range(8) for y in range(14) for x in range(14)],dtype=torch.float32)
        hidden=codes.reshape(1,1568,1).expand(1,1568,768)
        pooled=pool_tokens(hidden);self.assertEqual(tuple(pooled.shape),(1,35,768))
        self.assertEqual(float(pooled[0,0,0]),35250.5);self.assertEqual(float(pooled[0,-1,0]),36062.5)

    def test_wrong_hidden_shape_rejected(self):
        import torch
        with self.assertRaises(ValueError):pool_tokens(torch.zeros(1,196,768))

    def test_zero_query_exact_baseline(self):
        import torch
        g,t,_,w,b=fixture();a,_=replay(g,t,w,b,np.zeros(768,np.float32))
        expected=torch.nn.functional.linear(torch.from_numpy(g),torch.from_numpy(w),torch.from_numpy(b)).numpy()
        self.assertTrue(np.array_equal(a,expected))

    def test_attention_is_probability_mass(self):
        g,t,_,w,b=fixture();_,a=replay(g,t,w,b,np.ones(768,np.float32))
        self.assertTrue((a>=0).all());self.assertTrue(np.allclose(a.sum(1),1,atol=1e-6))

    def test_tile_permutation_consistency(self):
        g,t,_,w,b=fixture();q=np.arange(768,dtype=np.float32)/768
        first,a=replay(g,t,w,b,q);second,z=replay(g,t[:,::-1].copy(),w,b,q)
        self.assertTrue(np.allclose(first,second,atol=1e-6));self.assertTrue(np.allclose(a,z[:,::-1],atol=1e-6))

    def test_query_only_preserves_classifier(self):
        g,t,y,w,b=fixture();r=fit(g,t,y,g,t,w,b,'spatial_query_only')
        self.assertTrue(np.array_equal(r['weight'],w));self.assertTrue(np.array_equal(r['bias'],b))
        self.assertEqual(r['trainable_parameters'],768);self.assertTrue(np.any(r['query']!=0))

    def test_head_only_query_stays_zero(self):
        g,t,y,w,b=fixture();r=fit(g,t,y,g,t,w,b,'head_continued')
        self.assertTrue(np.all(r['query']==0));self.assertEqual(r['trainable_parameters'],1538)

    def test_joint_parameter_count(self):
        g,t,y,w,b=fixture();r=fit(g,t,y,g,t,w,b,'spatial_joint')
        self.assertEqual(r['trainable_parameters'],2306);self.assertEqual(r['steps'],100)

    def test_joint_logits_and_attention_replay(self):
        g,t,y,w,b=fixture();r=fit(g,t,y,g,t,w,b,'spatial_joint')
        a,z=replay(g,t,r['weight'],r['bias'],r['query'])
        self.assertTrue(np.array_equal(a,r['logits']));self.assertTrue(np.array_equal(z,r['attention']))

    def test_held_features_do_not_change_training(self):
        g,t,y,w,b=fixture();a=fit(g,t,y,g[:2],t[:2],w,b,'spatial_query_only')
        z=fit(g,t,y,g[-2:],t[-2:],w,b,'spatial_query_only')
        self.assertTrue(np.array_equal(a['query'],z['query']));self.assertEqual(a['initial_sha256'],z['initial_sha256'])

    def test_wrong_tile_shape_rejected(self):
        g,t,y,w,b=fixture()
        with self.assertRaises(ValueError):fit(g,t[:,:34],y,g,t,w,b,'spatial_joint')

    def test_nonfinite_rejected(self):
        g,t,y,w,b=fixture();t[0,0,0]=np.nan
        with self.assertRaises(ValueError):fit(g,t,y,g,t,w,b,'spatial_joint')

    def test_unknown_training_label_rejected(self):
        g,t,y,w,b=fixture();y[0]=-100
        with self.assertRaises(ValueError):fit(g,t,y,g,t,w,b,'spatial_joint')

    def test_frozen_condition_not_trained(self):
        g,t,y,w,b=fixture()
        with self.assertRaises(ValueError):fit(g,t,y,g,t,w,b,'v54_frozen')

    def test_single_training_class_rejected(self):
        g,t,y,w,b=fixture()
        with self.assertRaises(ValueError):fit(g,t,np.zeros_like(y),g,t,w,b,'spatial_joint')

    def test_deterministic_fit(self):
        g,t,y,w,b=fixture();a=fit(g,t,y,g,t,w,b,'head_continued');z=fit(g,t,y,g,t,w,b,'head_continued')
        self.assertTrue(np.array_equal(a['weight'],z['weight']))

    def test_no_contact_or_clinical_claim(self):
        self.assertFalse(PROTOCOL['contact_or_joint_owner_validated']);self.assertFalse(PROTOCOL['independent_test'])
        self.assertIsNone(PROTOCOL['clinical_results']);self.assertFalse(PROTOCOL['production_model_modified'])

    def test_fixed_control_settings(self):
        self.assertEqual(PROTOCOL['alpha'],.5);self.assertEqual(PROTOCOL['steps'],100)
        self.assertFalse(PROTOCOL['threshold_tuning']);self.assertFalse(PROTOCOL['model_selection'])


if __name__=='__main__':unittest.main()
