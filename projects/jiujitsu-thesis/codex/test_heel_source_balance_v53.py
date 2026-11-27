"""Weights, pair-loss invariance, diagnostic boundaries and replay integrity."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from heel_source_balance_v53 import grouping,pair_loss,pair_auc,fit_balanced,diagnostics,replay_job,PROTOCOL
from heel_setup_geometry_probe_v1 import write,sha
from heel_hook_rgb_probe_v1 import save_array


class SourceBalanceTest(unittest.TestCase):
    def test_each_source_has_equal_mass(self):
        y=np.array([0,0,0,1,1,0,1]);g=['a']*5+['b']*2
        w,_,counts=grouping(y,g)
        self.assertAlmostEqual(w[:5].sum(),.5);self.assertAlmostEqual(w[5:].sum(),.5)
        self.assertEqual([r['pair_terms'] for r in counts],[6,1])

    def test_present_classes_equal_within_source(self):
        y=np.array([0,0,0,1]);w,_,_=grouping(y,['a']*4)
        self.assertAlmostEqual(float(w[:3].sum()),.5);self.assertAlmostEqual(float(w[3]),.5)

    def test_negative_only_source_has_no_fake_pairs(self):
        y=np.array([0,0,0,1]);w,p,c=grouping(y,['a','a','b','b'])
        self.assertEqual(len(p),1);self.assertAlmostEqual(float(w[:2].sum()),.5)
        self.assertEqual(c[0]['positive'],0);self.assertEqual(c[0]['pair_terms'],0)

    def test_positive_only_source_supported(self):
        w,p,_=grouping(np.array([1,1]),['a','a'])
        self.assertTrue(np.allclose(w,[.5,.5]));self.assertEqual(p,[])

    def test_unknown_training_labels_rejected(self):
        with self.assertRaises(ValueError):grouping(np.array([0,-100]),['a','a'])

    def test_float_training_labels_rejected(self):
        with self.assertRaises(ValueError):grouping(np.array([0.,1.]),['a','a'])

    def test_empty_and_missing_groups_rejected(self):
        with self.assertRaises(ValueError):grouping(np.array([],np.int64),[])
        with self.assertRaises(ValueError):grouping(np.array([0,1]),['a'])
        with self.assertRaises(ValueError):grouping(np.array([0,1]),['a',''])

    def test_pair_offsets_do_not_change_pair_loss(self):
        import torch
        _,p,_=grouping(np.array([0,1,0,1]),['a','a','b','b'])
        s=torch.tensor([0.,2.,-1.,1.],dtype=torch.float64)
        shifted=s+torch.tensor([100.,100.,-70.,-70.],dtype=torch.float64)
        self.assertAlmostEqual(float(pair_loss(s,p)),float(pair_loss(shifted,p)),places=12)

    def test_pair_good_order_costs_less(self):
        import torch
        _,p,_=grouping(np.array([0,1]),['a','a'])
        self.assertLess(float(pair_loss(torch.tensor([0.,2.]),p)),float(pair_loss(torch.tensor([2.,0.]),p)))

    def test_pair_group_mean_not_pair_count_weighted(self):
        import torch
        y=np.array([0,1,0,0,1,1]);_,p,_=grouping(y,['a','a','b','b','b','b'])
        s=torch.tensor([0.,2.,0.,0.,0.,0.]);one=pair_loss(s[:2],p[:1])
        self.assertAlmostEqual(float(pair_loss(s,p)),(float(one)+np.log(2))/2,places=6)

    def test_pair_gradient_cancels_common_bias(self):
        import torch
        _,p,_=grouping(np.array([0,1]),['a','a'])
        bias=torch.tensor(10.,requires_grad=True);loss=pair_loss(torch.tensor([0.,1.])+bias,p);loss.backward()
        self.assertAlmostEqual(float(bias.grad),0,places=7)

    def test_empty_pair_loss_rejected(self):
        import torch
        with self.assertRaises(ValueError):pair_loss(torch.zeros(2),[])

    def test_auc_known_examples_and_ties(self):
        y=np.array([0,1]);self.assertEqual(pair_auc(y,np.array([0.,1.])),1)
        self.assertEqual(pair_auc(y,np.array([1.,0.])),0)
        self.assertEqual(pair_auc(y,np.array([1.,1.])),.5)

    def test_auc_unknown_excluded_single_class_none(self):
        self.assertEqual(pair_auc(np.array([0,1,-100]),np.array([0.,1.,-100.])),1)
        self.assertIsNone(pair_auc(np.array([0,0]),np.array([0.,1.])))

    def test_auc_nonfinite_and_mismatch_rejected(self):
        with self.assertRaises(ValueError):pair_auc(np.array([0,1]),np.array([0.,np.nan]))
        with self.assertRaises(ValueError):pair_auc(np.array([0,1]),np.array([0.]))

    def test_perfect_auc_can_still_miss_all_positives(self):
        d=diagnostics(np.array([0,1]),np.array([[2.,0.],[2.,1.]],np.float32))
        self.assertEqual(d['within_source_auc'],1);self.assertTrue(d['positive_blind']);self.assertTrue(d['constant_known_output'])

    def test_fit_held_features_do_not_change_weights(self):
        rng=np.random.default_rng(6);x=rng.normal(size=(4,512)).astype(np.float32);y=np.array([0,1,0,1]);g=['a','a','b','b']
        a=fit_balanced(x,y,x[:2],g,27,True);b=fit_balanced(x,y,x[2:],g,27,True)
        self.assertTrue(np.array_equal(a['weight'],b['weight']));self.assertTrue(np.array_equal(a['bias'],b['bias']))
        self.assertEqual(a['initial_sha256'],b['initial_sha256']);self.assertEqual(a['steps'],100)

    def test_fit_nonfinite_and_one_class_rejected(self):
        x=np.zeros((2,512),np.float32)
        with self.assertRaises(ValueError):fit_balanced(x,np.array([0,0]),x,['a','a'],1,False)
        x[0,0]=np.inf
        with self.assertRaises(ValueError):fit_balanced(x,np.array([0,1]),x,['a','a'],1,False)

    def test_replay_checks_metadata_hashes_and_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);plan=p/'plan.json';write(plan,{'fixed':True});x=np.zeros((2,512),np.float32)
            for n,a in dict(weight=np.zeros((2,512),np.float32),bias=np.zeros(2,np.float32),logits=np.zeros((2,2),np.float32),predictions=np.zeros(2,np.int64)).items():
                save_array(p/(n+'.npy'),a)
            r=dict(plan_sha256=sha(plan),train_indices=[0,1],held_indices=[2,3],seed=1,condition='test',group='a',
                arrays={n:sha(p/n) for n in ('weight.npy','bias.npy','logits.npy','predictions.npy')})
            write(p/'receipt.json',r);replay_job(p,plan,[0,1],[2,3],1,'test','a',x)
            with self.assertRaises(ValueError):replay_job(p,plan,[0,1],[2,3],2,'test','a',x)
            (p/'weight.npy').write_bytes(b'bad')
            with self.assertRaises(ValueError):replay_job(p,plan,[0,1],[2,3],1,'test','a',x)

    def test_protocol_no_promotion_or_tuning(self):
        self.assertFalse(PROTOCOL['independent_test']);self.assertFalse(PROTOCOL['model_selection'])
        self.assertFalse(PROTOCOL['threshold_tuning']);self.assertFalse(PROTOCOL['production_model_modified'])
        self.assertEqual(PROTOCOL['pair_weight'],.25);self.assertIsNone(PROTOCOL['clinical_results'])


if __name__=='__main__':unittest.main()
