import unittest

import numpy as np

from heel_guarded_residual_v47 import adapter,corrected_logits,transitions,fit_adapter,PROTOCOL


class GuardedResidualTests(unittest.TestCase):
    def test_zero_start_exact_teacher(self):
        import torch
        base=torch.randn(8,2);x=torch.randn(8,1024);model=adapter(2701)
        for bounded in (False,True):
            logits,delta=corrected_logits(base,model(x),bounded)
            self.assertTrue(torch.equal(logits,base));self.assertTrue(torch.equal(delta,torch.zeros(8)))

    def test_trainable_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in adapter(2701).parameters()),32833)

    def test_bound_and_large_margin_preservation(self):
        import torch
        base=torch.tensor([[0.,2.],[2.,0.],[0.,.6],[.6,0.]])
        logits,delta=corrected_logits(base,torch.tensor([-1e6,1e6,-1e6,1e6]),True)
        self.assertTrue((delta.abs()<=.5).all());self.assertTrue(torch.equal(base.argmax(1),logits.argmax(1)))

    def test_small_margin_can_change(self):
        import torch
        base=torch.tensor([[0.,.1]])
        logits,_=corrected_logits(base,torch.tensor([-100.]),True)
        self.assertNotEqual(int(logits.argmax(1)),int(base.argmax(1)))

    def test_unbounded_can_change_large_margin(self):
        import torch
        base=torch.tensor([[0.,2.]])
        logits,_=corrected_logits(base,torch.tensor([-10.]),False)
        self.assertNotEqual(int(logits.argmax(1)),int(base.argmax(1)))

    def test_invalid_shapes_rejected(self):
        import torch
        with self.assertRaises(ValueError):corrected_logits(torch.zeros(4,2),torch.zeros(3),True)

    def test_nonfinite_rejected(self):
        import torch
        with self.assertRaises(ValueError):corrected_logits(torch.tensor([[0.,float('nan')]]),torch.zeros(1),True)

    def test_error_accounting_both_directions(self):
        r=transitions([0,1,0,1],[1,1,0,0],[0,0,0,1])
        self.assertEqual(r['fixed_errors'],2);self.assertEqual(r['introduced_errors'],1)
        self.assertEqual(r['changed'],3);self.assertEqual(r['unchanged'],1)

    def test_unknown_not_counted_as_error_or_negative(self):
        r=transitions([-100,0],[0,1],[1,0])
        self.assertEqual(r['known_centers'],1);self.assertEqual(r['fixed_errors'],1)

    def test_invalid_transition_mapping_rejected(self):
        with self.assertRaises(ValueError):transitions([0,1],[1],[0])

    def test_adapter_seed_reproducible(self):
        import torch
        a=adapter(2701);b=adapter(2701)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters())))

    def test_first_step_can_train_output_layer(self):
        import torch
        model=adapter(2701);x=torch.ones(4,1024);base=torch.zeros(4,2)
        logits,_=corrected_logits(base,model(x),True)
        torch.nn.functional.cross_entropy(logits,torch.ones(4,dtype=torch.long)).backward()
        self.assertGreater(float(model[2].weight.grad.abs().sum()),0)

    def test_real_updates_and_teacher_unchanged(self):
        import torch
        z=np.zeros((4,1024),np.float32);z[:2,0]=1;z[2:,1]=1
        base=np.zeros((4,2),np.float32);before=base.copy()
        model,r=fit_adapter(z,base,np.array([0,0,1,1]),np.zeros(4,bool),2701,True,False)
        self.assertEqual(r['optimizer_steps'],100);self.assertTrue(np.array_equal(base,before))
        self.assertGreater(float(model[2].weight.detach().abs().sum()),0)

    def test_mean_only_ignores_motion(self):
        import torch
        z=np.random.default_rng(1).normal(size=(4,1024)).astype(np.float32);changed=z.copy();changed[:,512:]+=100
        args=(np.zeros((4,2),np.float32),np.array([0,0,1,1]),np.zeros(4,bool),2701,True,True)
        a,_=fit_adapter(z,*args);b,_=fit_adapter(changed,*args)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters())))

    def test_invalid_anchor_rejected(self):
        with self.assertRaises(ValueError):fit_adapter(np.zeros((4,1024)),np.zeros((4,2)),np.array([0,0,1,1]),np.zeros(3,bool),2701,True,False)

    def test_no_accuracy_guarantee_claim(self):
        self.assertTrue(PROTOCOL['guarantee_is_not_accuracy'])
        self.assertFalse(PROTOCOL['promoted_model']);self.assertFalse(PROTOCOL['independent_test'])
        self.assertEqual(PROTOCOL['encoder_updates'],0)


if __name__=='__main__':unittest.main()
