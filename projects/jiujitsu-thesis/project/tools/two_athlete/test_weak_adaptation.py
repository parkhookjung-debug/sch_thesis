import copy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from weak_adaptation import loss_masks, sample_order, validate_scope, verify_progress, step_loss
from recovery_probe import atomic_json, digest


class WeakAdaptationTests(unittest.TestCase):
    def test_masks_disjoint_and_extra_channels_off(self):
        weights = np.zeros((1,23),dtype=np.float32)
        weights[0,[0,13,16]] = 1
        weak,anchor = loss_masks(weights)
        self.assertFalse(np.any(weak*anchor))
        np.testing.assert_equal((weak+anchor)[0,:17],np.ones(17))
        self.assertEqual((weak+anchor)[0,17:].sum(),0)

    def test_mask_invalid_inputs(self):
        for weights in (np.ones((1,23)),np.zeros((1,23)),np.ones((1,17)),np.full((1,23),np.nan)):
            with self.assertRaises(ValueError):
                loss_masks(weights)

    def test_epoch_schedule_complete_reproducible(self):
        order = sample_order(20,40,921)
        self.assertEqual(order,sample_order(20,40,921))
        self.assertEqual(set(order[:20]),set(range(20)))
        self.assertEqual(set(order[20:]),set(range(20)))
        self.assertEqual(order[:10],sample_order(20,10,921))

    def test_scope_no_fake_gt_or_deployment(self):
        scope = dict(schema_version=1,route='local_publisher_weak_experiment',local_only=True,
                     commercial_use=False,external_distribution=False,independent_ground_truth=False,
                     source_candidates_unchanged=True,original_model_unchanged=True,automatic_deployment=False,
                     publisher_license='CC BY-NC-SA 4.0',training_pool='ViCoS_BJJ:unresolved_subject_pool',validation_split=None)
        validate_scope(scope)
        for key in ('independent_ground_truth','automatic_deployment','external_distribution'):
            with self.assertRaises(ValueError):
                validate_scope(dict(scope,**{key:True}))

    def test_progress_tamper_rejected_before_deserialize(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/'step_00010.pt').write_bytes(b'not deserialized by this test')
            provenance = dict(total_steps=40,code_hashes={})
            progress = dict(provenance=provenance,step=10,state_file='step_00010.pt',status='in_progress',
                            files={'step_00010.pt':digest(path/'step_00010.pt')})
            atomic_json(path/'progress.json',progress)
            self.assertEqual(verify_progress(path,provenance)['step'],10)
            (path/'step_00010.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_progress(path,provenance)

    def test_premature_complete_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            provenance = dict(total_steps=40,code_hashes={})
            atomic_json(path/'progress.json',dict(provenance=provenance,step=0,state_file=None,status='complete',files={}))
            with self.assertRaises(ValueError):
                verify_progress(path,provenance)

    def test_synthetic_masked_objective_and_resume_equal(self):
        import torch
        torch.manual_seed(5)
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.final_layer = torch.nn.Conv2d(3,23,1)
            def forward(self,features):
                return self.final_layer(features[0])
            def loss_module(self,pred,target,weights):
                return ((pred-target).square()*weights[...,None,None]).mean()
        base = Head()
        weak,anchor = loss_masks(np.asarray([[1]*5+[0]*18],dtype=np.float32))
        features = (torch.randn(1,3,4,4),)
        entry = dict(features=features,teacher=base(features).detach(),targets=torch.rand(1,23,4,4),
                     weights=torch.from_numpy(weak),anchor_weights=torch.from_numpy(anchor))
        direct = copy.deepcopy(base)
        split = copy.deepcopy(base)
        a = torch.optim.AdamW(direct.parameters(),lr=1e-4,weight_decay=0)
        b = torch.optim.AdamW(split.parameters(),lr=1e-4,weight_decay=0)
        def update(head,opt):
            opt.zero_grad(set_to_none=True)
            total,_,_ = step_loss(SimpleNamespace(head=head),entry)
            total.backward()
            self.assertEqual(head.final_layer.weight.grad[17:].count_nonzero().item(),0)
            opt.step()
        for _ in range(4):
            update(direct,a)
        for _ in range(2):
            update(split,b)
        restored = Head()
        restored.load_state_dict(copy.deepcopy(split.state_dict()))
        c = torch.optim.AdamW(restored.parameters(),lr=1e-4,weight_decay=0)
        c.load_state_dict(copy.deepcopy(b.state_dict()))
        for _ in range(2):
            update(restored,c)
        for key,value in direct.state_dict().items():
            self.assertTrue(torch.equal(value,restored.state_dict()[key]))
        self.assertTrue(torch.equal(base.final_layer.weight[17:],direct.final_layer.weight[17:]))


if __name__ == '__main__':
    unittest.main()
