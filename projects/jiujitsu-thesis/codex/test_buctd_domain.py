import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from buctd_domain_model import DomainHead,weak_loss,decode_pair
from buctd_domain_data import training_pixels,crop_targets,target_generator,letterbox
from buctd_domain import gpu_entry,verify
from buctd_domain_audit import expected_order,validate_history
from recovery_probe import atomic_json,digest
from test_buctd_core import VENDOR,RUNTIME
from buctd_core import vendor_api,prepare_inputs


def entry():
    maps=torch.zeros(2,17,96,72)
    weights=torch.zeros(2,17)
    for r in range(2):
        for j in (11,13,15):
            maps[r,j,20,10+20*r]=1
            weights[r,j]=1
    return dict(targets=maps,weights=weights,teacher=torch.zeros_like(maps))


class DomainTests(unittest.TestCase):
    def test_optimizer_order_is_reproducible(self):
        self.assertEqual(expected_order(),expected_order())
        self.assertEqual(len(expected_order()),120)
        self.assertEqual(set(expected_order()[:32]),set(range(32)))

    def test_history_is_checked_against_training_ids(self):
        data=[dict(image_id=str(i),flip=bool(i%2)) for i in range(32)]
        idx=expected_order()[0]
        row=dict(step=1,training_entry_index=idx,image_id=str(idx),flip=bool(idx%2),loss=.1,gradient_norm=.1)
        validate_history([row],data,1)

    def test_foreign_image_in_optimizer_history_rejected(self):
        data=[dict(image_id=str(i),flip=bool(i%2)) for i in range(32)]
        idx=expected_order()[0]
        row=dict(step=1,training_entry_index=idx,image_id='external_video',flip=bool(idx%2),loss=.1,gradient_norm=.1)
        with self.assertRaises(ValueError):
            validate_history([row],data,1)

    def test_skipped_optimizer_step_rejected(self):
        data=[dict(image_id=str(i),flip=bool(i%2)) for i in range(32)]
        idx=expected_order()[0]
        row=dict(step=2,training_entry_index=idx,image_id=str(idx),flip=bool(idx%2),loss=.1,gradient_norm=.1)
        with self.assertRaises(ValueError):
            validate_history([row],data,1)

    def test_nonfinite_optimizer_receipt_rejected(self):
        data=[dict(image_id=str(i),flip=bool(i%2)) for i in range(32)]
        idx=expected_order()[0]
        row=dict(step=1,training_entry_index=idx,image_id=str(idx),flip=bool(idx%2),loss=float('nan'),gradient_norm=.1)
        with self.assertRaises(ValueError):
            validate_history([row],data,1)

    def test_false_weak_training_role_rejected(self):
        with self.assertRaises(ValueError):
            gpu_entry(dict(role='weak_train',weak_train_only=False))

    def test_letterbox_keeps_source_aspect(self):
        out,factor,offset=letterbox(np.full((400,400,3),127,np.uint8))
        self.assertEqual(out.shape,(360,640,3))
        self.assertTrue(np.array_equal(factor,[.9,.9]))
        self.assertTrue(np.array_equal(offset,[140,0]))
        self.assertEqual(out[:,140:500].min(),127)
        self.assertEqual(out[:,:140].sum(),0)

    def test_letterbox_identity(self):
        original=np.arange(360*640*3,dtype=np.uint8).reshape(360,640,3)
        out,factor,offset=letterbox(original)
        self.assertTrue(np.array_equal(out,original))
        self.assertTrue(np.array_equal(factor,[1,1]))
        self.assertTrue(np.array_equal(offset,[0,0]))

    def test_letterbox_rejects_wrong_dtype(self):
        with self.assertRaises(ValueError):
            letterbox(np.zeros((50,50,3),np.float32))

    def test_zero_adapter_starts_at_official_head(self):
        torch.manual_seed(1)
        base=torch.nn.Conv2d(48,17,1)
        head=DomainHead(base)
        x=torch.randn(2,48,8,8)
        self.assertTrue(torch.equal(base(x),head(x)))

    def test_base_head_copy_is_independent(self):
        base=torch.nn.Conv2d(48,17,1)
        before=copy.deepcopy(base.state_dict())
        head=DomainHead(base)
        with torch.no_grad():
            head.base.weight.add_(1)
        self.assertTrue(torch.equal(base.weight,before['weight']))

    def test_wrong_base_shape_rejected(self):
        with self.assertRaises(ValueError):
            DomainHead(torch.nn.Conv2d(48,23,1))

    def test_ownership_has_gradients_at_own_and_rival(self):
        e=entry()
        pred=torch.zeros_like(e['targets'],requires_grad=True)
        total,parts=weak_loss(pred,e,True)
        total.backward()
        self.assertEqual(parts['weak_ownership_terms'],4)
        self.assertLess(pred.grad[0,13,20,10],0)
        self.assertGreater(pred.grad[0,13,20,30],0)

    def test_close_rival_is_not_negative(self):
        e=entry()
        e['targets'][1]=e['targets'][0]
        self.assertEqual(weak_loss(torch.zeros_like(e['targets']),e,True)[1]['weak_ownership_terms'],0)

    def test_incomplete_leg_chain_has_no_ranking(self):
        e=entry()
        e['weights'][:,11]=0
        self.assertEqual(weak_loss(torch.zeros_like(e['targets']),e,True)[1]['weak_ownership_terms'],0)

    def test_ownership_control_differs_only_in_ranking(self):
        e=entry()
        p=torch.zeros_like(e['targets'])
        a,parts=weak_loss(p,e,False)
        b,other=weak_loss(p,e,True)
        self.assertEqual(parts,other)
        self.assertGreater(b,a)

    def test_unlabelled_target_does_not_affect_supervision(self):
        e=entry()
        before=weak_loss(torch.zeros_like(e['targets']),e,False)[1]['supervised']
        e['targets'][:,16]=5
        self.assertEqual(weak_loss(torch.zeros_like(e['targets']),e,False)[1]['supervised'],before)

    def test_empty_target_rejected(self):
        e=entry();e['weights'].zero_()
        with self.assertRaises(ValueError):
            weak_loss(torch.zeros_like(e['targets']),e,True)

    def test_nonfinite_prediction_rejected(self):
        e=entry();p=torch.zeros_like(e['targets']);p[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):
            weak_loss(p,e,True)

    def test_nonbinary_loss_mask_rejected(self):
        e=entry();e['weights'][0,13]=.5
        with self.assertRaises(ValueError):
            weak_loss(torch.zeros_like(e['targets']),e,True)

    def test_external_data_blocked_before_cuda(self):
        with self.assertRaises(ValueError):
            gpu_entry(dict(role='external_development',weak_train_only=False))

    def test_changed_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            d=Path(name)
            atomic_json(d/'entry.json',dict(a=1))
            atomic_json(d/'progress.json',dict(provenance={},files={'entry.json':digest(d/'entry.json')}))
            atomic_json(d/'entry.json',dict(a=2))
            with self.assertRaises(ValueError):
                verify(d)

    def test_changed_training_contract_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            d=Path(name)
            atomic_json(d/'progress.json',dict(provenance={'steps':1},files={}))
            with self.assertRaises(ValueError):
                verify(d,{'steps':2})


@unittest.skipUnless(VENDOR.exists() and RUNTIME.exists(),'official isolated runtime required')
class OfficialTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api=vendor_api(VENDOR,RUNTIME,'prenet')
        cls.generate=staticmethod(target_generator(VENDOR,cls.api))

    def test_official_gaussian_sigma_and_peak(self):
        points=np.zeros((17,3),np.float32);points[13,:2]=[100,120]
        vis=np.zeros_like(points);vis[13]=1
        maps,weights=self.generate(points,vis)
        self.assertEqual(maps.shape,(17,96,72))
        self.assertEqual(maps[13,30,25],1)
        self.assertAlmostEqual(maps[13,30,28],np.exp(-.5),places=6)
        self.assertEqual(weights.sum(),1)
        self.assertEqual(maps[12].sum(),0)

    def test_lower_targets_not_condition_input(self):
        xy=np.full((2,17,2),[100,120.],float)
        valid=np.ones((2,17),bool)
        upper=valid.copy();upper[:,11:]=False
        rgb=np.zeros((360,640,3),np.uint8)
        boxes=np.array([[10,10,600,350]]*2)
        a=prepare_inputs(rgb,boxes,xy,upper,self.api,'prenet')
        changed=xy.copy();changed[:,13]=[300,200]
        b=prepare_inputs(rgb,boxes,changed,upper,self.api,'prenet')
        self.assertTrue(np.array_equal(a[0],b[0]))
        targets,_=crop_targets(xy,valid,a,self.api,self.generate)
        other,_=crop_targets(changed,valid,b,self.api,self.generate)
        self.assertFalse(np.array_equal(targets[:,13],other[:,13]))


if __name__=='__main__':
    unittest.main()
