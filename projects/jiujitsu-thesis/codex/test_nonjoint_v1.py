import copy
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from ai_owner_model import sidefree_loss
from nonjoint_loss_v1 import safe_mask,loss
from nonjoint_experiment_v1 import validate_seed,validate_regions
from nonjoint_report_v1 import eval_proposals
from recovery_probe import read


def entry():
    mask=torch.zeros(2,2,96,72);mask[0,0,30:34,30:34]=1
    negative=torch.zeros_like(mask);negative[:,:,10:13,10:13]=1
    return dict(mask=mask,targets=mask*.5,teacher_grouped=torch.zeros_like(mask),negative_mask=negative,
        points=[dict(owner=0,kind=0,heatmap_xy=torch.tensor([31.,31.]),ranking_eligible=False)])


class SeedTests(unittest.TestCase):
    def setUp(self):self.s=read(Path(__file__).with_name('nonjoint_seed_v1.json'));self.ids=[f['image_id'] for f in self.s['frames']]
    def test_valid(self):validate_seed(self.s,self.ids)
    def test_not_GT(self):
        self.s['independent_ground_truth']=True
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_not_identity_GT(self):
        self.s['identity_verified']=True
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_no_multicamera(self):
        self.s['no_multicamera_fusion']=False
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_scope(self):
        self.s['local_noncommercial_only']=False
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_license(self):
        self.s['publisher_license']='unknown'
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_no_clinical(self):
        self.s['clinical_angles']=[20]
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_no_risk_GT(self):
        self.s['risk_label']='injury'
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_no_extra_person(self):
        self.s['frames'][0]['two_athletes_only']=False
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_no_unreviewed(self):
        self.s['frames'][0]['visually_checked']=False
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_eval_never_train(self):
        self.s['external_diagnostics']['role']='train'
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_eval_permission_stays_blocked(self):
        self.s['external_diagnostics']['usage_permission']='cleared'
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids)
    def test_reordered_frames(self):
        with self.assertRaises(ValueError):validate_seed(self.s,self.ids[::-1])
    def test_large_regions_rejected(self):
        with self.assertRaises(ValueError):validate_regions([[10,10,100,'head']],6)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):validate_regions([[float('nan'),10,4,'head']],6)
    def test_boolean(self):
        with self.assertRaises(ValueError):validate_regions([[True,10,4,'head']],6)
    def test_unknown_semantics(self):
        with self.assertRaises(ValueError):validate_regions([[10,10,4,'torso']],6)


class LossTests(unittest.TestCase):
    def test_control_identical(self):
        r=entry();p=torch.zeros_like(r['mask'],requires_grad=True)
        a,_=loss(p,r,'control');b,_=sidefree_loss(p,r,True);self.assertTrue(torch.equal(a,b))
        ga=torch.autograd.grad(a,p,retain_graph=True)[0];gb=torch.autograd.grad(b,p)[0];self.assertTrue(torch.equal(ga,gb))
    def test_local_penalty(self):
        r=entry();p=torch.full_like(r['mask'],.3,requires_grad=True)
        value,_=loss(p,r,'nonjoint');value.backward();self.assertGreater(float(p.grad[0,0,11,11]),0)
    def test_release_only_has_no_local_teacher_gradient(self):
        r=entry();p=torch.zeros_like(r['mask'],requires_grad=True)
        with torch.no_grad():p[:,:,10:13,10:13]=.3
        value,_=loss(p,r,'release_only');value.backward();self.assertEqual(float(p.grad[0,0,11,11]),0.)
    def test_not_blanket_suppression(self):
        r=entry();p=torch.zeros_like(r['mask'],requires_grad=True)
        value,_=loss(p,r,'nonjoint');value.backward();self.assertEqual(float(p.grad[0,0,70,50]),0.)
    def test_overlap_rejected(self):
        r=entry();r['negative_mask'][0,1,31,31]=1
        with self.assertRaises(ValueError):loss(torch.zeros_like(r['mask']),r,'nonjoint')
    def test_safe_mask_drops_whole_patch(self):
        r=entry();proposals=torch.stack([r['negative_mask'],r['negative_mask'].clone()]);proposals[1,1,1,31,31]=1
        m,kept,skip=safe_mask(proposals,r['mask']);self.assertEqual(kept,[0]);self.assertEqual(skip,[1]);self.assertTrue(torch.equal(m,r['negative_mask']))
    def test_safe_mask_empty(self):
        r=entry();m,k,s=safe_mask(torch.zeros(1,2,2,96,72),r['mask']);self.assertFalse(m.any());self.assertEqual(k,[])
    def test_nonbinary(self):
        r=entry();r['negative_mask'][0,0,11,11]=.5
        with self.assertRaises(ValueError):loss(torch.zeros_like(r['mask']),r,'nonjoint')
    def test_no_empty_negatives(self):
        r=entry();r['negative_mask'].zero_()
        with self.assertRaises(ValueError):loss(torch.zeros_like(r['mask']),r,'nonjoint')
    def test_unknown_arm(self):
        r=entry()
        with self.assertRaises(ValueError):loss(torch.zeros_like(r['mask']),r,'other')


class CoverageTests(unittest.TestCase):
    def api(self):
        class Transform:
            def get_affine_transform(self,*args):return None
            def affine_transform(self,xy,tr):return np.asarray(xy)*4
        return [None,None,Transform()]
    def test_outside_skipped_not_clamped(self):
        row=dict(role='external_development',centers=torch.zeros(2,2),scales=torch.ones(2,2))
        m,c=eval_proposals(row,[[20,20,2,'head'],[500,300,2,'head']],self.api())
        self.assertEqual(sum(x['in_crop'] for x in c),2);self.assertTrue(m[:,:,20,20].all());self.assertFalse(m[:,:,:,71].any())
    def test_eval_role(self):
        with self.assertRaises(ValueError):eval_proposals(dict(role='licensed_AI_weak_train'),[[20,20,2,'head']],self.api())


if __name__=='__main__':unittest.main()
