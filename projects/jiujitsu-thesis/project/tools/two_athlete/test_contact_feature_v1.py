import copy
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
import contact_feature_v1 as exp
from hard_contact_acquire import select
from recovery_probe import read


class ToyModule(nn.Module):
    def __init__(self):
        super().__init__();self.branches=nn.ModuleList([nn.Sequential(nn.Conv2d(48,48,1),nn.BatchNorm2d(48)) for _ in range(2)])
        self.fuse=nn.Conv2d(48,48,1)
    def forward(self,rows):return [self.fuse(self.branches[0](rows[0])+self.branches[1](rows[1]))]


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.labels=read(Path(__file__).with_name('contact_feature_labels_v1.json'))
        self.ids=[f['image_id'] for f in self.labels['frames']]
    def test_labels(self):exp.validate_labels(self.labels,self.ids)
    def test_no_GT(self):
        self.labels['independent_ground_truth']=True
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_no_side_claim(self):
        self.labels['side']='left'
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_no_extra_person(self):
        self.labels['frames'][0]['two_athletes_only']=False
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_upper_review(self):
        self.labels['frames'][0]['upper_owner_reviewed']=False
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_no_fusion(self):
        self.labels['no_multicamera_fusion']=False
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_scope(self):
        self.labels['local_noncommercial_only']=False
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_bounds(self):
        self.labels['frames'][0]['points'][0][2]=641
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_invalid_owner(self):
        self.labels['frames'][0]['points'][0][0]=True
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_duplicate_kind(self):
        self.labels['frames'][0]['points'].append(self.labels['frames'][0]['points'][0])
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_nan(self):
        self.labels['frames'][0]['points'][0][2]=float('nan')
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_invalid_box(self):
        self.labels['frames'][0]['box']=[20,20,10,10]
        with self.assertRaises(ValueError):exp.validate_labels(self.labels,self.ids)
    def test_matched_order(self):
        self.assertEqual(exp.schedule(28),exp.schedule(28));self.assertEqual(len(exp.schedule(28)),80)
        self.assertEqual(set(exp.schedule(28)[:28]),set(range(28)))
    def test_external_rejected(self):
        with self.assertRaises(ValueError):exp.gpu_row(dict(role='external_development'))
    def test_GT_rejected(self):
        with self.assertRaises(ValueError):exp.gpu_row(dict(role='licensed_AI_weak_train',weak_train_only=True,independent_ground_truth=True))
    def test_selection_independent_of_scores(self):
        rows=[]
        for prefix in ('00','01','02','03','04','05'):
            for i in (100,300,500):rows.append(dict(image=prefix+f'{i:05d}',position='closed_guard1' if prefix<'03' else '5050_guard',pose1=[],pose2=[]))
        expected=[r['image'] for r in select(rows,[])];changed=copy.deepcopy(rows)
        for r in changed:r['pose1']=[[0,0,float('nan')]];r['pose2']=[[1,1,99]]
        self.assertEqual(expected,[r['image'] for r in select(changed,[])])
    def test_temporal_exclusion(self):
        rows=[dict(image=p+f'{i:05d}',position='closed_guard1' if p<'03' else '5050_guard',pose1=[],pose2=[]) for p in ('00','01','02','03','04','05') for i in (100,300,500)]
        self.assertNotIn('0000300',[r['image'] for r in select(rows,['0000300'])])
    def test_head_only_freezes_module(self):
        m=exp.BranchHead(ToyModule(),nn.Conv2d(48,17,1),False)
        self.assertFalse(any(p.requires_grad for p in m.module.parameters()))
    def test_feature_scope(self):
        m=exp.BranchHead(ToyModule(),nn.Conv2d(48,17,1),True)
        names=[n for n,p in m.module.named_parameters() if p.requires_grad]
        self.assertEqual(names,['branches.0.0.weight','branches.0.0.bias']);self.assertFalse(m.module.training)
    def test_initial_heads_identical(self):
        torch.manual_seed(1);module=ToyModule();base=nn.Conv2d(48,17,1)
        torch.manual_seed(2);a=exp.BranchHead(module,base,False)
        torch.manual_seed(2);b=exp.BranchHead(module,base,True)
        for n,v in a.head.state_dict().items():self.assertTrue(torch.equal(v,b.head.state_dict()[n]))


if __name__=='__main__':unittest.main()
