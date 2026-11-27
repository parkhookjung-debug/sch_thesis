import copy
import unittest
import numpy as np
import torch
from torch import nn
import rotation_occlusion_v1 as exp
from test_contact_feature_v2 import ToyModule
from PIL import Image
from rotation_occlusion_review_v1 import render


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((360,640,3), 140, np.uint8)
        self.boxes = np.array([[100,50,540,310]]*2, float)
        self.xy = np.full((2,17,2), [150,80], float)
        self.xy[1] = [450,80]
        self.valid = np.zeros((2,17), bool); self.valid[:,5:7] = True
        self.points = [[0,'knee',220,160,8], [0,'ankle',260,270,8], [1,'knee',410,180,8]]
    def sample(self, index=0):
        return exp.augmented_pixels(self.rgb,self.boxes,self.xy,self.valid,self.points,index)
    def test_affine_identity(self):
        q=np.array([[0.,0.],[639.,359.]])
        self.assertTrue(np.array_equal(exp.transform_xy(q,np.array([[1.,0.,0.],[0.,1.,0.]])),q))
    def test_full_rotation_keeps_points(self):
        for angle in exp.SETTINGS['angles_deg']:
            rgb,m=exp.rotate_canvas(self.rgb,angle)
            xy=exp.transform_xy(np.array([[0.,0.],[639.,359.]]),m)
            self.assertEqual(rgb.shape,self.rgb.shape)
            self.assertTrue((xy>=-.51).all()); self.assertTrue((xy<=np.array([639.51,359.51])).all())
    def test_deterministic(self):
        a=self.sample(); b=self.sample()
        self.assertTrue(np.array_equal(a[0],b[0])); self.assertEqual(a[-1],b[-1])
    def test_rgb_really_changes(self):self.assertFalse(np.array_equal(self.sample()[0],self.rgb))
    def test_target_removed(self):
        *_,points,meta=self.sample()
        self.assertGreater(len(meta['dropped_regions']),0)
        self.assertLess(len(points),len(self.points))
        self.assertFalse(any(exp.overlaps_rect(p[2:4],p[4],meta['occluder_xyxy']) for p in points))
    def test_upper_only(self):self.assertFalse(self.sample()[3][:,11:].any())
    def test_lower_prompt_rejected(self):
        self.valid[0,13]=True
        with self.assertRaises(ValueError):self.sample()
    def test_empty_labels_rejected(self):
        self.points=[]
        with self.assertRaises(ValueError):self.sample()
    def test_no_mutation(self):
        old=[v.copy() if isinstance(v,np.ndarray) else copy.deepcopy(v) for v in (self.rgb,self.boxes,self.xy,self.valid,self.points)]
        self.sample()
        for a,b in zip(old,(self.rgb,self.boxes,self.xy,self.valid,self.points)):
            self.assertTrue(np.array_equal(a,b) if isinstance(a,np.ndarray) else a==b)
    def test_all_covered_fallback(self):
        self.points=self.points[:1]
        *_,points,meta=self.sample()
        self.assertEqual(len(points),1);self.assertIsNone(meta['occluder_xyxy'])
    def test_hidden_upper_dropped(self):
        self.xy[0,5]=self.points[0][2:4]
        self.valid[0,7]=True
        out=self.sample()
        self.assertFalse(out[3][0,5]);self.assertIn([0,5],out[-1]['covered_upper_prompts'])
    def test_schedule(self):
        self.assertEqual(exp.schedule(28),exp.schedule(28));self.assertEqual(len(exp.schedule(28)),80)
        self.assertEqual(set(exp.schedule(28)[:28]),set(range(28)))
    def test_finite_angle(self):
        with self.assertRaises(ValueError):exp.rotate_canvas(self.rgb,float('nan'))
    def test_wrong_image(self):
        with self.assertRaises(ValueError):exp.rotate_canvas(self.rgb[:2],25)
    def test_bad_affine(self):
        with self.assertRaises(ValueError):exp.transform_xy(np.array([1,2]),np.zeros((3,3)))


class ScopeTests(unittest.TestCase):
    def test_full_module_convs_only(self):
        m=exp.ModuleHead(ToyModule(),nn.Conv2d(48,17,1),True)
        names=[n for n,p in m.module.named_parameters() if p.requires_grad]
        self.assertEqual(names,['branches.0.0.weight','branches.0.0.bias',
            'branches.1.0.weight','branches.1.0.bias','fuse.weight','fuse.bias'])
        self.assertFalse(m.module.training)
    def test_head_control(self):
        m=exp.ModuleHead(ToyModule(),nn.Conv2d(48,17,1),False)
        self.assertFalse(any(p.requires_grad for p in m.module.parameters()))
        self.assertFalse(any(p.requires_grad for p in m.head.base.parameters()))
    def test_initialization_matched(self):
        torch.manual_seed(10);module=ToyModule();base=nn.Conv2d(48,17,1)
        torch.manual_seed(11);a=exp.ModuleHead(module,base,False)
        torch.manual_seed(11);b=exp.ModuleHead(module,base,True)
        for key in a.state_dict():self.assertTrue(torch.equal(a.state_dict()[key],b.state_dict()[key]))
    def test_restore_full_module(self):
        m=exp.ModuleHead(ToyModule(),nn.Conv2d(48,17,1),True)
        state=copy.deepcopy(m.learned_state())
        with torch.no_grad():m.module.fuse.weight.add_(1)
        m.restore(state)
        self.assertTrue(torch.equal(m.module.fuse.weight,state['module']['fuse.weight']))


class LossTests(unittest.TestCase):
    def row(self):
        shape=(2,2,96,72)
        target=torch.zeros(shape,device='cuda');mask=target.clone();mask[:,:,2:5,2:5]=1
        keep=torch.ones(shape);keep[:,:,40:50,30:40]=0
        return dict(targets=target,mask=mask,teacher_grouped=target.clone(),points=[],anchor_keep=keep)
    def test_hidden_teacher_not_anchored(self):
        row=self.row();pred=row['targets'].clone();pred[:,:,40:50,30:40]=1
        loss,parts=exp.train_loss(pred,row)
        self.assertAlmostEqual(float(loss),0,places=8);self.assertAlmostEqual(parts['teacher_anchor'],0,places=8)
    def test_visible_teacher_still_anchored(self):
        row=self.row();pred=row['targets'].clone();pred[:,:,60:70,30:40]=1
        loss,_=exp.train_loss(pred,row);self.assertGreater(float(loss),0)
    def test_hidden_gradients_zero(self):
        row=self.row();pred=row['targets'].clone();pred[:,:,40:50,30:40]=1;pred.requires_grad_()
        loss,_=exp.train_loss(pred,row);loss.backward()
        self.assertEqual(float(pred.grad[:,:,40:50,30:40].abs().max()),0)


class RenderTests(unittest.TestCase):
    def test_four_conditions_not_cropped(self):
        rgb=Image.new('RGB',(640,360),(17,80,33))
        out=render(rgb,{key:[] for key in ('frozen',*exp.ARMS)})
        self.assertEqual(out.size,(1280,828))
        self.assertEqual(out.getpixel((1279,827)),(17,80,33))
    def test_pair(self):self.assertEqual(render(Image.new('RGB',(640,360)),{'a':[],'b':[]}).size,(1280,414))
    def test_empty_rejected(self):
        with self.assertRaises(ValueError):render(Image.new('RGB',(640,360)),{})


if __name__=='__main__':unittest.main()
