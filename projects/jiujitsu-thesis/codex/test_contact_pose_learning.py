import unittest

import numpy as np
import torch

from contact_pose_learning import cutout_plan, erase_input, learned_fingerprint
from prompt_feature_adapter import PromptFeatureAdapter
from spatial_weak_loss import spatial_weak_loss


class ContactLearningTests(unittest.TestCase):
    def sample(self):
        targets = torch.zeros(2,23,64,48)
        weights = torch.zeros(2,23)
        for p in range(2):
            for j in (0,5,6):
                targets[p,j,10,10+p*20] = 1; weights[p,j] = 1
            for j in (13,14,15,16):
                targets[p,j,40+j%2,15+p*15] = 1; weights[p,j] = 1
        return targets, weights

    def test_deterministic_and_lower_only(self):
        t,w = self.sample()
        a = cutout_plan(t,w,'case')
        self.assertEqual(a, cutout_plan(t,w,'case'))
        self.assertIn(a['weak_joint'], (13,14,15,16))
        self.assertIs(a['natural_visibility_known'], False)

    def test_input_preserved_outside_patch(self):
        t,w = self.sample(); plan = cutout_plan(t,w,'case')
        x = torch.ones(1,3,256,192); original = x.clone()
        out = erase_input(x,plan)
        self.assertTrue(torch.equal(x,original))
        x0,y0,x1,y1 = plan['rect_xyxy']
        self.assertEqual(int((out != original).sum()), 3*(x1-x0)*(y1-y0))
        self.assertEqual(float(out[:,:,y0:y1,x0:x1].sum()), 0.)

    def test_no_lower_signal_does_not_invent_target(self):
        t,w = self.sample(); w[:,11:17] = 0
        self.assertIsNone(cutout_plan(t,w,'case'))

    def test_upper_prompt_region_protected(self):
        t,w = self.sample()
        for j in (0,5,6):
            t[:,j] = t[:,13]
        self.assertIsNone(cutout_plan(t,w,'case'))

    def test_bad_weights_and_shapes_rejected(self):
        t,w = self.sample(); w[0,15] = .5
        with self.assertRaises(ValueError): cutout_plan(t,w,'case')
        with self.assertRaises(ValueError): erase_input(torch.zeros(3,256,192),None)
        with self.assertRaises(ValueError): erase_input(torch.zeros(1,3,256,192),dict(rect_xyxy=[-1,0,3,4]))

    def test_none_preserves_input(self):
        x = torch.randn(1,3,256,192)
        self.assertTrue(torch.equal(x,erase_input(x,None)))

    def test_fingerprint_detects_update(self):
        head = torch.nn.Conv2d(3,3,1); adapter = PromptFeatureAdapter()
        start = learned_fingerprint(head,adapter)
        with torch.no_grad(): head.weight[0,0,0,0] += 1
        self.assertNotEqual(start,learned_fingerprint(head,adapter))

    def test_prompt_swap_and_zero_initial_adapter(self):
        torch.manual_seed(1); adapter = PromptFeatureAdapter()
        x = torch.randn(1,384,16,12).expand(2,-1,-1,-1)
        prompts = torch.rand(2,2,16,12)
        self.assertTrue(torch.equal(adapter(x,prompts),x))
        self.assertTrue(torch.equal(adapter(x,prompts.flip(0)),adapter(x,prompts).flip(0)))

    def test_spatial_loss_peak_correctness(self):
        target=torch.zeros(2,3,4,4); target[:,:,1,2]=1
        wrong=torch.zeros_like(target); wrong[:,:,3,0]=1
        weights=torch.ones(2,3)
        self.assertLess(float(spatial_weak_loss(target,target,weights)),float(spatial_weak_loss(wrong,target,weights)))

    def test_spatial_unselected_channels_no_gradient(self):
        t=torch.zeros(2,3,4,4);t[:,:,1,2]=1
        out=torch.zeros_like(t,requires_grad=True);w=torch.zeros(2,3);w[:,0]=1
        spatial_weak_loss(out,t,w).backward()
        self.assertEqual(float(out.grad[:,1:].abs().sum()),0.)
        self.assertGreater(float(out.grad[:,0].abs().sum()),0.)

    def test_spatial_missing_selected_density_rejected(self):
        t=torch.zeros(2,3,4,4)
        with self.assertRaises(ValueError): spatial_weak_loss(t,t,torch.ones(2,3))


if __name__ == '__main__':
    unittest.main()
