import copy
import unittest

import numpy as np
import torch

from prompt_feature_adapter import PromptFeatureAdapter, gaussian_prompts
from prompt_feature_experiment import public_anchors
from prompt_ownership_loss import ownership_loss
from prompt_feature_video import union_mask_boxes


class PromptTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(928)
        torch.set_num_threads(1)

    def test_mask_union(self):
        record=dict(index=7,mask_boxes=[[1,4,6,9],[3,2,10,8]])
        self.assertEqual(union_mask_boxes(record,7),[1,2,10,9])

    def test_one_missing_mask_not_invented(self):
        record=dict(index=7,mask_boxes=[None,[3,2,10,8]])
        self.assertEqual(union_mask_boxes(record,7),[3,2,10,8])

    def test_mask_index_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            union_mask_boxes(dict(index=8,mask_boxes=[[1,2,3,4]]),7)

    def test_invalid_mask_region_rejected(self):
        for boxes in ([None,None],[[1,2,1,4]],[[1,2,3]],[[1,2,float('nan'),4]]):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                union_mask_boxes(dict(index=7,mask_boxes=boxes),7)

    def test_zero_initial_residual(self):
        net=PromptFeatureAdapter(8,4)
        x=torch.randn(2,8,4,3)
        p=torch.rand(2,2,4,3)
        self.assertTrue(torch.equal(net(x,p),x))

    def test_gradient_reaches_adapter(self):
        net=PromptFeatureAdapter(8,4)
        x=torch.randn(2,8,4,3)
        net(x,torch.rand(2,2,4,3)).square().mean().backward()
        self.assertGreater(float(net.restore.weight.grad.abs().sum()),0.)

    def test_zero_prompts_same_input_same_output(self):
        net=PromptFeatureAdapter(8,4)
        torch.nn.init.normal_(net.restore.weight)
        x=torch.randn(1,8,4,3).expand(2,-1,-1,-1)
        result=net(x,torch.zeros(2,2,4,3))
        self.assertTrue(torch.equal(result[0],result[1]))

    def test_swapped_rows_exchange_outputs(self):
        net=PromptFeatureAdapter(8,4)
        torch.nn.init.normal_(net.restore.weight)
        x=torch.randn(1,8,4,3).expand(2,-1,-1,-1)
        p=torch.rand(2,2,4,3)
        self.assertTrue(torch.equal(net(x,p.flip(0)),net(x,p).flip(0)))

    def test_maps_order(self):
        p,n=gaussian_prompts([[[0.,0.],[1.,1.]],[[9.,9.],[8.,8.]]],[5,5],[10,10])
        self.assertEqual(n,[2,2])
        np.testing.assert_array_equal(p[0,0],p[1,1])
        np.testing.assert_array_equal(p[0,1],p[1,0])

    def test_missing_anchor_not_filled(self):
        p,n=gaussian_prompts([[],[[5.,5.]]],[5,5],[10,10])
        self.assertEqual(n,[0,1])
        self.assertEqual(float(p[0,0].sum()),0.)

    def test_outside_not_clipped_to_border(self):
        p,n=gaussian_prompts([[[-1.,0.]],[]],[5,5],[10,10])
        self.assertEqual(n,[0,0])
        self.assertEqual(float(p.sum()),0.)

    def test_translation_invariant(self):
        p,_=gaussian_prompts([[[1.,2.]],[[7.,8.]]],[5,5],[10,10])
        q,_=gaussian_prompts([[[11.,22.]],[[17.,28.]]],[15,25],[10,10])
        np.testing.assert_array_equal(p,q)

    def test_horizontal_flip_map(self):
        p,_=gaussian_prompts([[[1.,2.]],[[7.,8.]]],[5,5],[10,10])
        q,_=gaussian_prompts([[[9.,2.]],[[3.,8.]]],[5,5],[10,10])
        np.testing.assert_allclose(p[...,::-1],q,atol=1e-6)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            gaussian_prompts([[[float('nan'),0]],[]],[5,5],[10,10])

    def test_bad_scale_rejected(self):
        with self.assertRaises(ValueError):
            gaussian_prompts([[],[]],[5,5],[0,10])

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            PromptFeatureAdapter(8,4)(torch.zeros(2,8,4,3),torch.zeros(1,2,4,3))

    def test_lower_target_not_in_prompts(self):
        row=dict(width=100,height=100,bbox_xyxy=[0,0,99,99],keep_indices=list(range(17)),
                 owner_hypothesis='test weak source',hold_reason='synthetic test',
                 keypoints=[dict(xy=[20.+j,30.],publisher_score=.8,visibility=None,
                                 label_origin='publisher_auto_pose_with_manual_selection') for j in range(17)])
        before=public_anchors(row)
        altered=copy.deepcopy(row)
        for j in range(7,17):
            altered['keypoints'][j]['xy']=[80.,80.]
        self.assertEqual(public_anchors(altered),before)
        self.assertEqual(len(before),3)

    def test_ranking_prefers_own_joint(self):
        target=torch.zeros(2,23,16,16)
        target[0,11,2,2]=1
        target[1,11,12,12]=1
        weights=torch.zeros(2,23)
        weights[:,11]=1
        correct,n=ownership_loss(target,target,weights)
        wrong,_=ownership_loss(target.flip(0),target,weights)
        self.assertEqual(n,2)
        self.assertEqual(float(correct),0.)
        self.assertGreater(float(wrong),1.)

    def test_close_joints_not_negative(self):
        target=torch.zeros(2,23,16,16)
        target[0,11,2,2]=1
        target[1,11,3,3]=1
        loss,n=ownership_loss(target,target,torch.ones(2,23))
        self.assertEqual(n,0)
        self.assertEqual(float(loss),0.)

    def test_missing_other_label_not_negative(self):
        target=torch.zeros(2,23,16,16)
        target[0,11,2,2]=1
        target[1,11,12,12]=1
        weights=torch.zeros(2,23)
        weights[0,11]=1
        loss,n=ownership_loss(target,target,weights)
        self.assertEqual(n,0)

    def test_ranking_excludes_upper_and_extra_channels(self):
        target=torch.zeros(2,23,16,16)
        target[0,:,2,2]=1
        target[1,:,12,12]=1
        weights=torch.ones(2,23)
        weights[:,11:17]=0
        _,n=ownership_loss(target,target,weights)
        self.assertEqual(n,0)

    def test_negative_gradient_direction(self):
        target=torch.zeros(2,23,16,16)
        target[0,11,2,2]=1
        target[1,11,12,12]=1
        output=torch.zeros_like(target,requires_grad=True)
        weights=torch.zeros(2,23)
        weights[:,11]=1
        loss,_=ownership_loss(output,target,weights)
        loss.backward()
        self.assertLess(float(output.grad[0,11,2,2]),0.)
        self.assertGreater(float(output.grad[0,11,12,12]),0.)


if __name__=='__main__':
    unittest.main()
