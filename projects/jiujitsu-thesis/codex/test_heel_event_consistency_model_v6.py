import unittest
import torch
from heel_event_consistency_model_v6 import CoarseUniformHead,objective


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4);torch.set_num_threads(1)
        self.model=CoarseUniformHead()
        self.original=torch.randn(3,7,512);self.mirror=torch.randn(3,7,512)
        self.y=torch.tensor([[0,1,0,0],[0,0,0,0],[0,1,0,0]],dtype=torch.float32)
        self.w=torch.tensor([[0,.35,0,0]]*3)
        self.windows=[dict(clip='a'),dict(clip='a'),dict(clip='held')]
        self.labels=dict(clips=[dict(key='a',role='weak_train',group='g'),dict(key='held',role='weak_train',group='held')])

    def loss(self,arm,mirror=None):
        return objective(self.model,self.original,self.mirror if mirror is None else mirror,
                         self.y,self.w,self.windows,self.labels,['g'],arm,60)

    def test_capacity(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()),22884)

    def test_baseline_ignores_mirror(self):
        self.assertEqual(float(self.loss('original_only').detach()),float(self.loss('original_only',self.mirror*9).detach()))

    def test_consistency_adds_nonnegative_term(self):
        self.assertGreaterEqual(float(self.loss('flip_consistency').detach()),float(self.loss('flip_augmentation').detach()))

    def test_identical_pair_has_no_consistency_cost(self):
        self.assertEqual(float(self.loss('flip_consistency',self.original).detach()),float(self.loss('flip_augmentation',self.original).detach()))

    def test_held_group_has_zero_gradient(self):
        self.original.requires_grad_(True);self.mirror.requires_grad_(True)
        self.loss('flip_consistency').backward()
        self.assertEqual(float(self.original.grad[2].abs().sum()),0)
        self.assertEqual(float(self.mirror.grad[2].abs().sum()),0)

    def test_other_event_classifier_rows_not_trained(self):
        self.loss('flip_consistency').backward()
        grad=self.model.head.classifier.weight.grad
        self.assertEqual(float(grad[[0,2,3]].abs().sum()),0)


if __name__=='__main__':
    unittest.main()
