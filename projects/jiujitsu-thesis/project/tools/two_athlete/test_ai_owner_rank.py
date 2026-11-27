import unittest
import torch
from ai_owner_rank_only import rank_only_loss
from test_ai_owner import entry


class RankTests(unittest.TestCase):
    def test_rank_only_does_not_fit_region_target(self):
        e=entry();pred=torch.zeros(2,2,96,72)
        a,_=rank_only_loss(pred,e);e['targets'].zero_();b,_=rank_only_loss(pred,e)
        self.assertEqual(float(a),float(b))

    def test_teacher_anchor_preserves_label_regions_too(self):
        e=entry();pred=e['targets'].clone();_,parts=rank_only_loss(pred,e)
        self.assertGreater(parts['rank_only_teacher_anchor'],0)

    def test_no_opponent_labels_means_no_ranking_update(self):
        e=entry()
        for p in e['points']:p['ranking_eligible']=False
        pred=e['teacher_grouped'].clone().requires_grad_(True)
        loss,_=rank_only_loss(pred,e);loss.backward()
        self.assertEqual(float(pred.grad.abs().sum()),0)

    def test_ownership_loss_grad_pushes_rival_down(self):
        e=entry();pred=e['teacher_grouped'].clone().requires_grad_(True)
        loss,_=rank_only_loss(pred,e);loss.backward()
        self.assertGreater(float(pred.grad[1,0,30,20]),0)
        self.assertLess(float(pred.grad[0,0,30,20]),0)


if __name__=='__main__':unittest.main()
