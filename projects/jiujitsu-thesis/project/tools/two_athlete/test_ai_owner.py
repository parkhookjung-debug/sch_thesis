import copy
from pathlib import Path
import unittest
import numpy as np
import torch

from ai_owner_data import validate_seed,flip_region_xy,partial_maps,mark_ranking,gpu_entry
from ai_owner_model import OwnerHead,grouped,sidefree_loss,candidate_peaks,sample_value
from ai_owner_train import order
from recovery_probe import read


def point(owner,kind,xy):
    return dict(owner=owner,kind=kind,heatmap_xy=torch.tensor(xy,dtype=torch.float32),ranking_eligible=False)


def entry():
    points=[point(0,0,[20,30]),point(1,0,[45,30])]
    mark_ranking(points);target,mask=partial_maps(points)
    return dict(points=points,targets=target,mask=mask,teacher_grouped=torch.zeros_like(target))


class OwnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_seed_scope_and_count(self):
        result=validate_seed(read(Path(__file__).with_name('ai_owner_seed_v1.json')))
        self.assertEqual(result['images'],8);self.assertEqual(result['video_sequences'],5)
        self.assertEqual(result['visible_AI_regions'],34)

    def test_seed_gt_and_licensing_gates(self):
        for k,v in (('publisher_license','unverified'),('independent_ground_truth',True),('identity_verified',True),('no_multicamera_fusion',False),('all_sources_training_only',False),('side','left')):
            s=read(Path(__file__).with_name('ai_owner_seed_v1.json'));s[k]=v
            with self.subTest(key=k),self.assertRaises(ValueError):validate_seed(s)

    def test_seed_foreign_video_rejected(self):
        s=read(Path(__file__).with_name('ai_owner_seed_v1.json'));s['frames'][0]['image_id']='Youtube'
        with self.assertRaises(ValueError):validate_seed(s)

    def test_seed_nonfinite_or_outside(self):
        for value in (float('nan'),640,True):
            s=read(Path(__file__).with_name('ai_owner_seed_v1.json'));s['frames'][0]['points'][0][2]=value
            with self.subTest(value=value),self.assertRaises(ValueError):validate_seed(s)

    def test_more_than_two_points_per_owner_kind_rejected(self):
        s=read(Path(__file__).with_name('ai_owner_seed_v1.json'));s['frames'][0]['points'] += [copy.deepcopy(s['frames'][0]['points'][0])]*2
        with self.assertRaises(ValueError):validate_seed(s)

    def test_grouped_ignores_left_right_swap(self):
        maps=torch.rand(2,17,96,72);swapped=maps.clone();swapped[:,13:15]=maps[:,[14,13]];swapped[:,15:17]=maps[:,[16,15]]
        self.assertTrue(torch.equal(grouped(maps),grouped(swapped)))

    def test_nonfinite_group_rejected(self):
        maps=torch.zeros(2,17,96,72);maps[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):grouped(maps)

    def test_zero_adapter_exact_baseline(self):
        base=torch.nn.Conv2d(48,17,1);head=OwnerHead(base);f=torch.randn(2,48,96,72)
        self.assertTrue(torch.equal(head(f),grouped(base(f))))
        self.assertEqual(sum(p.numel() for p in head.parameters() if p.requires_grad),13922)

    def test_copied_base_stays_frozen(self):
        head=OwnerHead(torch.nn.Conv2d(48,17,1));head(torch.randn(2,48,96,72)).sum().backward()
        self.assertTrue(all(p.grad is None for p in head.base.parameters()))
        self.assertTrue(any(p.grad is not None for p in head.adapter.parameters()))

    def test_flip_even_and_odd_padding_and_involution(self):
        # 623/640 rounded width leaves asymmetric padding: mirror constant is 638, not 639.
        for shape in ((360,640),(360,623),(480,854),(674,1066)):
            xy=np.array([200.,130.]);out=flip_region_xy(xy,shape)
            self.assertTrue(np.allclose(flip_region_xy(out,shape),xy))
        self.assertEqual(flip_region_xy([200,130],(360,623))[0],438)

    def test_partial_targets_ignore_unknown_background(self):
        e=entry();self.assertEqual(float(e['mask'][0,1].sum()),0)
        self.assertEqual(float(e['mask'][0,0,0,0]),0)
        self.assertGreater(float(e['targets'][0,0,30,20]),.99)

    def test_multiple_unordered_points_have_two_positive_regions(self):
        targets,mask=partial_maps([point(0,0,[15,20]),point(0,0,[45,50])])
        self.assertEqual(float(targets[0,0,20,15]),1);self.assertEqual(float(targets[0,0,50,45]),1)

    def test_rank_needs_opponent_label_of_same_kind(self):
        ps=[point(0,0,[20,30]),point(1,1,[45,30])];mark_ranking(ps)
        self.assertFalse(any(p['ranking_eligible'] for p in ps))

    def test_near_opponent_point_rank_withheld(self):
        ps=[point(0,0,[20,30]),point(1,0,[22,30])];mark_ranking(ps)
        self.assertFalse(any(p['ranking_eligible'] for p in ps))

    def test_nearest_of_two_rivals_controls_rank(self):
        ps=[point(0,0,[20,30]),point(1,0,[22,30]),point(1,0,[50,30])];mark_ranking(ps)
        self.assertFalse(ps[0]['ranking_eligible'])

    def test_position_only_control_excludes_rank(self):
        e=entry();maps=e['teacher_grouped'].clone()
        a,parts=sidefree_loss(maps,e,False);b,_=sidefree_loss(maps,e,True)
        self.assertGreater(float(b),float(a));self.assertEqual(parts['ranking_points'],2)

    def test_owned_positive_support_reduces_margin(self):
        e=entry();before=sidefree_loss(e['teacher_grouped'],e,True)[1]['weak_ownership_margin']
        after=sidefree_loss(e['targets'],e,True)[1]['weak_ownership_margin']
        self.assertLess(after,before)

    def test_empty_and_nonfinite_loss_rejected(self):
        e=entry();e['mask'].zero_()
        with self.assertRaises(ValueError):sidefree_loss(e['teacher_grouped'],e,True)
        e=entry();e['targets'][0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):sidefree_loss(e['teacher_grouped'],e,True)

    def test_nonbinary_mask_rejected(self):
        e=entry();e['mask'][0,0,0,0]=.5
        with self.assertRaises(ValueError):sidefree_loss(e['teacher_grouped'],e,True)

    def test_ranking_gradients_reach_both_owners(self):
        e=entry();maps=torch.zeros(2,2,96,72,requires_grad=True)
        loss,_=sidefree_loss(maps,e,True);loss.backward()
        self.assertNotEqual(float(maps.grad[0,0,30,20]),0)
        self.assertNotEqual(float(maps.grad[1,0,30,20]),0)

    def test_bilinear_point_score(self):
        maps=torch.zeros(2,2,96,72);maps[0,0,20,10]=1
        self.assertAlmostEqual(float(sample_value(maps,0,0,torch.tensor([10.5,20.]))),.5,places=5)

    def test_order_fixed_budget_and_repeated_all_entries(self):
        self.assertEqual(order(),order());self.assertEqual(len(order()),120);self.assertEqual(set(order()[:16]),set(range(16)))

    def test_external_or_youtube_role_cannot_optimize(self):
        e=dict(role='external_development',weak_train_only=False,independent_ground_truth=False)
        with self.assertRaises(ValueError):gpu_entry(e,{})

    def test_unordered_peak_limit_and_unmeasurable_state(self):
        class T:
            @staticmethod
            def transform_preds(xy,c,s,size):return xy
        maps=torch.zeros(2,2,96,72);maps[:,:,20,15]=1;maps[:,:,60,50]=.8;maps[:,:,80,65]=.5
        points=candidate_peaks(maps,np.zeros((2,2)),np.ones((2,2)),T)
        self.assertEqual(len(points),8);self.assertTrue(all(p['side']=='unknown' and not p['measurement_eligible'] and not p['score_is_probability'] for p in points))

    def test_no_positive_evidence_is_withheld(self):
        class T:
            @staticmethod
            def transform_preds(*args):raise AssertionError('No peaks to decode')
        self.assertEqual(candidate_peaks(torch.zeros(2,2,96,72),None,None,T),[])


if __name__=='__main__':unittest.main()
