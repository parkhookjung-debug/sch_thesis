"""Regression guards for anatomy validation and withholding without false identity."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import candidate_validator_v1 as cv
import candidate_validator_experiment_v1 as exp


class FeatureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.features=torch.zeros(2,48,96,72)
        self.features[0]=2;self.features[1]=7

    def test_owner_channel_not_owner_label(self):
        self.assertTrue(torch.equal(cv.patch_feature(self.features,0,[20,30]),torch.full((48,),2.)))
        self.assertTrue(torch.equal(cv.patch_feature(self.features,1,[20,30]),torch.full((48,),7.)))

    def test_bilinear_plane_patch(self):
        yy,xx=torch.meshgrid(torch.arange(96),torch.arange(72),indexing='ij')
        self.features[0]=xx+2*yy
        self.assertTrue(torch.allclose(cv.patch_feature(self.features,0,[20.25,30.5]),torch.full((48,),81.25),atol=1e-4))

    def test_incomplete_border_abstains(self):
        for xy in ([0,20],[71,30],[20,0],[20,95],[-1,20],[99,20]):
            self.assertIsNone(cv.patch_feature(self.features,0,xy))

    def test_complete_patch_boundary(self):
        for xy in ([1,1],[70,94]):self.assertIsNotNone(cv.patch_feature(self.features,0,xy))

    def test_nan_features_rejected(self):
        self.features[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):cv.patch_feature(self.features,0,[20,30])

    def test_wrong_shape_rejected(self):
        with self.assertRaises(ValueError):cv.patch_feature(self.features[:1],0,[20,30])

    def test_invalid_owner(self):
        for owner in (True,-1,2):
            with self.assertRaises(ValueError):cv.patch_feature(self.features,owner,[20,30])

    def test_nan_coordinate(self):
        with self.assertRaises(ValueError):cv.patch_feature(self.features,0,[float('nan'),20])

    def test_invalid_coordinate_shape(self):
        with self.assertRaises(ValueError):cv.patch_feature(self.features,0,[20])

    def test_normalization_finite_constant(self):
        mean,scale=cv.normalize_fit(torch.ones(4,48))
        self.assertTrue(torch.equal(mean,torch.ones(48)))
        self.assertTrue((scale>0).all())

    def test_normalization_invalid(self):
        for x in (torch.empty(0,48),torch.ones(3,47),torch.full((3,48),float('inf'))):
            with self.assertRaises(ValueError):cv.normalize_fit(x)


class DecisionTests(unittest.TestCase):
    def test_consistent_not_verified(self):
        d=cv.decision(torch.tensor([2.,0.,-1.]),0,.5)
        self.assertTrue(d['candidate_retained'])
        for key in ('identity_verified','measurement_eligible','classifier_score_is_probability'):
            self.assertFalse(d[key])
        self.assertIsNone(d['risk_warning']);self.assertEqual(d['side'],'unknown')

    def test_nonjoint_not_reassigned(self):
        d=cv.decision(torch.tensor([0.,1.,2.]),1,0.)
        self.assertFalse(d['candidate_retained']);self.assertEqual(d['reason'],'nonjoint_feature')

    def test_other_joint_kind_withheld(self):
        d=cv.decision(torch.tensor([3.,1.,0.]),1,0.)
        self.assertEqual(d['reason'],'joint_kind_disagreement')

    def test_tie_not_certainty(self):
        self.assertFalse(cv.decision(torch.zeros(3),0,0.)['candidate_retained'])

    def test_margin_boundary_withheld(self):
        self.assertFalse(cv.decision(torch.tensor([1.,0.,-1.]),0,1.)['candidate_retained'])

    def test_higher_margin_cannot_increase_retention(self):
        logits=torch.tensor([.8,.1,-1.])
        values=[cv.decision(logits,0,t)['candidate_retained'] for t in cv.SETTINGS['margins']]
        self.assertEqual(values,sorted(values,reverse=True))

    def test_bad_logits(self):
        for x in (torch.zeros(2),torch.tensor([float('nan'),0,0])):
            with self.assertRaises(ValueError):cv.decision(x,0,.5)

    def test_bad_expected_kind(self):
        for k in (2,True,-1):
            with self.assertRaises(ValueError):cv.decision(torch.zeros(3),k,.5)

    def test_bad_margin(self):
        for t in (-1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):cv.decision(torch.zeros(3),0,t)

    def test_reject_everything_exposes_positive_loss(self):
        d=cv.training_fit(torch.tensor([[0.,0.,4.],[0.,0.,4.],[0.,0.,4.]]),torch.tensor([0,1,2]))
        self.assertEqual(d['curves'][0]['weak_positive_retained'],0)
        self.assertEqual(d['curves'][0]['weak_nonjoint_rejected'],1)
        self.assertIsNone(d['independent_accuracy'])

    def test_unknown_arm(self):
        with self.assertRaises(ValueError):cv.model('best')

    def test_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in cv.model('linear').parameters()),147)
        self.assertEqual(sum(p.numel() for p in cv.model('mlp').parameters()),1667)


class ExperimentTests(unittest.TestCase):
    def test_json_key_normalization_preserves_strict_state_guard(self):
        import json
        from candidate_validator_audit_v1 import same
        value={2:{'raw':1,'retained':0}}
        saved=json.loads(json.dumps(value))
        same(json.loads(json.dumps(value)),saved)
        with self.assertRaises(ValueError):same(value,saved)

    def test_deterministic_resume(self):
        x=torch.arange(6*48,dtype=torch.float32).reshape(6,48)/100
        mean,scale=cv.normalize_fit(x)
        s=dict(x=x,y=torch.tensor([0,1,2,0,1,2]),mean=mean,scale=scale)
        m,o=exp.initialize('linear')
        for _ in range(3):exp.update(m,o,s)
        state={k:v.clone() for k,v in m.state_dict().items()}
        import copy
        optimizer=copy.deepcopy(o.state_dict())
        exp.update(m,o,s)
        r,ro=exp.initialize('linear');r.load_state_dict(state);ro.load_state_dict(optimizer)
        exp.update(r,ro,s)
        self.assertTrue(all(torch.equal(v,r.state_dict()[k]) for k,v in m.state_dict().items()))

    def test_external_role_cannot_optimize(self):
        with tempfile.TemporaryDirectory() as d:
            a=type('Args',(),{'output':Path(d)})()
            torch.save(dict(role='external_development',weak_train_only=False,independent_ground_truth=False),Path(d)/'samples.pt')
            with self.assertRaises(ValueError):exp.load_samples(a)

    def test_shared_geometry_required(self):
        row=dict(centers=torch.tensor([[0.,0.],[1.,1.]]),scales=torch.ones(2,2))
        with patch.object(exp.old,'data_row',return_value=row):
            with self.assertRaises(ValueError):exp.build_samples(type('A',(),{'negative':Path('.')})(),[{}])


if __name__=='__main__':unittest.main()
