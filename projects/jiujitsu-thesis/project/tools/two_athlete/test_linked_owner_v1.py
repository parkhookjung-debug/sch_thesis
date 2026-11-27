"""Same-point contrasts, hypothetical body routes, exclusivity and causal guards."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import linked_owner_v1 as link
import linked_owner_experiment_v1 as exp


class Transforms:
    def get_affine_transform(self,center,scale,rotation,shape):return np.array([[4.,0.,0.],[0.,4.,0.]])
    def affine_transform(self,xy,tr):return tr[:,:2]@xy+tr[:,2]
    def transform_preds(self,xy,center,scale,shape):return np.asarray(xy)


def candidate(owner=0,kind='knee',xy=(20.,30.),gap=2.):
    return dict(owner=owner,kind=kind,xy=list(xy),candidate_retained=True,
        source_owner=owner,assigned_owner=owner,owner_logit_margin=gap,
        identity_verified=False,measurement_eligible=False,side='unknown',
        risk_warning=None,clinical_angles=None,reason='unverified')


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.features=torch.zeros(2,48,96,72);self.features[0]=2;self.features[1]=7
        self.teacher=torch.zeros(2,17,96,72);self.teacher[:,11,40,30]=1
        self.row=dict(centers=torch.zeros(2,2),scales=torch.ones(2,2))
        self.xy=np.zeros((2,17,2));self.xy[:,5]=[10,10];self.xy[:,6]=[20,10]
        self.valid=np.zeros((2,17),bool);self.valid[:,5:7]=True
        self.transforms=Transforms()

    def get(self,arm='pelvis_path',point=(40.,60.)):
        return link.evidence(self.features,self.teacher,self.row,self.xy,self.valid,point,arm,self.transforms)

    def test_route_dims_and_not_observed_hip(self):
        for arm in link.ARMS:
            vector,anchors=self.get(arm)
            self.assertEqual(tuple(vector.shape),(2,link.DIMS[arm]))
            self.assertTrue(torch.allclose(vector[0],torch.full_like(vector[0],2.)))
            self.assertTrue(torch.allclose(vector[1],torch.full_like(vector[1],7.)))
            self.assertTrue(all(a['pelvis_observed'] is False for a in anchors))

    def test_missing_shoulders_not_filled(self):
        self.valid[1,5]=False
        self.assertEqual(self.get()[1],'both_current_shoulders_required')
        self.assertIsNotNone(self.get('local')[0])

    def test_lower_condition_leak_blocked(self):
        self.valid[0,13]=True
        with self.assertRaises(ValueError):self.get()

    def test_nonfinite_teacher(self):
        self.teacher[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):self.get()

    def test_no_positive_hip(self):
        self.teacher.zero_()
        self.assertEqual(self.get()[1],'no_positive_predicted_pelvis_peak')
        self.assertIsNotNone(self.get('upper_path')[0])

    def test_hip_border_not_clamped(self):
        self.teacher.zero_();self.teacher[:,11,0,0]=1
        self.assertEqual(self.get()[1],'predicted_pelvis_patch_outside_crop')

    def test_point_border_not_clamped(self):
        self.assertEqual(self.get('local',(0.,20.))[1],'point_patch_outside_owner_or_rival_crop')

    def test_upper_border_not_clamped(self):
        self.xy[:,5:7]=[0.,20.]
        self.assertEqual(self.get()[1],'upper_anchor_patch_outside_crop')

    def test_path_invalid(self):
        with self.assertRaises(ValueError):link.route_feature(self.features,0,[[1,float('nan')],[3,4]])

    def test_rival_uses_own_crop_geometry(self):
        class Different(Transforms):
            def get_affine_transform(self,center,scale,rotation,shape):
                return np.array([[4.,0.,center[0]],[0.,4.,0.]])
        self.row['centers'][1,0]=400
        result=link.evidence(self.features,self.teacher,self.row,self.xy,self.valid,[20,30],'local',Different())
        self.assertIsNone(result[0])


class ModelTests(unittest.TestCase):
    def test_swapping_owner_order_negates_contrast(self):
        torch.manual_seed(4);x=torch.randn(8,2,48);mean,scale=link.normalize_fit(x);m=link.model('local')
        self.assertTrue(torch.equal(link.logits(m,x,mean,scale),-link.logits(m,x.flip(1),mean,scale)))

    def test_identical_conditions_cannot_choose_owner(self):
        x=torch.ones(3,2,48);mean,scale=link.normalize_fit(x);m=link.model('local')
        value=link.logits(m,x,mean,scale)
        self.assertTrue(torch.equal(value,torch.zeros(3)))
        self.assertFalse(link.decide(0.,0.)['ownership_retained'])

    def test_margin_not_probability_or_identity(self):
        d=link.decide(2.,.5)
        self.assertTrue(d['ownership_retained']);self.assertEqual(d['proposed_owner'],1)
        for key in ('identity_verified','measurement_eligible','owner_score_is_probability'):self.assertFalse(d[key])

    def test_margin_boundary_withheld(self):self.assertFalse(link.decide(-.5,.5)['ownership_retained'])

    def test_nonfinite_decision(self):
        for value,t in ((float('nan'),.5),(0.,-1),(0.,float('inf'))):
            with self.assertRaises(ValueError):link.decide(value,t)

    def test_bad_pair_shape(self):
        m=link.model('local')
        with self.assertRaises(ValueError):link.logits(m,torch.zeros(2,1,48),torch.zeros(48),torch.ones(48))

    def test_invalid_normalization(self):
        with self.assertRaises(ValueError):link.normalize_fit(torch.zeros(0,2,48))
        with self.assertRaises(ValueError):link.logits(link.model('local'),torch.zeros(3,2,48),torch.zeros(48),torch.zeros(48))

    def test_exclusive_opposite_owner_conflict(self):
        out=link.exclusive([candidate(0,xy=(20,30)),candidate(1,xy=(21,31))])
        self.assertTrue(all(not p['candidate_retained'] and p['assigned_owner'] is None for p in out))

    def test_same_owner_library_nms(self):
        out=link.exclusive([candidate(0,xy=(20,30),gap=3),candidate(0,xy=(21,31),gap=2)])
        self.assertEqual([p['candidate_retained'] for p in out],[True,False])

    def test_kind_not_suppressed_as_other_kind(self):
        self.assertTrue(all(p['candidate_retained'] for p in link.exclusive([candidate(),candidate(kind='ankle')])))

    def test_capacity_two_not_four(self):
        out=link.exclusive([candidate(xy=(i*10+10,30),gap=4-i) for i in range(4)])
        self.assertEqual(sum(p['candidate_retained'] for p in out),2)

    def test_nms_does_not_modify_source(self):
        value=[candidate(),candidate(1)];before=copy.deepcopy(value);link.exclusive(value);self.assertEqual(value,before)


class CausalTests(unittest.TestCase):
    def test_future_change_cannot_rewrite_prefix(self):
        outputs=[]
        for future in ((20.,30.),(300.,300.)):
            f=link.CausalConfirmation();prefix=[]
            for pts in (1.,1.1,1.2):prefix.append(f.step([candidate()],pts,'one',[40,40]))
            f.step([candidate(xy=future)],1.3,'one',[40,40]);outputs.append(prefix)
        self.assertEqual(outputs[0],outputs[1])

    def test_three_current_observations_not_future(self):
        f=link.CausalConfirmation();out=[]
        for pts in (1.,1.1,1.2):out.append(f.step([candidate()],pts,('clip',0,(1,2)),[40,40])[0])
        self.assertEqual([p['candidate_retained'] for p in out],[False,False,True])
        self.assertEqual(out[-1]['past_support_pts'],1.1)
        self.assertEqual(out[-1]['xy'],candidate()['xy'])

    def test_epoch_or_id_order_change_resets(self):
        f=link.CausalConfirmation()
        for pts in (1.,1.1,1.2):f.step([candidate()],pts,('clip',0,(1,2)),[40,40])
        for epoch in (('clip',1,(1,2)),('other',1,(1,2)),('other',1,(2,1))):
            self.assertFalse(f.step([candidate()],2.,epoch,[40,40])[0]['candidate_retained'])

    def test_gap_does_not_interpolate(self):
        f=link.CausalConfirmation()
        for pts in (1.,1.1,1.2):f.step([candidate()],pts,'one',[40,40])
        self.assertFalse(f.step([candidate()],2.,'one',[40,40])[0]['candidate_retained'])

    def test_empty_frame_clears_evidence(self):
        f=link.CausalConfirmation();f.step([candidate()],1.,0,[40,40]);self.assertEqual(f.step([],1.1,0,[40,40]),[])
        self.assertEqual(f.step([candidate()],1.2,0,[40,40])[0]['confirmation_streak'],1)

    def test_motion_jump_not_inherited(self):
        f=link.CausalConfirmation();f.step([candidate()],1.,0,[40,40])
        self.assertEqual(f.step([candidate(xy=(100,100))],1.1,0,[40,40])[0]['confirmation_streak'],1)

    def test_no_many_to_one_confirmation(self):
        f=link.CausalConfirmation();f.step([candidate()],1.,0,[40,40])
        out=f.step([candidate(),candidate(xy=(25,30))],1.1,0,[40,40])
        self.assertEqual(sum(p['confirmation_streak']==2 for p in out),1)

    def test_missing_shoulder_scale_not_filled(self):
        f=link.CausalConfirmation()
        for pts in (1.,1.1,1.2):out=f.step([candidate()],pts,0,[0,40])
        self.assertFalse(out[0]['candidate_retained'])

    def test_nonincreasing_time_rejected(self):
        f=link.CausalConfirmation();f.step([],1.,0,[40,40])
        with self.assertRaises(ValueError):f.step([],1.,0,[40,40])

    def test_cannot_promote_verified_identity(self):
        p=candidate();p['identity_verified']=True
        with self.assertRaises(ValueError):link.CausalConfirmation().step([p],1.,0,[40,40])

    def test_source_input_immutable(self):
        p=[candidate()];before=copy.deepcopy(p);link.CausalConfirmation().step(p,1.,0,[40,40]);self.assertEqual(p,before)


class ExperimentTests(unittest.TestCase):
    def test_development_cannot_optimize(self):
        with tempfile.TemporaryDirectory() as d:
            torch.save(dict(role='external_development',weak_train_only=False,independent_ground_truth=False),Path(d)/'samples.pt')
            with self.assertRaises(ValueError):exp.load_samples(type('A',(),{'output':Path(d)})())

    def test_resume_weights_and_optimizer(self):
        x=torch.randn(6,2,48);y=torch.tensor([0.,1.,0.,1.,0.,1.])
        s=dict(x={'local':x},y=y,normalization={'local':link.normalize_fit(x)})
        m,opt=exp.initialize('local')
        for _ in range(3):exp.update(m,opt,s,'local')
        state=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict());exp.update(m,opt,s,'local')
        r,ro=exp.initialize('local');r.load_state_dict(state);ro.load_state_dict(optim);exp.update(r,ro,s,'local')
        self.assertTrue(torch.equal(m.weight,r.weight))
        self.assertTrue(torch.equal(opt.state_dict()['state'][0]['exp_avg'],ro.state_dict()['state'][0]['exp_avg']))

    def test_official_flip_back_used_without_mutating_cache(self):
        class Flip:
            def flip_back(self,array,pairs):
                array=array[:,:,:,::-1]
                for left,right in pairs:array[:,[left,right]]=array[:,[right,left]]
                return array
        row=dict(teacher=torch.zeros(2,17,96,72),flipped_teacher=torch.zeros(2,17,96,72))
        row['flipped_teacher'][:,12,30,20]=2
        before=row['flipped_teacher'].clone()
        api=(None,type('H',(),{'flip_pairs':[[11,12]]})(),Flip())
        teacher=exp.merged_teacher(row,api)
        self.assertEqual(float(teacher[0,11,30,52]),1.)
        self.assertTrue(torch.equal(before,row['flipped_teacher']))


if __name__=='__main__':unittest.main()
