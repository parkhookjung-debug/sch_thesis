import copy
import unittest

import numpy as np

from lower_candidate_correction_prepare_v22 import appearance,assign
from lower_candidate_correction_export_v22 import export
from lower_candidate_review_v21 import blank,packet_id,validate


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        draft=dict(kind='knee',owner='A',xy=[40.,50.],verified=False)
        self.p=dict(purpose='training_development_not_evaluation',media={},frames=[dict(key='f',case='source',
            width=640,height=360,image_sha256='test',proposals=[dict(id='rtmw_0_13',xy=[40.,50.],auto_draft=draft)])])
        self.p['packet_id']=packet_id(self.p);self.r=blank(self.p,'1')

    def accepted(self):
        self.r['frames']['f']['scope']='two_athletes';self.r['descriptors']['source'].update(A='white',B='black')
        self.r['frames']['f']['labels']['rtmw_0_13']=dict(kind='knee',owner='A',xy=[40.,50.]);self.r['submitted']=True

    def test_draft_not_human_at_load(self):
        self.assertEqual(validate(self.r,self.p,'1')['checked'],0)
        self.assertEqual(self.r['frames']['f']['labels']['rtmw_0_13']['kind'],'unreviewed')

    def test_pending_draft_cannot_export(self):
        with self.assertRaises(ValueError):export(self.p,self.r)

    def test_acceptance_recorded(self):
        self.accepted();r=export(self.p,self.r)['rows'][0]
        self.assertEqual(r['human_action'],'accepted_ai_draft');self.assertFalse(r['owner_mapping_verified'])

    def test_position_correction_recorded(self):
        self.accepted();self.r['frames']['f']['labels']['rtmw_0_13']['xy']=[45.,60.]
        result=export(self.p,self.r);self.assertEqual(len(result['rows']),1)
        self.assertEqual(result['rows'][0]['human_action'],'corrected_ai_draft')
        self.assertEqual(result['rows'][0]['ai_draft']['xy'],[40.,50.])

    def test_owner_correction_recorded(self):
        self.accepted();self.r['frames']['f']['labels']['rtmw_0_13']['owner']='B'
        self.assertEqual(export(self.p,self.r)['rows'][0]['human_action'],'corrected_ai_draft')

    def test_kind_correction_recorded(self):
        self.accepted();self.r['frames']['f']['labels']['rtmw_0_13']['kind']='ankle'
        self.assertEqual(export(self.p,self.r)['rows'][0]['human_action'],'corrected_ai_draft')

    def test_skipped_not_negative(self):
        self.accepted();self.r['frames']['f']['labels']['rtmw_0_13'].update(kind='uncertain',owner=None)
        self.assertEqual(export(self.p,self.r)['rows'],[])

    def test_explicit_negative_only(self):
        self.accepted();self.r['frames']['f']['labels']['rtmw_0_13'].update(kind='nonjoint',owner=None)
        self.assertEqual(export(self.p,self.r)['rows'][0]['kind'],'nonjoint')

    def test_qa_not_human(self):
        r=blank(self.p,'1',True)
        with self.assertRaises(ValueError):export(self.p,r,True)

    def test_manual_added(self):
        self.accepted();self.r['frames']['f']['extra']=[dict(id='manual_1',kind='ankle',owner='A',xy=[60.,90.])]
        self.assertEqual(export(self.p,self.r)['rows'][1]['human_action'],'manual_added')

    def test_no_source_mutation(self):
        self.accepted();original=copy.deepcopy(self.p);export(self.p,self.r);self.assertEqual(original,self.p)

    def test_missing_appearance_unknown(self):
        self.assertEqual(assign(None,dict(A=np.array([1.,0.]),B=np.array([0.,1.])))['owner'],'unknown')

    def test_ambiguous_appearance_unknown(self):
        v=np.array([1.,0.]);self.assertEqual(assign(v,dict(A=v,B=v))['owner'],'unknown')

    def test_color_not_screen_x_assignment(self):
        a=np.array([1.,0.]);b=np.array([0.,1.]);ref=dict(A=a,B=b)
        self.assertEqual(assign(b,ref)['owner'],'B');self.assertEqual(assign(a,ref)['owner'],'A')

    def test_too_far_unknown(self):
        self.assertEqual(assign(np.array([0.,0.,1.]),dict(A=np.array([1.,0.,0.]),B=np.array([0.,1.,0.])))['owner'],'unknown')

    def test_upper_crop_not_knee(self):
        image=np.zeros((360,640,3),np.uint8);image[70:160,100:160]=255
        xy=np.zeros((17,2));xy[[5,6]]=[[110,70],[150,70]];xy[[11,12]]=[[110,170],[150,170]]
        p=dict(xy=xy.tolist(),scores=[1.]*17);a=appearance(image,p)
        self.assertEqual(a['torso'],[130.,120.]);self.assertAlmostEqual(np.linalg.norm(a['feature']),1.)

    def test_missing_upper_rejected(self):
        p=dict(xy=[[100.,100.]]*17,scores=[0.]*17)
        self.assertIsNone(appearance(np.zeros((360,640,3),np.uint8),p))


if __name__=='__main__':unittest.main()
