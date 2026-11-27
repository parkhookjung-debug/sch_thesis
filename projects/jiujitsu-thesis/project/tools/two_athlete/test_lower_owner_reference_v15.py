import copy
import unittest
from lower_owner_reference_v15 import blank,validate,export_reference


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.packet=dict(packet_id='test',frames=[dict(key='f1',case='case1',width=640,height=360)])
        self.review=blank(self.packet,'1')
    def test_blank(self):self.assertEqual(validate(self.review,self.packet,'1')['reviewed'],0)
    def test_no_prefill(self):self.assertTrue(all(p['xy'] is None for a in self.review['frames']['f1']['athletes'].values() for p in a['points'].values()))
    def test_qa_rejected(self):
        with self.assertRaises(ValueError):validate(blank(self.packet,'1',True),self.packet,'1')
    def test_qa_export(self):
        with self.assertRaises(ValueError):export_reference(blank(self.packet,'1',True),self.packet,'1',True)
    def test_model_assistance(self):
        self.review['model_assisted']=True
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')
    def test_unseen_xy(self):
        self.review['frames']['f1']['athletes']['A']['points']['knee_1']=dict(state='occluded',xy=[20,20])
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')
    def test_unidentified_visible(self):
        self.review['frames']['f1']['athletes']['A']['points']['knee_1']=dict(state='visible',xy=[20,20])
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')
    def test_valid_visible(self):
        p=self.review['frames']['f1']['athletes']['A'];p['identity']='identifiable';p['points']['knee_1']=dict(state='visible',xy=[20,20])
        self.assertEqual(validate(self.review,self.packet,'1')['visible'],1)
    def test_nan(self):
        p=self.review['frames']['f1']['athletes']['A'];p['identity']='identifiable';p['points']['knee_1']=dict(state='visible',xy=[float('nan'),20])
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')
    def test_bounds(self):
        p=self.review['frames']['f1']['athletes']['A'];p['identity']='identifiable';p['points']['knee_1']=dict(state='visible',xy=[640,20])
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')
    def test_incomplete(self):
        self.review['submitted']=True
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')
    def completed(self):
        r=copy.deepcopy(self.review);r.update(submitted=True,reviewer_name='reviewer',prediction_exposure='yes');r['cases']['case1']=dict(A='black',B='white')
        for a in r['frames']['f1']['athletes'].values():
            a['identity']='uncertain'
            for p in a['points'].values():p.update(state='owner_uncertain',xy=None)
        return r
    def test_uncertain_complete(self):self.assertEqual(validate(self.completed(),self.packet,'1')['reviewed'],10)
    def test_nonexpert_allowed(self):self.assertFalse(self.completed()['expert_confirmed']);validate(self.completed(),self.packet,'1')
    def test_exposed_not_blind(self):self.assertFalse(export_reference(self.completed(),self.packet,'1')['independent_test'])
    def test_not_training(self):self.assertFalse(export_reference(self.completed(),self.packet,'1')['training_approved'])
    def test_no_side_or_pairing(self):self.assertEqual(self.review['anatomical_side'],'unknown');self.assertFalse(self.review['limb_pairing_verified'])
    def test_duplicate(self):
        r=self.completed();a=r['frames']['f1']['athletes']['A'];a['identity']='identifiable'
        for j in ('knee_1','knee_2'):a['points'][j]=dict(state='visible',xy=[30,30])
        with self.assertRaises(ValueError):validate(r,self.packet,'1')
    def test_case_description(self):
        r=self.completed();r['cases']['case1']['A']=''
        with self.assertRaises(ValueError):validate(r,self.packet,'1')
    def test_slots_isolated(self):
        with self.assertRaises(ValueError):validate(self.review,self.packet,'2')
    def test_frame_change(self):
        self.review['frames']['extra']=self.review['frames']['f1']
        with self.assertRaises(ValueError):validate(self.review,self.packet,'1')


if __name__=='__main__':unittest.main()
