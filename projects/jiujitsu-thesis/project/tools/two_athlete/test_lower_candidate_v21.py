import copy
from pathlib import Path
import tempfile
import unittest

from lower_candidate_review_v21 import blank, canonical, export_labels, packet_id, validate
from lower_candidate_review_app_v21.server import Store
from small_expert_review_app.server import Conflict


def fixture():
    from PIL import Image
    p = dict(schema='lower-candidate-packet-v21', purpose='training_development_not_evaluation',
             frames=[dict(key='test',case='source',width=640,height=360,image_sha256='',
                 proposals=[dict(id='rtmw_0_13',xy=[20.,30.],suggested_kind='knee')])],media={})
    return p


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.p = fixture(); self.p['packet_id']=packet_id(self.p); self.r=blank(self.p,'1')

    def test_blank_not_ground_truth(self):
        status=validate(self.r,self.p,'1')
        self.assertEqual(status['checked'],0);self.assertFalse(status['ready'])
        self.assertEqual(self.r['frames']['test']['labels']['rtmw_0_13']['kind'],'unreviewed')

    def test_proposal_not_owner(self):
        self.assertIsNone(self.r['frames']['test']['labels']['rtmw_0_13']['owner'])
        self.assertTrue(self.r['model_assisted'])

    def test_source_descriptors_not_clip_media(self):
        self.assertEqual(set(self.r['descriptors']),{'source'})

    def complete(self,kind='nonjoint',owner=None):
        self.r['frames']['test']['scope']='two_athletes'
        self.r['frames']['test']['labels']['rtmw_0_13'].update(kind=kind,owner=owner)
        self.r['descriptors']['source'].update(A='black shirt',B='white shirt')
        self.r['submitted']=True

    def test_explicit_nonjoint_export(self):
        self.complete();out=export_labels(self.p,self.r)
        self.assertEqual(len(out['rows']),1);self.assertEqual(out['rows'][0]['kind'],'nonjoint')
        self.assertFalse(out['optimizer_approved'])

    def test_uncertain_not_negative(self):
        self.complete('uncertain');self.assertEqual(export_labels(self.p,self.r)['rows'],[])

    def test_unknown_owner_joint_allowed(self):
        self.complete('knee','unknown');self.assertFalse(export_labels(self.p,self.r)['rows'][0]['owner_trainable'])

    def test_joint_without_owner_rejected(self):
        self.complete('knee',None)
        with self.assertRaises(ValueError):validate(self.r,self.p,'1')

    def test_descriptor_blocker_explicit(self):
        self.complete('ankle','A');self.r['submitted']=False;self.r['descriptors']['source']['A']=''
        self.assertIn('descriptor_A',[r['reason'] for r in validate(self.r,self.p,'1')['remaining']])

    def test_nonjoint_owner_rejected(self):
        self.complete('nonjoint','A')
        with self.assertRaises(ValueError):validate(self.r,self.p,'1')

    def test_moved_point_not_original_negative(self):
        self.complete('knee','A');self.r['frames']['test']['labels']['rtmw_0_13']['xy']=[25.,35.]
        out=export_labels(self.p,self.r);self.assertEqual(len(out['rows']),1);self.assertEqual(out['rows'][0]['xy'],[25.,35.])
        self.assertEqual(self.p['frames'][0]['proposals'][0]['xy'],[20.,30.])

    def test_provenance_tamper_rejected(self):
        for field,value in [('model_assisted',False),('annotation_source','human'),('purpose','evaluation')]:
            r=copy.deepcopy(self.r);r[field]=value
            with self.assertRaises(ValueError):validate(r,self.p,'1')

    def test_nan_inf_bool_bounds_rejected(self):
        for xy in ([float('nan'),20.],[1.,float('inf')],[True,2.],[640.,20.],[-1.,20.]):
            r=copy.deepcopy(self.r);r['frames']['test']['labels']['rtmw_0_13']['xy']=xy
            with self.assertRaises(ValueError):validate(r,self.p,'1')

    def test_incomplete_submission_rejected(self):
        self.r['submitted']=True
        with self.assertRaises(ValueError):validate(self.r,self.p,'1')

    def test_other_scene_excluded(self):
        self.complete();self.r['frames']['test']['scope']='other';self.assertEqual(export_labels(self.p,self.r)['rows'],[])

    def test_qa_cannot_export(self):
        r=blank(self.p,'1',True)
        with self.assertRaises(ValueError):export_labels(self.p,r,True)

    def test_added_point_explicit(self):
        self.complete();self.r['frames']['test']['extra']=[dict(id='manual_1',kind='ankle',owner='B',xy=[200.,200.])]
        self.assertEqual(len(export_labels(self.p,self.r)['rows']),2)

    def test_unsubmitted_not_exported(self):
        with self.assertRaises(ValueError):export_labels(self.p,self.r)

    def test_candidates_cannot_disappear(self):
        self.r['frames']['test']['labels']={}
        with self.assertRaises(ValueError):validate(self.r,self.p,'1')

    def test_manual_duplicate_id_rejected(self):
        self.r['frames']['test']['extra']=[dict(id='manual_x',kind='uncertain',owner=None,xy=[1.,2.])]*2
        with self.assertRaises(ValueError):validate(self.r,self.p,'1')

    def test_append_only_conflict_and_qa_isolation(self):
        from PIL import Image
        from small_expert_review_app.server import sha
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'packet';(p/'frames').mkdir(parents=True)
            Image.new('RGB',(640,360),'white').save(p/'frames/test.png')
            packet=fixture();packet['frames'][0]['image_sha256']=sha(p/'frames/test.png');packet['packet_id']=packet_id(packet)
            (p/'packet.json').write_bytes(canonical(packet))
            store=Store(p,root/'answers',qa=True);a=store.load('1');b=store.load('2')
            r=copy.deepcopy(a['review']);r['frames']['test']['scope']='uncertain'
            changed=store.save('1',r,a['revision']);self.assertNotEqual(changed['revision'],a['revision'])
            self.assertTrue((root/'answers/reviewer_1/revisions'/(a['revision']+'.json')).exists())
            self.assertEqual(store.load('2')['revision'],b['revision'])
            with self.assertRaises(Conflict):store.save('1',r,a['revision'])
            with self.assertRaises(ValueError):Store(p,root/'answers',qa=False)


if __name__=='__main__':unittest.main()
