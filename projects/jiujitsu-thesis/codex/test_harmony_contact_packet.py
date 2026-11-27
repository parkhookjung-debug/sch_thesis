import argparse
import copy
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from harmony_contact_packet import SIZE, select, training_candidate, read_member, run, verify
from harmony_subset import load_publisher_npy
from contact_projection_loader import candidate_tensors, require_trainable
from recovery_probe import read


def index_rows(sequences=10,frames=10):
    rows=[]
    for s in range(sequences):
        prefix=f'02_grappling/{s+1:03d}_grappling'
        for f in range(frames):
            rows.extend(dict(name=n) for n in (f'{prefix}/exo/cam01/images/{f:05d}.jpg',
                f'{prefix}/processed_data/poses2d/cam01/{f:05d}.npy',
                f'{prefix}/processed_data/bbox/cam01/{f:05d}.npy'))
    return rows


class ContactTests(unittest.TestCase):
    def row(self):
        subjects=[training_candidate(dict(smpl45_xy=np.ones((45,2)).tolist(),publisher_instance_id=s),100,100)
                  for s in ('aria01','aria02')]
        return dict(width=100,height=100,training_eligible=False,identity_verified=False,
                    source=dict(camera='cam01'),label_origin='publisher_multi_view_model_derived',
                    split='development_quarantine',body_candidates=subjects,
                    conservative_subject_pool_group='unresolved_pool')

    def test_loader_has_candidates_but_no_visibility_or_loss(self):
        t=candidate_tensors(self.row())
        self.assertEqual(t['xy'].shape,(2,23,2))
        self.assertEqual(int(t['candidate_available'].sum()),24)
        self.assertFalse(t['loss_weights'].any())
        self.assertFalse(t['visibility_known'].any())
        with self.assertRaises(ValueError):
            require_trainable(t)

    def test_loader_rejects_silent_training_promotion(self):
        row=self.row(); row['body_candidates'][0]['training_loss_weights'][11]=1
        with self.assertRaises(ValueError):
            candidate_tensors(row)

    def test_loader_rejects_invented_visibility(self):
        row=self.row(); row['body_candidates'][0]['keypoints'][11]['visibility']=True
        with self.assertRaises(ValueError):
            candidate_tensors(row)

    def test_loader_rejects_mapping_and_camera_change(self):
        row=self.row(); row['body_candidates'][0]['keypoints'][11]['source_index']=2
        with self.assertRaises(ValueError):
            candidate_tensors(row)
        row=self.row(); row['source']['camera']='cam02'
        with self.assertRaises(ValueError):
            candidate_tensors(row)

    def test_loader_does_not_mutate_source(self):
        row=self.row(); original=copy.deepcopy(row)
        candidate_tensors(row)
        self.assertEqual(row,original)

    def test_fixed_even_selection(self):
        p,info=select(index_rows())
        self.assertEqual(len(p),24)
        self.assertEqual(info['available_sequences'],10)
        self.assertEqual(p[0]['sequence'],'001_grappling')
        self.assertEqual(p[-1]['sequence'],'010_grappling')
        self.assertEqual([r['frame'] for r in p[:3]],[0,4,8])
        self.assertEqual(len({r['image'] for r in p}),24)

    def test_only_cam01(self):
        rows=index_rows(1)
        rows+= [dict(name=r['name'].replace('cam01','cam02')) for r in rows]
        p,_=select(rows)
        self.assertEqual(len(p),3)
        self.assertTrue(all(r['camera']=='cam01' for r in p))

    def test_missing_annotations_excluded(self):
        rows=[r for r in index_rows(1,11) if not r['name'].endswith('poses2d/cam01/00000.npy')]
        p,_=select(rows)
        self.assertEqual(p[0]['frame'],1)

    def test_duplicate_names_rejected(self):
        rows=index_rows(1)
        with self.assertRaises(ValueError):
            select(rows+[rows[0]])

    def test_short_sequence_rejected(self):
        with self.assertRaises(ValueError):
            select(index_rows(1,9))

    def test_body_mapping_keeps_uncertainty(self):
        xy=np.arange(90).reshape(45,2).tolist()
        c=training_candidate(dict(smpl45_xy=xy,publisher_instance_id='aria01'),100,100)
        self.assertEqual(c['keypoints'][5]['xy'],xy[16])
        self.assertEqual(c['keypoints'][16]['xy'],xy[8])
        self.assertEqual(c['training_loss_weights'],[0]*17)
        self.assertFalse(c['training_eligible'])
        self.assertFalse(c['identity_verified'])
        self.assertTrue(all(p is None for p in c['keypoints'][:5]))
        self.assertTrue(all(p['visibility'] is None and p['confidence'] is None for p in c['keypoints'][5:]))

    def test_in_image_not_visibility(self):
        xy=np.full((45,2),-1.).tolist()
        c=training_candidate(dict(smpl45_xy=xy,publisher_instance_id='aria01'),100,100)
        self.assertFalse(c['keypoints'][5]['in_image'])
        self.assertIsNone(c['keypoints'][5]['visibility'])

    def test_nonfinite_rejected(self):
        xy=np.zeros((45,2)); xy[0,0]=np.nan
        with self.assertRaises(ValueError):
            training_candidate(dict(smpl45_xy=xy.tolist(),publisher_instance_id='aria01'),100,100)

    def test_safe_npy_numpy_compatibility(self):
        stream=io.BytesIO()
        expected={'aria01':np.zeros((45,2)),'aria02':np.ones((45,2))}
        np.save(stream,expected)
        result=load_publisher_npy(stream.getvalue())
        np.testing.assert_array_equal(result['aria02'],expected['aria02'])

    def test_member_size_guard_and_partial_crc(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('image.jpg',b'abcdef')
        with tempfile.TemporaryDirectory() as d,zipfile.ZipFile(buf) as z:
            output=Path(d); info=z.getinfo('image.jpg')
            with self.assertRaises(ValueError):
                read_member(z,info,output,'local.jpg',5)
            self.assertEqual(read_member(z,info,output,'local.jpg',10),b'abcdef')
            (output/'local.jpg').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                read_member(z,info,output,'local.jpg',10)

    def test_actual_packet_resume_matches_samples(self):
        jpg=io.BytesIO(); Image.new('RGB',(80,60),'white').save(jpg,format='JPEG')
        poses=io.BytesIO(); np.save(poses,{'aria01':np.ones((45,2))*20,'aria02':np.ones((45,2))*30})
        boxes=io.BytesIO(); np.save(boxes,{'aria01':np.array([1,1,50,50]),'aria02':np.array([10,10,70,55])})
        blob=io.BytesIO()
        with zipfile.ZipFile(blob,'w',zipfile.ZIP_DEFLATED) as z:
            for r in index_rows(2):
                data=jpg if r['name'].endswith('.jpg') else poses if '/poses2d/' in r['name'] else boxes
                z.writestr(r['name'],data.getvalue())
        class Remote(io.BytesIO):
            def __init__(self,url,budget):
                super().__init__(blob.getvalue())
                self.size=SIZE; self.etag='synthetic'; self.transferred=0
            def read(self,n=-1):
                data=super().read(n); self.transferred+=len(data); return data
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            a,b=Path(d)/'resume',Path(d)/'direct'
            run(argparse.Namespace(output=a,max_samples=3),Remote)
            self.assertEqual(len(read(a/'checkpoint.json')['completed']),3)
            run(argparse.Namespace(output=a,max_samples=3),Remote)
            run(argparse.Namespace(output=b,max_samples=24),Remote)
            ca,cb=read(a/'checkpoint.json'),read(b/'checkpoint.json')
            self.assertEqual(ca['status'],'complete')
            for name,sha in ca['files'].items():
                if name!='summary.json':
                    self.assertEqual(sha,cb['files'][name],name)
            def forbidden(*args,**kwargs):
                raise AssertionError('No network after completion')
            run(argparse.Namespace(output=a,max_samples=24),forbidden)
            (a/'sample_00.json').write_text('{}')
            with self.assertRaises(ValueError):
                verify(a,ca)


if __name__=='__main__':
    unittest.main()
