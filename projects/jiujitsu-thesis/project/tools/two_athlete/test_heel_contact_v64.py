"""Geometric gates and exact full-feature fallback, never semantic truth."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import heel_contact_views_v64 as v
import heel_contact_infer_v64 as f
import heel_contact_compare_v64 as c


def people():
    a = np.zeros((17, 2)); b = np.zeros((17, 2)); sa = np.zeros(17); sb = np.zeros(17)
    for i, xy in {0:(100,80), 5:(100,100), 6:(140,100), 7:(170,150), 9:(200,180)}.items(): a[i]=xy; sa[i]=.9
    for i, xy in {0:(260,80), 5:(250,100), 6:(290,100), 13:(260,230), 15:(210,190)}.items(): b[i]=xy; sb[i]=.9
    return [dict(xy=x.tolist(), scores=s.tolist(), detector_score=.9) for x,s in ((a,sa),(b,sb))]


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.p = people(); self.h = v.proposals(self.p)[0]
        self.g = np.random.default_rng(2).normal(size=(566,768)).astype(np.float32)
        self.g /= np.linalg.norm(self.g, axis=1, keepdims=True)

    def test_two_candidates(self): self.assertEqual(len(v.proposals(self.p)), 1)
    def test_one_not_forced(self): self.assertEqual(v.proposals(self.p[:1]), [])
    def test_third_rejected(self):
        third = copy.deepcopy(self.p[0]); third['xy'][0]=[500,50]; third['xy'][5]=[500,100]; third['xy'][6]=[550,100]
        self.assertEqual(v.proposals([*self.p,third]), [])
    def test_duplicate_upper_suppressed(self): self.assertEqual(len(v.proposals([*self.p,copy.deepcopy(self.p[0])])), 1)
    def test_low_score_rejected(self):
        self.p[0]['scores'][9]=.49; self.assertEqual(v.proposals(self.p), [])
    def test_far_pair_rejected(self):
        self.p[1]['xy'][15]=[400,300]; self.assertEqual(v.proposals(self.p), [])
    def test_outside_image_rejected(self):
        self.p[1]['xy'][15]=[-1,180]; self.assertEqual(v.proposals(self.p), [])
    def test_single_anchor_fallback(self):
        r=v.temporal_region([[self.h],[],[]]); self.assertFalse(r['available']); self.assertEqual(r['bounds'],[0,0,640,360])
    def test_two_anchor_support(self):
        r=v.temporal_region([[self.h],[self.h],[]]); self.assertTrue(r['available']); self.assertEqual(len(r['support']),2)
        self.assertFalse(r['physical_identity_verified']); self.assertFalse(r['semantic_contact_verified'])
    def test_three_anchor_support(self):
        r=v.temporal_region([[self.h],[self.h],[self.h]]); self.assertEqual(len(r['support']),3)
    def test_large_drift_fallback(self):
        other=copy.deepcopy(self.h); other['center'][0]+=100
        self.assertFalse(v.temporal_region([[self.h],[other],[]])['available'])
    def test_all_pair_spread_gate(self):
        a=copy.deepcopy(self.h); b=copy.deepcopy(self.h); a['center'][0]-=60; b['center'][0]+=60
        r=v.temporal_region([[self.h],[a],[b]]); self.assertEqual(len(r['support']),2); self.assertLessEqual(r['center_spread_px'],64.)
    def test_min_square(self):
        box=v.square([[200,180],[210,190]]); self.assertEqual(box[2]-box[0],160); self.assertEqual(box[3]-box[1],160)
    def test_oversized_rejected(self): self.assertIsNone(v.square([[0,0],[600,300]]))
    def test_square_edge_clamp(self):
        b=v.square([[0,0],[20,20]]); self.assertEqual(b[:2],[0,0]); self.assertEqual(b[2:], [160,160])
        with self.assertRaises(ValueError): v.square([[np.nan,0]])
    def test_exact_full_fallback(self):
        r=f.representations(self.g,self.g.copy(),np.zeros(566,bool))
        for x in r.values(): np.testing.assert_array_equal(x,self.g)
    def test_fallback_change_rejected(self):
        crop=self.g.copy(); crop[0]=-crop[0]
        with self.assertRaises(ValueError): f.representations(self.g,crop,np.zeros(566,bool))
    def test_fusion_unit_norm(self):
        mask=np.zeros(566,bool); mask[0]=True; crop=self.g.copy(); crop[0]=self.g[1]
        r=f.representations(self.g,crop,mask); np.testing.assert_allclose(np.linalg.norm(r['global_plus_contact'],axis=1),1,atol=1e-5)
        np.testing.assert_array_equal(r['global_plus_contact'][1:],self.g[1:])
    def test_report_dependencies(self):
        scope=dict(windows=dict(balanced_accuracy=.5,positive_recall=.5,specificity=.5),group_macro_balanced_accuracy=.5)
        rows=[dict(seed=s,condition=x,scopes={k:scope for k in ('old216','new350','all566')}) for s in c.PROTOCOL['seeds'] for x in c.CONDITIONS]
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder); c.write(p/'comparison.json',dict(summaries=rows,available_windows=20,full_scene_fallbacks=546)); c.write(p/'plan.json',{})
            c.report(p); self.assertIn('contact_roi',(p/'report.md').read_text(encoding='utf-8')); c.report(p)
    def test_frozen_protocol(self):
        self.assertEqual(c.PROTOCOL['expected_new_heads']*100,4800)
        self.assertEqual(c.PROTOCOL['expected_new_heads']+c.PROTOCOL['expected_reused_heads'],72)
        self.assertEqual(v.METHOD['anchors'],[0,8,15]); self.assertIsNone(c.PROTOCOL['contact_accuracy'])
        self.assertFalse(c.PROTOCOL['independent_test']); self.assertTrue(c.PROTOCOL['feature_fallback_not_prediction_fallback'])
    def test_tensor_fixed_native_roi(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'native.png'; Image.new('RGB',(640,360),(100,150,200)).save(p)
            task=dict(frames=[dict(image=str(p),image_sha256=f.sha(p))]*16)
            x=f.tensor(task,[100,80,260,240],[.5]*3,[.5]*3)
            self.assertEqual(tuple(x.shape),(16,3,224,224)); self.assertTrue(x.isfinite().all())
            with self.assertRaises(ValueError): f.tensor(task,[0,0,640,360],[.5]*3,[.5]*3)
    def test_bad_mask(self):
        with self.assertRaises(ValueError): f.representations(self.g,self.g,np.zeros(566,int))
        with self.assertRaises(ValueError): f.representations(self.g[:2],self.g[:2],np.zeros(2,bool))


if __name__ == '__main__': unittest.main()
