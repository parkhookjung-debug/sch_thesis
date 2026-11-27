"""Matched size/location controls, preserved fallback, frozen comparison."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import heel_contact_controls_v65 as v
import heel_contact_control_compare_v65 as c


class ControlTests(unittest.TestCase):
    def test_valid_sizes(self):
        self.assertEqual(v.valid_box([0,0,160,160]),160); self.assertEqual(v.valid_box([320,40,640,360]),320)
    def test_nonsquare_rejected(self):
        with self.assertRaises(ValueError): v.control_box([0,0,200,160],'center')
    def test_outside_rejected(self):
        with self.assertRaises(ValueError): v.control_box([-1,0,159,160],'center')
    def test_float_rejected(self):
        with self.assertRaises(ValueError): v.control_box([0.,0,160,160],'center')
    def test_tiny_rejected(self):
        with self.assertRaises(ValueError): v.control_box([0,0,100,100],'center')
    def test_unknown_variant(self):
        with self.assertRaises(ValueError): v.control_box([0,0,160,160],'best_score')
    def test_center_fixed(self): self.assertEqual(v.control_box([0,0,160,160],'center'),[240,100,400,260])
    def test_odd_size(self): self.assertEqual(v.control_box([10,10,171,171],'center'),[239,99,400,260])
    def test_offset_farthest(self):
        a=[0,0,160,160]; self.assertEqual(v.control_box(a,'offset'),[480,200,640,360])
    def test_offset_tie(self): self.assertEqual(v.control_box([240,100,400,260],'offset'),[0,0,160,160])
    def test_offset_optimal(self):
        a=[180,110,380,310]; b=v.control_box(a,'offset'); center=np.array([280.,210.]); chosen=np.array(b[:2])+100
        best=max(np.sum((np.array(p)+100-center)**2) for p in ((0,0),(0,160),(440,0),(440,160)))
        self.assertEqual(float(np.sum((chosen-center)**2)),float(best))
    def test_identity_iou(self): self.assertEqual(v.iou([0,0,160,160],[0,0,160,160]),1.)
    def test_disjoint_iou(self): self.assertEqual(v.iou([0,0,160,160],[480,200,640,360]),0.)
    def test_iou_symmetry(self):
        a=[100,100,300,300]; b=[200,100,400,300]; self.assertEqual(v.iou(a,b),v.iou(b,a)); self.assertAlmostEqual(v.iou(a,b),1/3)
    def test_all_sides_bounded(self):
        for side in (160,161,200,319,320):
            a=[640-side,360-side,640,360]
            for mode in v.VARIANTS: self.assertEqual(v.valid_box(v.control_box(a,mode)),side)
    def test_no_mutation(self):
        a=[100,50,300,250]; before=copy.deepcopy(a); v.control_box(a,'offset'); self.assertEqual(a,before)
    def test_exact_fallback(self):
        g=np.zeros((566,768),np.float32); g[:,0]=1.; crop=g.copy(); mask=np.zeros(566,bool); mask[0]=True; crop[0,0]=0.; crop[0,1]=1.
        r=v.representations(g,crop,mask)
        np.testing.assert_array_equal(r['contact_roi'][1:],g[1:]); np.testing.assert_array_equal(r['global_plus_contact'][1:],g[1:])
    def test_control_fusion_norm(self):
        g=np.zeros((566,768),np.float32); g[:,0]=1.; crop=np.zeros_like(g); crop[:,1]=1.
        r=v.representations(g,crop,np.ones(566,bool)); np.testing.assert_allclose(np.linalg.norm(r['global_plus_contact'],axis=1),1.,atol=1e-5)
    def test_compute_protocol(self):
        self.assertEqual(c.PROTOCOL['expected_new_heads']*100,9600)
        self.assertEqual(c.PROTOCOL['expected_new_heads']+c.PROTOCOL['expected_reused_heads'],168)
        self.assertEqual(v.METHOD['original_encoder_examples']+v.METHOD['verification_examples'],356)
    def test_guardrails(self):
        for k in ('negative_control_truth','source_tuning','threshold_tuning','model_selection','independent_test','production_model_modified'): self.assertFalse(c.PROTOCOL[k])
        self.assertEqual(c.PROTOCOL['new_pose_frames'],0); self.assertFalse(v.METHOD['overlap_exclusion'])
    def test_deterministic_across_calls(self):
        a=[318,121,478,281]
        for mode in v.VARIANTS: self.assertEqual(v.control_box(a,mode),v.control_box(a,mode))
    def test_report_dependencies(self):
        scope=dict(windows=dict(balanced_accuracy=.5,positive_recall=.5,specificity=.5),group_macro_balanced_accuracy=.5)
        rows=[dict(seed=s,condition=t,scopes={k:scope for k in ('old216','new350','all566')}) for s in c.PROTOCOL['seeds'] for t in c.CONDITIONS]
        control=dict(available=True,boxes=dict(center=[240,100,400,260],offset=[0,0,160,160]),original_bounds=[240,100,400,260],iou_with_candidate=dict(center=1.,offset=0.))
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder); c.write(p/'comparison.json',dict(summaries=rows)); c.write(p/'plan.json',{}); c.write(p/'method_plan.json',dict(controls=[control]*176))
            c.report(p,p); self.assertIn('offset_roi',(p/'report.md').read_text(encoding='utf-8')); c.report(p,p)


if __name__=='__main__': unittest.main()
