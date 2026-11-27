import copy
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from early_upper_audit import assert_learning_equal,collapse_diagnostic
from early_upper_video import image_path,render
import numpy as np


class EarlyAuditTests(unittest.TestCase):
    def test_resume_comparison_ignores_only_timing(self):
        a=dict(head={'w':torch.ones(2)},adapter={},optimizer={},history=[dict(step=1,objective=.2,step_ms=5.)])
        b=copy.deepcopy(a);b['history'][0]['step_ms']=10.
        assert_learning_equal(a,b)
        b['history'][0]['objective']=.3
        with self.assertRaises(ValueError):assert_learning_equal(a,b)

    def test_resume_comparison_checks_optimizer(self):
        a=dict(head={},adapter={},optimizer={'step':torch.tensor(2)},history=[])
        b=copy.deepcopy(a);b['optimizer']['step']+=1
        with self.assertRaises(ValueError):assert_learning_equal(a,b)

    def pair(self):
        return [dict(xy=[[10.,20.]]*23,scores=[.9]*23) for _ in range(2)]

    def test_collapse_is_not_accuracy(self):
        out=collapse_diagnostic({'base':self.pair()},[0,0,100,100])['base']
        self.assertEqual(out['coincident_slots'],6)
        self.assertIsNone(out['accuracy'])

    def test_collapse_requires_two_finite_confident_outputs(self):
        pair=self.pair();pair[0]['scores'][11]=.2;pair[1]['xy'][12]=[float('nan'),20.]
        out=collapse_diagnostic({'early':pair},[0,0,100,100])['early']
        self.assertEqual(out['confident_same_joint_slots'],4)

    def test_image_relocation_and_traversal(self):
        root=Path('some_cache').resolve()
        self.assertEqual(image_path({'local_image':'tail.png'},root),root/'tail.png')
        with self.assertRaises(ValueError):image_path({'local_image':'../other.png'},root)

    def test_withheld_render_has_fixed_dimensions(self):
        image=np.zeros((300,500,3),np.uint8)
        r=dict(video_id='example',frame=2,status='withheld_insufficient_upper',predictions={})
        self.assertEqual(render(image,r).size,(1600,820))

    def test_incomplete_numpy_core_namespace_keeps_safe_loader(self):
        from harmony_subset import load_publisher_npy
        stream=io.BytesIO()
        np.save(stream,{'aria01':np.zeros((45,2)),'aria02':np.ones((45,2))})
        with patch.object(np,'_core',SimpleNamespace(),create=True):
            out=load_publisher_npy(stream.getvalue())
        np.testing.assert_array_equal(out['aria02'],np.ones((45,2)))


if __name__=='__main__':unittest.main()
