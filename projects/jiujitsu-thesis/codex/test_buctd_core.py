import copy
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from buctd_core import condition_points, prepare_inputs, vendor_api, verify_weight
from buctd_experiment import diagnosis, checkpoint, save

VENDOR=Path(os.environ.get('BUCTD_VENDOR',str(Path(__file__).parent/'output/vendor_buctd_v1')))
RUNTIME=Path(os.environ.get('BUCTD_RUNTIME',str(Path(__file__).parent/'output/runtime_buctd_v1')))


def task():
    return dict(slots=[dict(current_rtmo=dict(xy=[[100+3*j,100+5*j] for j in range(17)],scores=[.9]*17)) for _ in range(2)])


def pmpose():
    return dict(xy=[[[100+3*j,100+5*j] for j in range(23)] for _ in range(2)],fields={'keypoints_probs':[[.9]*23]*2})


class BuctdTests(unittest.TestCase):
    def test_full17(self):
        xy,valid=condition_points(task(),'rtmo_all',pmpose())
        self.assertEqual(xy.shape,(2,17,2))
        self.assertEqual(valid.sum(),34)

    def test_upper_excludes_hip_leg_condition(self):
        xy,valid=condition_points(task(),'rtmo_upper',pmpose())
        self.assertEqual(valid.sum(),22)
        self.assertFalse(valid[:,11:].any())

    def test_presence_not_visibility_or_oks(self):
        p=pmpose()
        p['fields']['keypoints_probs'][0]=[.1]*23
        self.assertEqual(condition_points(task(),'pmpose_all',p)[1][0].sum(),0)

    def test_outside_image_excluded(self):
        t=task()
        t['slots'][0]['current_rtmo']['xy'][0]=[-1,10]
        self.assertFalse(condition_points(t,'rtmo_all',pmpose())[1][0,0])

    def test_low_score_excluded(self):
        t=task()
        t['slots'][0]['current_rtmo']['scores'][13]=.29
        self.assertFalse(condition_points(t,'rtmo_all',pmpose())[1][0,13])

    def test_no_mutation(self):
        t,p=task(),pmpose()
        old=copy.deepcopy((t,p))
        condition_points(t,'rtmo_upper',p)
        self.assertEqual((t,p),old)

    def test_unknown_arm_rejected(self):
        with self.assertRaises(ValueError):
            condition_points(task(),'future',pmpose())

    def test_nan_rejected(self):
        t=task()
        t['slots'][0]['current_rtmo']['xy'][0][0]=float('nan')
        with self.assertRaises(ValueError):
            condition_points(t,'rtmo_all',pmpose())

    def test_wrong_weight_size_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'COCO-BUCTD-CoAM-W48.pth'
            f.touch()
            with self.assertRaises(ValueError):
                verify_weight(f,'coam')

    def test_changed_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint(Path(d),{'a':1})
            with self.assertRaises(ValueError):
                checkpoint(Path(d),{'a':2})

    def test_prefix_not_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)
            cp=checkpoint(f,{'a':1})
            with self.assertRaises(ValueError):
                save(f,cp,1,{},[])

    def test_resume_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)
            cp=checkpoint(f,{'a':1})
            save(f,cp,0,{'a':1},[])
            self.assertEqual(checkpoint(f,{'a':1})['completed'],[0])

    def test_diagnostics_are_not_accuracy(self):
        p={'xy':np.ones((2,17,2)).tolist()}
        d=diagnosis(p,task())
        self.assertEqual(d['knee_within_20px_predicted_head'],4)
        self.assertIsNone(d['independent_accuracy'])


@unittest.skipUnless(VENDOR.exists() and RUNTIME.exists(),'isolated official vendor/runtime required')
class VendorPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api=vendor_api(VENDOR,RUNTIME,'coam')

    def test_released_model_uses_colored_three_channels(self):
        cfg=self.api[0]
        self.assertTrue(cfg.DATASET.COLORED)
        self.assertFalse(cfg.DATASET.STACKED_CONDITION)

    def test_prompt_peak_range(self):
        h=self.api[1].get_condition_image_colored(np.array([[100,100]]*17),(384,288,3),self.api[1].kpt_colors,None)
        self.assertAlmostEqual(h.max(),255.)
        self.assertGreaterEqual(h.min(),0.)

    def test_empty_prompts_remain_zero(self):
        h=self.api[1].get_condition_image_colored(np.zeros((17,3)),(384,288,3),self.api[1].kpt_colors,None)
        self.assertEqual(h.sum(),0.)

    def test_prepare_keeps_rgb_identical_across_sources(self):
        rgb=np.zeros((360,640,3),np.uint8)
        boxes=np.array([[30,40,320,320],[80,20,500,340]])
        full,valid=condition_points(task(),'rtmo_all',pmpose())
        upper,uv=condition_points(task(),'rtmo_upper',pmpose())
        a=prepare_inputs(rgb,boxes,full,valid,self.api,'coam')[0]
        b=prepare_inputs(rgb,boxes,upper,uv,self.api,'coam')[0]
        self.assertEqual(a.shape,(2,6,384,288))
        self.assertTrue(np.array_equal(a[:,:3],b[:,:3]))
        self.assertFalse(np.array_equal(a[:,3:],b[:,3:]))

    def test_invalid_box_rejected(self):
        xy,valid=condition_points(task(),'rtmo_all',pmpose())
        with self.assertRaises(ValueError):
            prepare_inputs(np.zeros((360,640,3),np.uint8),np.zeros((2,4)),xy,valid,self.api,'coam')

    def test_off_crop_point_not_painted(self):
        helper=self.api[1]
        a=helper.get_condition_image_colored(np.full((17,3),-10),(384,288,3),helper.kpt_colors,None)
        self.assertEqual(a.sum(),0)


if __name__=='__main__':
    unittest.main()
