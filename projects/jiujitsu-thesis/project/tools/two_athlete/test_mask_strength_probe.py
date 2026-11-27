import copy
import unittest
import numpy as np
from mask_strength_probe import MEAN, STD, actual_rgb, check_control, input_diagnostics, input_sheet, strength_pipeline


class StrengthTests(unittest.TestCase):
    def pipeline(self):
        return [{'type':'LoadImage'},{'type':'MaskBackground','alpha':.25,'continue_on_failure':False},
                {'type':'TopdownAffine','input_size':[192,256]}]

    def test_only_alpha_changes(self):
        source = self.pipeline()
        result = strength_pipeline(source,.75)
        expected = copy.deepcopy(source)
        expected[1]['alpha'] = .75
        self.assertEqual(result,expected)
        self.assertEqual(source,self.pipeline())

    def test_frozen_strengths(self):
        for alpha in [-1,0,.5,2,float('nan')]:
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                strength_pipeline(self.pipeline(),alpha)

    def test_mask_missing_or_duplicate(self):
        for pipeline in [[],self.pipeline()+[self.pipeline()[1]]]:
            with self.assertRaises(ValueError):
                strength_pipeline(pipeline,1.)

    def test_reject_random_mask(self):
        for key,value in [('prob',.9),('erode_prob',.1),('dilate_prob',.1)]:
            pipeline = self.pipeline()
            pipeline[1][key] = value
            with self.assertRaises(ValueError):
                strength_pipeline(pipeline,.75)

    def test_reject_changed_baseline(self):
        for key,value in [('alpha',.5),('continue_on_failure',True)]:
            pipeline=self.pipeline()
            pipeline[1][key]=value
            with self.assertRaises(ValueError):
                strength_pipeline(pipeline,.75)

    def test_rgb_roundtrip(self):
        rgb=np.random.default_rng(2).integers(0,256,(2,256,192,3),dtype=np.uint8)
        tensor=((rgb-MEAN)/STD).transpose(0,3,1,2).astype(np.float32)
        np.testing.assert_array_equal(actual_rgb([tensor]),rgb)

    def test_invalid_capture(self):
        for capture in [[],[np.zeros((1,3,256,192))],[np.full((2,3,256,192),np.nan)],
                        [np.full((2,3,256,192),100.)]]:
            with self.assertRaises(ValueError):
                actual_rgb(capture)

    def test_control_exact(self):
        xy=np.ones((2,23,2))
        fields={'test':np.ones((2,23))}
        self.assertEqual(check_control(xy,fields,{'xy':xy.tolist(),'fields':fields}),{'xy':0.,'test':0.})

    def test_control_change_rejected(self):
        with self.assertRaises(ValueError):
            check_control(np.zeros((2,23,2)),{}, {'xy':np.ones((2,23,2))})

    def test_dimming_diagnostics(self):
        images=[np.full((2,256,192,3),x,dtype=np.uint8) for x in [100,30,0]]
        report=input_diagnostics(images)
        self.assertEqual(report[2]['black_pixel_fraction_per_target'],[1.,1.])
        self.assertEqual(report[0]['changed_pixel_fraction_vs_control'],[0.,0.])
        self.assertTrue(report[1]['not_accuracy'])

    def test_brightening_rejected(self):
        with self.assertRaises(ValueError):
            input_diagnostics([np.full((2,256,192,3),x,dtype=np.uint8) for x in [20,100,0]])

    def test_sheet_size(self):
        self.assertEqual(input_sheet([np.zeros((2,256,192,3),dtype=np.uint8)]*3,'test').size,(1200,310))


if __name__ == '__main__':
    unittest.main()
