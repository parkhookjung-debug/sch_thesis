import unittest
import numpy as np
from heel_event_heatmap_v14 import modes,project,decode_pair


class HeatmapTests(unittest.TestCase):
    def test_single(self):
        h=np.zeros((12,12));h[3,4]=.1
        r=modes(h);self.assertEqual(r['selected_xy'],[4,3]);self.assertEqual(r['status'],'single_region')
    def test_tie(self):
        h=np.zeros((12,12));h[3,4]=.1;h[9,8]=.1
        r=modes(h);self.assertEqual(r['status'],'numeric_multimodal');self.assertIsNone(r['selected_xy'])
    def test_tiny_perturbation(self):
        h=np.zeros((12,12));h[3,4]=.1;h[9,8]=.1000002
        self.assertEqual(modes(h)['numeric_region_count'],2)
    def test_relative_modes(self):
        h=np.zeros((12,12));h[3,4]=1;h[9,8]=.96
        self.assertEqual(modes(h)['status'],'multimodal')
    def test_low_second(self):
        h=np.zeros((12,12));h[3,4]=1;h[9,8]=.9
        self.assertEqual(modes(h)['region_count'],1)
    def test_zero(self):
        self.assertEqual(modes(np.zeros((12,12)))['status'],'nonpositive')
    def test_negative(self):
        self.assertEqual(modes(-np.ones((12,12)))['status'],'nonpositive')
    def test_nan(self):
        with self.assertRaises(ValueError):modes(np.full((4,4),np.nan))
    def test_inf(self):
        with self.assertRaises(ValueError):modes(np.full((4,4),np.inf))
    def test_shape(self):
        with self.assertRaises(ValueError):modes(np.zeros((2,4,4)))
    def test_small(self):
        with self.assertRaises(ValueError):modes(np.zeros((2,2)))
    def test_plateau(self):
        h=np.zeros((12,12));h[3:9,3:9]=1
        r=modes(h);self.assertEqual(r['status'],'broad_support');self.assertIsNone(r['selected_xy'])
    def test_adjacent(self):
        h=np.zeros((12,12));h[3:5,3:5]=1
        self.assertEqual(modes(h)['region_count'],1)
    def test_truncated(self):
        h=np.zeros((20,20));h[2::4,2::4]=1
        r=modes(h);self.assertTrue(r['truncated']);self.assertEqual(len(r['regions']),4)
        self.assertEqual(r['region_count'],25);self.assertIsNone(r['selected_xy'])
    def test_spatial_order(self):
        h=np.zeros((12,12));h[3,4]=.1;h[9,8]=.1000001
        a=modes(h)['regions'];h[3,4]+=.0000002;b=modes(h)['regions']
        self.assertEqual([r['xy'] for r in a],[r['xy'] for r in b])
    def test_not_probability(self):
        r=modes(np.eye(5));self.assertFalse(r['score_is_probability'])
        self.assertFalse(r['measurement_eligible']);self.assertFalse(r['identity_verified'])
    def test_projection(self):
        h=np.zeros((12,12));h[3,4]=1
        r=project(modes(h),[[2,0,10],[0,2,20]])
        self.assertEqual(r['selected_image_xy'],[18.,26.])
    def test_outside(self):
        h=np.zeros((12,12));h[3,4]=1
        r=project(modes(h),[[1,0,1000],[0,1,0]])
        self.assertIsNone(r['selected_image_xy']);self.assertEqual(r['status'],'outside_image')
    def test_bad_affine(self):
        with self.assertRaises(ValueError):project(modes(np.eye(5)),np.zeros((3,3)))
    def test_decode_shape(self):
        with self.assertRaises(ValueError):decode_pair(np.zeros((2,23,64,48)),np.zeros((2,2,3)))
    def test_decode_full(self):
        h=np.zeros((2,17,96,72));h[:,:,30,30]=1
        r=decode_pair(h,np.array([[[1,0,0],[0,1,0]]]*2))
        self.assertEqual(len(r),8);self.assertTrue(all(x['joint'] in (13,14,15,16) for x in r))
    def test_input_unchanged(self):
        h=np.eye(5);original=h.copy();modes(h);np.testing.assert_array_equal(h,original)
    def test_scale_relative(self):
        h=np.zeros((12,12));h[3,4]=2;h[9,8]=1.92
        self.assertEqual(modes(h)['region_count'],modes(h*10)['region_count'])
    def test_no_mean_between_limbs(self):
        h=np.zeros((12,12));h[3,4]=1;h[9,8]=1
        self.assertIsNone(modes(h)['selected_xy'])


if __name__=='__main__':unittest.main()
