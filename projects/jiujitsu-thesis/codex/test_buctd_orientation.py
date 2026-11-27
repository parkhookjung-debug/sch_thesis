from pathlib import Path
import os
import unittest

import numpy as np
from buctd_core import prepare_inputs, vendor_api
from buctd_orientation import torso_rotation,rotated_extent,prepare_upright

VENDOR=Path(os.environ.get('BUCTD_VENDOR',str(Path(__file__).parent/'output/vendor_buctd_v1')))
RUNTIME=Path(os.environ.get('BUCTD_RUNTIME',str(Path(__file__).parent/'output/runtime_buctd_v1')))


def person(shoulder,hip):
    xy=np.ones((17,2))*100
    xy[5]=xy[6]=shoulder
    xy[11]=xy[12]=hip
    return dict(xy=xy.tolist(),scores=[.9]*17)


class GeometryTests(unittest.TestCase):
    def test_standing_is_zero(self):
        self.assertAlmostEqual(torso_rotation(person([100,100],[100,180]))[0],0)

    def test_inverted_is_180(self):
        self.assertAlmostEqual(abs(torso_rotation(person([100,180],[100,100]))[0]),180)

    def test_sideways_is_90(self):
        self.assertAlmostEqual(torso_rotation(person([180,100],[100,100]))[0],90)

    def test_low_confidence_fallback(self):
        p=person([100,180],[100,100])
        p['scores'][11]=.1
        self.assertEqual(torso_rotation(p)[0],0)

    def test_short_axis_fallback(self):
        self.assertEqual(torso_rotation(person([100,100],[100,105]))[0],0)

    def test_extent_swaps_at_90(self):
        _,size=rotated_extent([10,20,210,120],90)
        np.testing.assert_allclose(size,[100,200])

    def test_bad_box_rejected(self):
        with self.assertRaises(ValueError):
            rotated_extent([10,20,1,2],30)


@unittest.skipUnless(VENDOR.exists() and RUNTIME.exists(),'official vendor/runtime needed')
class CropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api=vendor_api(VENDOR,RUNTIME,'coam')

    def test_zero_rotation_equals_original_preprocessing(self):
        rgb=np.zeros((360,640,3),np.uint8)
        boxes=np.asarray([[10,20,200,300],[80,40,500,300]],np.float32)
        xy=np.full((2,17,2),100,np.float32)
        valid=np.ones((2,17),bool)
        old=prepare_inputs(rgb,boxes,xy,valid,self.api,'coam')
        new,_=prepare_upright(rgb,boxes,xy,valid,[0,0],self.api)
        np.testing.assert_allclose(old[0],new[0],atol=0,rtol=0)

    def test_inverse_geometry_roundtrip(self):
        transforms=self.api[2]
        for angle in (-180,-90,-40,0,90,180):
            c=np.array([300,200],np.float32)
            s=np.array([2,2.7],np.float32)
            forward=transforms.get_affine_transform(c,s,angle,[288,384])
            inverse=transforms.get_affine_transform(c,s,angle,[288,384],inv=1)
            for point in ([200,120],[350,290],[300,200]):
                recovered=transforms.affine_transform(transforms.affine_transform(point,forward),inverse)
                np.testing.assert_allclose(recovered,point,atol=1e-4)

    def test_decoder_restores_rotated_frame(self):
        rgb=np.zeros((360,640,3),np.uint8)
        boxes=np.array([[100,50,500,330],[100,50,500,330]])
        xy=np.full((2,17,2),200,np.float32)
        valid=np.ones((2,17),bool)
        inp,api=prepare_upright(rgb,boxes,xy,valid,[90,-180],self.api)
        heatmaps=np.zeros((2,17,96,72),np.float32)
        heatmaps[:,:,30,20]=1
        decoded,_=api[3](api[0],heatmaps,inp[1],inp[2])
        for r,angle in enumerate((90,-180)):
            inv=self.api[2].get_affine_transform(inp[1][r],inp[2][r],angle,[72,96],inv=1)
            expected=self.api[2].affine_transform([20,30],inv)
            np.testing.assert_allclose(decoded[r],np.tile(expected,(17,1)),atol=1e-4)


if __name__=='__main__':
    unittest.main()
