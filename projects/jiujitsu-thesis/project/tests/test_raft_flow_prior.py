import unittest
import numpy as np
from raft_flow_prior import sample, dense_propagate


class DenseFlowTests(unittest.TestCase):
    def fields(self):
        forward=np.zeros((40,60,2),np.float32);forward[:,:,0]=3
        return forward,-forward

    def test_constant_translation(self):
        forward,backward=self.fields()
        self.assertEqual(dense_propagate(forward,backward,{13:[10.,15.],15:[20.,25.]}),
                         {13:[13.,15.],15:[23.,25.]})

    def test_subpixel_sampling(self):
        forward,_=self.fields()
        np.testing.assert_allclose(sample(forward,[10.25,15.75]),[3.,0.])

    def test_inconsistent_backward_rejected(self):
        forward,backward=self.fields();backward[:,:,0]=3
        self.assertEqual(dense_propagate(forward,backward,{13:[10.,15.]}),{})

    def test_target_outside_image_rejected(self):
        forward,backward=self.fields()
        self.assertEqual(dense_propagate(forward,backward,{13:[58.,15.]}),{})

    def test_nonfinite_input_rejected(self):
        forward,backward=self.fields()
        self.assertEqual(dense_propagate(forward,backward,{13:[float('nan'),15.]}),{})
        forward[15,10,0]=float('nan')
        self.assertEqual(dense_propagate(forward,backward,{13:[10.,15.]}),{})

    def test_composed_two_past_steps(self):
        fields=self.fields()
        first=dense_propagate(*fields,{13:[10.,15.]})
        self.assertEqual(dense_propagate(*fields,first),{13:[16.,15.]})

    def test_shape_and_threshold_validation(self):
        forward,backward=self.fields()
        with self.assertRaises(ValueError):dense_propagate(forward[:20],backward,{})
        with self.assertRaises(ValueError):dense_propagate(forward,backward,{},max_fb_px=float('nan'))


if __name__=='__main__':unittest.main()
