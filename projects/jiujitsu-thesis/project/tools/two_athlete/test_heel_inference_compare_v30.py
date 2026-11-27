import unittest
import numpy as np
from heel_inference_compare_v30 import transform_scores


class SmoothingTests(unittest.TestCase):
    def inputs(self):
        units = [dict(key=str(i), clip='a' if i<3 else 'b', reference_time_s=i) for i in range(4)]
        scores = [dict(key=str(i), case=u['clip'], weak_grip_score=v) for i,(u,v) in enumerate(zip(units,[0.,1.,0.,1.]))]
        return units, scores
    def test_raw_scores_unchanged(self):
        np.testing.assert_array_equal(transform_scores(*self.inputs(), 0), [0,1,0,1])
    def test_mean_does_not_cross_clip_boundary(self):
        np.testing.assert_allclose(transform_scores(*self.inputs(), 1), [.5,1/3,.5,1])
    def test_duplicate_key_rejected(self):
        units,scores=self.inputs(); scores[1]['key']=scores[0]['key']
        with self.assertRaises(ValueError): transform_scores(units,scores,1)
    def test_missing_score_not_negative(self):
        units,scores=self.inputs()
        with self.assertRaises(ValueError): transform_scores(units,scores[:-1],1)
    def test_other_person_or_clip_score_rejected(self):
        units,scores=self.inputs(); scores[0]['case']='b'
        with self.assertRaises(ValueError): transform_scores(units,scores,1)
    def test_nan_not_zero(self):
        units,scores=self.inputs(); scores[0]['weak_grip_score']=float('nan')
        with self.assertRaises(ValueError): transform_scores(units,scores,1)


if __name__=='__main__': unittest.main()
