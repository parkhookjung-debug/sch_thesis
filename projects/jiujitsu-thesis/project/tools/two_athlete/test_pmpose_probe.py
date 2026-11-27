from types import SimpleNamespace
import unittest
import numpy as np
from pmpose_probe import FIELDS, extract_predictions, probability_table, review_flags


class PMPoseTests(unittest.TestCase):
    def predictions(self):
        fields = {k:np.full((1,23),.7) for k in FIELDS}
        return [SimpleNamespace(pred_instances=SimpleNamespace(keypoints=np.full((1,23,2),10.),**fields)) for _ in range(2)]

    def inputs(self):
        xy = np.full((2,23,2),10.)
        xy[1] = 70
        masks = np.zeros((2,100,100),dtype=np.uint8)
        masks[0,:50,:50]=1
        masks[1,50:,50:]=1
        return xy,np.ones((2,23)),np.ones((2,23)),masks,np.array([[0,0,50,50],[50,50,100,100]])

    def test_actual_fields(self):
        xy,values=extract_predictions(self.predictions())
        self.assertEqual(xy.shape,(2,23,2))
        self.assertEqual(set(values),set(FIELDS))

    def test_no_visibility_fallback(self):
        predictions=self.predictions()
        del predictions[0].pred_instances.keypoints_visible
        with self.assertRaises(AttributeError):
            extract_predictions(predictions)

    def test_bad_probability(self):
        for value in [np.nan,-.01,1.01]:
            predictions=self.predictions()
            predictions[0].pred_instances.keypoints_probs=np.full((1,23),value)
            with self.assertRaises(ValueError):
                extract_predictions(predictions)

    def test_score_contract(self):
        predictions=self.predictions()
        predictions[0].pred_instances.keypoints_oks=np.zeros((1,23))
        with self.assertRaises(ValueError):
            extract_predictions(predictions)

    def test_flags_never_approve(self):
        flags=review_flags(*self.inputs())
        for a in flags:
            self.assertFalse(a['identity_verified'])
            self.assertIsNone(a['athlete_id'])
            for p in a['joints'].values():
                self.assertEqual(p['review_reasons'],[])
                self.assertFalse(p['measurement_eligible'])

    def test_other_region_and_collision(self):
        args=list(self.inputs())
        args[0][0,13]=args[0][1,13]
        flags=review_flags(*args)
        reasons=flags[0]['joints']['left_knee']['review_reasons']
        self.assertIn('other_region_only',reasons)
        self.assertIn('two_targets_near_same_named_joint',reasons)

    def test_out_of_image_and_uncertainty(self):
        args=list(self.inputs())
        args[0][0,15]=[-5,10]
        args[1][0,15]=.1
        args[2][0,15]=.1
        reasons=review_flags(*args)[0]['joints']['left_ankle']['review_reasons']
        self.assertEqual(set(reasons),{'out_of_image','low_predicted_presence','low_predicted_visibility'})

    def test_table_dimensions(self):
        _,values=extract_predictions(self.predictions())
        self.assertEqual(probability_table(values,review_flags(*self.inputs()),'test').size,(1200,320))


if __name__=='__main__':
    unittest.main()
