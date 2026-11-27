import copy
import unittest

import numpy as np

import masked_pose_rotation as rotation


def poses(offsets=(0,0,0,0)):
    results = []
    for x in offsets:
        xy = np.full((23,2),50.)
        xy[:,0] += x
        results.append(dict(status='predicted_unverified',xy=xy.tolist(),
            diagnostics={'lower':{str(j):{'review_reasons':[]} for j in range(11,17)}}))
    return results


class MaskedRotationTests(unittest.TestCase):
    def test_pixel_inverse_matches_rotated_image(self):
        image = np.zeros((7,11),np.uint8)
        image[2,8] = 1
        for k in range(4):
            y,x = np.nonzero(np.rot90(image,k))
            actual = rotation.restore_points(np.array([[x[0],y[0]]]),k,11,7)
            np.testing.assert_array_equal(actual,[[8,2]])

    def test_box_area_preserved(self):
        for k in range(4):
            x0,y0,x1,y1 = rotation.rotate_box([2,1,9,6],k,11,7)
            self.assertEqual((x1-x0)*(y1-y0),35)

    def test_full_image_box(self):
        self.assertEqual(rotation.rotate_box([0,0,11,7],1,11,7),[0,0,7,11])

    def test_labels_not_swapped(self):
        raw = np.arange(46).reshape(23,2).astype(float)
        restored = rotation.restore_points(raw,2,200,100)
        np.testing.assert_array_equal(restored[11],[199-raw[11,0],99-raw[11,1]])
        np.testing.assert_array_equal(restored[12],[199-raw[12,0],99-raw[12,1]])

    def test_outside_not_clamped(self):
        xy = rotation.restore_points(np.array([[300.,5.]]),0,200,100)
        self.assertEqual(xy[0,0],300.)

    def test_invalid_rotation(self):
        with self.assertRaises(ValueError):
            rotation.rotate_box([0,0,11,7],4,11,7)

    def test_four_agree_unverified(self):
        result = rotation.leg_consensus(poses(),100)['left']
        self.assertEqual(result['support'],[0,1,2,3])
        self.assertFalse(result['measurement_eligible'])
        self.assertFalse(result['owner_verified'])

    def test_three_agree_one_outlier(self):
        result = rotation.leg_consensus(poses((0,1,2,200)),100)['left']
        self.assertEqual(result['support'],[0,1,2])
        self.assertEqual(result['source_rotation'],90)
        self.assertEqual(result['xy'],[[51.,50.]]*3)

    def test_not_averaged(self):
        source = poses((0,1,9,200))
        result = rotation.leg_consensus(source,100)['left']
        k = result['source_rotation']//90
        self.assertEqual(result['xy'],[source[k]['xy'][j] for j in rotation.LEGS['left']])

    def test_multiple_cliques_abstain(self):
        result = rotation.leg_consensus(poses((0,10,10,25)),100)['left']
        self.assertEqual(result['reason'],'multiple_incompatible_consensus_groups')
        self.assertIsNone(result['xy'])

    def test_two_not_enough(self):
        variants = poses()
        for k in (2,3):
            variants[k]['diagnostics']['lower']['11']['review_reasons'] = ['uncertain']
        result = rotation.leg_consensus(variants,100)['left']
        self.assertEqual(result['reason'],'insufficient_eligible_rotations')

    def test_whole_chain_not_independent_joints(self):
        variants = poses()
        for k,j in enumerate((11,13,15)):
            variants[k]['diagnostics']['lower'][str(j)]['review_reasons'] = ['uncertain']
        self.assertIsNone(rotation.leg_consensus(variants,100)['left']['xy'])

    def test_one_joint_outlier_breaks_chain(self):
        variants = poses()
        variants[0]['xy'][15] = [1000,1000]
        variants[1]['xy'][13] = [1000,1000]
        self.assertEqual(rotation.leg_consensus(variants,100)['left']['reason'],'inconsistent_rotations')

    def test_missing_targets(self):
        variants = [{'status':'no_current_upper_candidate'} for _ in range(4)]
        self.assertIsNone(rotation.leg_consensus(variants,100)['left']['xy'])

    def test_invalid_scale(self):
        for scale in (0,-1,float('nan')):
            with self.assertRaises(ValueError):
                rotation.leg_consensus(poses(),scale)

    def test_does_not_mutate_inputs(self):
        variants = poses((0,1,2,300))
        before = copy.deepcopy(variants)
        rotation.leg_consensus(variants,100)
        self.assertEqual(variants,before)


if __name__=='__main__':
    unittest.main()
