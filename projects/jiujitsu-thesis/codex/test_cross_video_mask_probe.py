import copy
import unittest
import numpy as np
from cross_video_mask_probe import displacement, masked_overlay, polygon_masks, region_audit, validate_regions


class MaskComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [{'video_id': 'a', 'frame': 10}, {'video_id': 'b', 'frame': 20}]
        self.config = {'not_ground_truth': True, 'condition': 'developer_coarse', 'frames': copy.deepcopy(self.tasks)}
        self.region = {'athletes': [{'target_athlete_id': s, 'polygons': [[[1, 1], [15, 1], [15, 15], [1, 15]]]} for s in ['A', 'B']]}

    def test_exact_plan(self):
        validate_regions(self.config, self.tasks)
        self.config['frames'].reverse()
        with self.assertRaises(ValueError):
            validate_regions(self.config, self.tasks)

    def test_unverified_required(self):
        self.config['not_ground_truth'] = False
        with self.assertRaises(ValueError):
            validate_regions(self.config, self.tasks)

    def test_no_duplicate_plan(self):
        with self.assertRaises(ValueError):
            validate_regions(self.config, [self.tasks[0], self.tasks[0]])

    def test_nonempty_binary_masks(self):
        masks = polygon_masks(self.region, 72, 128)
        self.assertEqual(masks.shape, (2, 128, 72))
        self.assertEqual(set(np.unique(masks)), {0, 1})
        self.region['athletes'][0]['polygons'] = []
        with self.assertRaises(ValueError):
            polygon_masks(self.region, 72, 128)

    def test_out_of_bounds(self):
        self.region['athletes'][0]['polygons'][0][0] = [72, 1]
        with self.assertRaises(ValueError):
            polygon_masks(self.region, 72, 128)

    def test_displacement_not_accuracy(self):
        a = np.zeros((2, 23, 2))
        b = a + np.array([3, 4])
        result = displacement(a, b)
        self.assertEqual(result['median_px'], 5)
        self.assertFalse(result['is_ground_truth_error'])
        b[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            displacement(a, b)

    def test_stable_visuals(self):
        rgb = np.zeros((128, 72, 3), dtype=np.uint8)
        xy, scores = np.ones((2, 23, 2)), np.ones((2, 23))
        sheet = masked_overlay(rgb, np.array([[0, 0, 72, 128]]*2), xy, scores, 'test')
        self.assertEqual(sheet.size, (1200, 580))
        actual = np.zeros((2, 256, 192, 3), dtype=np.uint8)
        self.assertEqual(region_audit(rgb, polygon_masks(self.region, 72, 128), actual, actual).size, (1200, 520))


if __name__ == '__main__':
    unittest.main()
