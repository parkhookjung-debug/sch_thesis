import copy
import unittest
from ground_candidate_packet import adapt_points, select, POSITIONS
from bjj_training_data import validate_manifest


class GroundTests(unittest.TestCase):
    def points(self):
        return [dict(xy=[20, 30], model_score=.9) for _ in range(17)]

    def test_preserves_publisher_score_not_visibility(self):
        result = adapt_points(self.points(), 100, 100)
        self.assertEqual(result[0]['publisher_score'], .9)
        self.assertTrue(all(p['visibility'] is None and p['training_loss_weight'] == 0 for p in result))

    def test_out_of_image_not_clamped(self):
        points = self.points()
        points[13]['xy'] = [-2, 101]
        result = adapt_points(points, 100, 100)
        self.assertFalse(result[13]['in_image'])
        self.assertEqual(result[13]['xy'], [-2, 101])

    def test_low_score_preserved(self):
        points = self.points()
        points[0]['model_score'] = .01
        self.assertEqual(adapt_points(points, 100, 100)[0]['xy'], [20, 30])

    def test_invalid_values_rejected(self):
        for value in (float('inf'), float('nan'), True, None):
            points = self.points()
            points[0]['model_score'] = value
            with self.assertRaises(ValueError):
                adapt_points(points, 100, 100)

    def test_score_above_one_is_not_a_probability_or_clamped(self):
        points = self.points()
        points[0]['model_score'] = 1.12
        result = adapt_points(points, 100, 100)[0]
        self.assertEqual(result['publisher_score'], 1.12)
        self.assertFalse(result['score_in_unit_interval'])
        self.assertIsNone(result['visibility'])

    def test_wrong_schema_rejected(self):
        with self.assertRaises(ValueError):
            adapt_points(self.points() + self.points(), 100, 100)

    def test_invalid_coordinate_rejected(self):
        points = self.points()
        points[0]['xy'] = [float('inf'), 2]
        with self.assertRaises(ValueError):
            adapt_points(points, 100, 100)

    def test_selection_follows_fixed_position_order(self):
        rows = [dict(publisher_position_label=p, poses={'pose1': {}, 'pose2': {}}) for p in reversed(POSITIONS)]
        self.assertEqual([r['publisher_position_label'] for r in select(rows)], list(POSITIONS))

    def test_duplicate_selection_rejected(self):
        rows = [dict(publisher_position_label=p, poses={'pose1': {}, 'pose2': {}}) for p in POSITIONS]
        with self.assertRaises(ValueError):
            select(rows + [copy.deepcopy(rows[0])])

    def test_existing_expert_trainer_still_rejects_publisher_route(self):
        with self.assertRaisesRegex(ValueError, 'Reviewed BJJ manifest required'):
            validate_manifest({'schema_version': 1, 'dataset_kind': 'publisher_weak_pretraining_candidates'}, '.')


if __name__ == '__main__':
    unittest.main()
