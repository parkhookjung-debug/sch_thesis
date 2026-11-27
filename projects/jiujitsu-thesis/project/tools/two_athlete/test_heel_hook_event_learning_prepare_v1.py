import copy
import unittest
import numpy as np
from heel_hook_event_learning_prepare_v1 import pose_vector
from test_heel_hook_regions_v1 import fixture
from heel_hook_event_learning_v1 import EVENTS, blockers


class PrepareTests(unittest.TestCase):
    def test_missing_pose_zero_with_unusable_flag(self):
        window, rows, cache, associations = fixture()
        for row in rows:
            row['pose_reference'] = None
        vector, quality = pose_vector(window, rows, cache, associations)
        self.assertFalse(vector.any())
        self.assertFalse(quality['pose_usable'])

    def test_generation_change_masks_sequence(self):
        window, rows, cache, associations = fixture()
        cache['b'] = copy.deepcopy(cache['a'])
        associations['b'] = copy.deepcopy(associations['a'])
        associations['b']['rows'][0]['actor_track'] = 'g1:T0'
        rows[-1]['pose_reference'] = 'b'
        vector, quality = pose_vector(window, rows, cache, associations)
        self.assertFalse(vector.any())
        self.assertTrue(quality['generation_reset'])

    def test_detection_order_is_applied(self):
        window, rows, cache, associations = fixture()
        a, _ = pose_vector(window, rows, cache, associations)
        associations['a']['detection_order'] = [1, 0]
        b, _ = pose_vector(window, rows, cache, associations)
        self.assertNotEqual(a[0], b[0])
        self.assertAlmostEqual(float(a[0]), float(b[51]))

    def test_unobserved_joint_has_no_value_or_fraction(self):
        window, rows, cache, associations = fixture()
        cache['a']['people'][0]['scores'][15] = .1
        vector, _ = pose_vector(window, rows, cache, associations)
        np.testing.assert_array_equal(vector[45:48], 0)
        self.assertEqual(vector[102 + 15], 0)

    def test_no_source_mutation(self):
        inputs = fixture()
        original = copy.deepcopy(inputs)
        pose_vector(*inputs)
        self.assertEqual(inputs, original)

    def test_positive_negative_on_different_splits_not_enough(self):
        rows = [dict(clip=s, split=s, connected_groups=[s], training_permission_verified=True,
                     usage_reference='fixture', event_reference_approved=True) for s in ('train', 'validation')]
        total = {e: dict(positive=1, negative=1) for e in EVENTS}
        split = {'train': {e: dict(positive=1, negative=0) for e in EVENTS},
                 'validation': {e: dict(positive=0, negative=1) for e in EVENTS}}
        self.assertFalse(blockers(rows, total, split)['ready'])


if __name__ == '__main__':
    unittest.main()
