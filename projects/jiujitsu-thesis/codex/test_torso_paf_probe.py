import tempfile
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from torso_paf_probe import (COCO_TO_OPEN, affinity, assign_upper, chain_audit, coco_pose,
                             shared_candidate_ids, to_image, to_map, upper_costs, verify)

requires_scipy = unittest.skipUnless(importlib.util.find_spec('scipy'),
                                    'Run assignment tests in .venv-maskpose (SciPy runtime)')

class TorsoPafTests(unittest.TestCase):
    def test_mapping_is_unique_and_lower_body_correct(self):
        self.assertEqual(len(set(COCO_TO_OPEN.values())), 17)
        self.assertEqual([COCO_TO_OPEN[i] for i in range(11, 17)], [11, 8, 12, 9, 13, 10])

    def test_neck_requires_both_shoulders(self):
        xy = np.full((23, 2), 10.)
        s = np.ones(23)
        self.assertEqual(coco_pose(xy, s, 100, 100)[1], [10., 10.])
        s[5] = 0
        self.assertIsNone(coco_pose(xy, s, 100, 100)[1])

    def test_offscreen_and_nonfinite_missing(self):
        xy = np.full((23, 2), 10.)
        xy[15] = [100, 10]
        xy[16] = [np.nan, 4]
        points = coco_pose(xy, np.ones(23), 100, 100)
        self.assertIsNone(points[13])
        self.assertIsNone(points[10])

    def test_coordinate_roundtrip(self):
        for p in ([23., 47.], [403.3, 607.9]):
            q = to_map(p, .52, [10, 14, 10, 14], [15, 20])
            np.testing.assert_allclose(to_image(q, .52, [10, 14, 10, 14], [15, 20]), p)

    def test_directional_not_nearest_connection(self):
        f = np.zeros((20, 20, 2))
        f[:, :, 0] = 1
        self.assertTrue(affinity(f, [1, 2], [15, 2])['supported'])
        self.assertFalse(affinity(f, [15, 2], [1, 2])['supported'])
        self.assertFalse(affinity(f, [1, 2], [1, 3])['supported'])

    def test_missing_outside_and_degenerate(self):
        f = np.zeros((20, 20, 2))
        for a, b in ((None, [1, 2]), ([-1, 2], [5, 2]), ([1, 1], [1, 1])):
            self.assertFalse(affinity(f, a, b)['supported'])

    def test_nonfinite_field_rejected(self):
        with self.assertRaises(ValueError):
            affinity(np.full((20, 20, 2), np.nan), [1, 2], [15, 2])

    def test_leg_without_torso_not_approved(self):
        p = [None]*18
        p[1], p[8], p[9], p[10] = [1, 2], [5, 2], [10, 2], [15, 2]
        f = np.zeros((20, 20, 38))
        f[:, :, [0, 2, 4]] = 1
        a = chain_audit(p, f)
        self.assertTrue(a['legs']['right']['chain_supported'])
        self.assertFalse(a['legs']['right']['torso_and_chain_supported'])

    @requires_scipy
    def test_unique_assignment(self):
        a = assign_upper([[.01, .4], [.5, .02]])
        self.assertEqual([r['candidate_index'] for r in a], [0, 1])
        self.assertTrue(all(not r['identity_verified'] for r in a))

    @requires_scipy
    def test_ambiguous_competing_athletes_abstain(self):
        a = assign_upper([[.01], [.02]])
        self.assertTrue(all(r['candidate_index'] is None for r in a))

    @requires_scipy
    def test_ambiguous_candidates_abstain(self):
        a = assign_upper([[.01, .02], [.8, .7]])
        self.assertTrue(all(r['candidate_index'] is None for r in a))

    @requires_scipy
    def test_missing_and_far_do_not_force_two(self):
        for c in (np.empty((2, 0)), np.full((2, 3), np.inf), [[.5], [.4]]):
            self.assertTrue(all(r['candidate_index'] is None for r in assign_upper(c)))

    @requires_scipy
    def test_bad_cost_rejected(self):
        for c in ([[np.nan], [0]], [[-.1], [0]], [[.1]]):
            with self.assertRaises(ValueError):
                assign_upper(c)

    def test_upper_assignment_ignores_lower_body(self):
        p = [[float(i), float(i)] for i in range(18)]
        q = [x[:] for x in p]
        for j in (8, 9, 10, 11, 12, 13):
            q[j] = [1000., 1000.]
        cost = upper_costs([p, p], [q], [[0, 0, 100, 100]]*2)
        np.testing.assert_array_equal(cost, 0)

    def test_shared_joint_conflict(self):
        a, b = np.full(20, -1.), np.full(20, -1.)
        a[1], b[1] = 4, 4
        self.assertEqual(shared_candidate_ids([a, b]), [True, True])
        b[1] = 5
        self.assertEqual(shared_candidate_ids([a, b]), [False, False])

    def test_completion_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            with self.assertRaises(ValueError):
                verify(p, dict(files={}, completed=[0], status='complete'))
            with self.assertRaises(ValueError):
                verify(p, dict(files={}, completed=[0, 0], status='in_progress'))
            with self.assertRaises(ValueError):
                verify(p, dict(files={'../bad': 'sha'}, completed=[], status='in_progress'))


if __name__ == '__main__':
    unittest.main()
