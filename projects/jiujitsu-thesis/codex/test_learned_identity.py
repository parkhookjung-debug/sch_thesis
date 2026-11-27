import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

import learned_identity as learned
import upper_identity as upper
from test_upper_identity import fixture
from recovery_probe import atomic_json


def setup():
    frame, candidates, states, _ = fixture()
    banks = [np.eye(512)[i].tolist() for i in range(2)]
    features = [dict(embedding=x) for x in banks]
    for s in states:
        s.update(last_observed_s=0., last_observed_upper=copy.deepcopy(s['observed_upper']))
    anchors = upper.unique_anchors(candidates, frame.shape)
    return candidates, states, anchors, features, banks


class LearnedTests(unittest.TestCase):
    def test_cosine(self):
        a, b = np.eye(512)[:2]
        self.assertAlmostEqual(learned.distance(a, a), 0.)
        self.assertAlmostEqual(learned.distance(a, b), 1.)

    def test_invalid_feature(self):
        for x in ([1.], [0.]*512, [float('nan')]*512):
            with self.assertRaises(ValueError):
                learned.normalized(x)

    def test_crop_clipped(self):
        box = learned.crop_box({'1': [10, 10], '2': [30, 15]}, (100, 80, 3), 100)
        self.assertEqual(box, [0, 0, 56, 41])

    def test_crop_missing_or_invalid(self):
        for anchors in ({}, {'1': [1, 1]}, {'1': [-1, 2], '2': [50, 50]}, {'1': [1, 1], '2': [float('inf'), 50]}):
            self.assertIsNone(learned.crop_box(anchors, (100, 100, 3), 100))

    def test_local(self):
        c, s, a, f, b = setup()
        matrix, info = learned.association(s, c, a, f, b, .1, False)
        self.assertEqual(matrix[0, 0], 0)
        self.assertTrue(np.isinf(matrix[0, 1]))
        self.assertEqual(info[0][0]['reason'], 'eligible_local')

    def test_ambiguous_identity_withheld(self):
        c, s, a, f, b = setup()
        b[1] = b[0]
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .1, True)[0]).all())

    def test_no_feature_withheld(self):
        c, s, a, f, b = setup()
        f[0]['embedding'] = None
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .1, True)[0][:, 0]).all())

    def test_no_paf_withheld(self):
        c, s, a, f, b = setup()
        c[0]['audit']['edges'] = {}
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .1, True)[0][:, 0]).all())

    def test_expired_no_local(self):
        c, s, a, f, b = setup()
        for v in s:
            v['missed'] = 4
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .5, False)[0]).all())

    def test_recovery_requires_two_observations(self):
        c, s, a, f, b = setup()
        for v in s:
            v.update(missed=4, flow_valid=False)
        first, _ = learned.association(s, c, a, f, b, .5, True)
        second, info = learned.association(s, c, a, f, b, .6, True)
        self.assertTrue(np.isinf(first).all())
        self.assertEqual(second[0, 0], 0)
        self.assertEqual(info[0][0]['reason'], 'eligible_recovery')

    def test_recovery_deadline(self):
        c, s, a, f, b = setup()
        for v in s:
            v.update(missed=4, flow_valid=False)
        learned.association(s, c, a, f, b, .9, True)
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, 1.01, True)[0]).all())

    def test_pending_expires(self):
        c, s, a, f, b = setup()
        for v in s:
            v.update(missed=4, flow_valid=False)
        learned.association(s, c, a, f, b, .3, True)
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .6, True)[0]).all())

    def test_missing_observation_clears_pending(self):
        c, s, a, f, b = setup()
        for v in s:
            v.update(missed=4, flow_valid=False)
        learned.association(s, c, a, f, b, .3, True)
        learned.association(s, [], [], [], b, .4, True)
        self.assertNotIn('reid_pending', s[0])
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .5, True)[0]).all())

    def test_far_recovery_forbidden(self):
        c, s, a, f, b = setup()
        for v in s:
            v.update(missed=4, flow_valid=False)
            v['last_observed_upper'] = {k: [900, 900] for k in v['anchor_memory']}
        self.assertTrue(np.isinf(learned.association(s, c, a, f, b, .5, True)[0]).all())
        self.assertNotIn('reid_pending', s[0])

    def test_shared_lower_still_withheld(self):
        c, _, _, _, _ = setup()
        c[0]['shared_keypoint'] = True
        self.assertEqual(upper.lower_candidates(c[0])[0], {})

    def test_selective_preserves_local_motion(self):
        c, s, a, f, b = setup()
        local = upper.costs(s, c, a, None, None, 'upper_motion')
        b[1] = b[0]
        matrix, info = learned.association(s, c, a, f, b, .1, True, local)
        np.testing.assert_array_equal(matrix, local[0])
        self.assertEqual(info, local[1])

    def test_feature_count_mismatch_rejected(self):
        c, s, a, f, b = setup()
        with self.assertRaises(ValueError):
            learned.association(s, c, a, [], b, .1, True)

    def test_resume_changed_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            atomic_json(out/'progress.json', dict(provenance={'a': 1}))
            with self.assertRaises(ValueError):
                learned.start(out, {'a': 2})


if __name__ == '__main__':
    unittest.main()
