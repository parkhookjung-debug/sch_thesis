import copy
import importlib.util
import unittest
import numpy as np

import torso_appearance as app
import torso_temporal as temporal

requires_scipy = unittest.skipUnless(importlib.util.find_spec('scipy'), 'Use .venv-maskpose for assignment tests')


def pose(x=80):
    p = [None]*18
    for j, xy in {1: [x, 30], 2: [x-25, 30], 5: [x+25, 30], 8: [x-20, 150], 11: [x+20, 150]}.items():
        p[j] = xy
    return p


def fixture(same=False):
    frame = np.full((200, 300, 3), 100, np.uint8)
    seeds = [dict(xy_openpose18=pose(x)) for x in (80, 220)]
    for j, s in enumerate(seeds):
        frame[app.union(app.regions(s['xy_openpose18'], frame.shape)) > 0] = [0, 0, 255] if j == 0 or same else [255, 0, 0]
    return frame, seeds


class AppearanceTests(unittest.TestCase):
    def test_parts_disjoint_and_six_supported(self):
        parts = app.regions(pose(), (200, 300, 3))
        self.assertTrue(all(np.count_nonzero(m) >= 48 for m in parts))
        self.assertLessEqual((parts > 0).sum(axis=0).max(), 1)

    def test_missing_degenerate_nonfinite_and_outside(self):
        for j, value in ((2, None), (8, [float('nan'), 20]), (5, [400, 30])):
            p = pose()
            p[j] = value
            self.assertFalse(app.regions(p, (200, 300, 3)).any())
        p = pose()
        p[8], p[11] = p[2], p[5]
        self.assertFalse(app.regions(p, (200, 300, 3)).any())

    def test_rotation_covariant_area(self):
        p = pose(100)
        rotated = [None if v is None else [199-v[1], v[0]] for v in p]
        a = app.regions(p, (200, 200, 3))
        b = app.regions(rotated, (200, 200, 3))
        self.assertEqual(np.count_nonzero(a), np.count_nonzero(b))

    def test_bins_match_old_descriptor(self):
        rng = np.random.default_rng(4)
        frame = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        mask = np.full((80, 80), 255, np.uint8)
        np.testing.assert_allclose(np.sqrt(app.histogram(app.color_bins(frame), mask)), temporal.descriptor(frame, mask), atol=1e-7)

    def test_no_histogram_from_fewer_than_48_pixels(self):
        self.assertIsNone(app.histogram(np.zeros((6, 6), int), np.ones((6, 6), np.uint8)))

    def test_identical_colors_not_distinctive(self):
        frame, seeds = fixture(True)
        banks, _, _ = app.build_banks(frame, seeds)
        self.assertTrue(all(not b['valid'] for b in banks))

    def test_distinct_banks_and_frozen_input(self):
        frame, seeds = fixture()
        before = frame.copy()
        banks, _, _ = app.build_banks(frame, seeds)
        self.assertTrue(all(b['valid'] and len(b['parts']) == 6 for b in banks))
        np.testing.assert_array_equal(frame, before)

    def test_overlap_removed_from_both_seeds(self):
        frame, seeds = fixture()
        banks, masks, _ = app.build_banks(frame, [seeds[0], seeds[0]])
        self.assertFalse(any(m.any() for m in masks))
        self.assertTrue(all(not b['valid'] for b in banks))

    def test_one_part_not_sufficient(self):
        d = dict(part=0, descriptor=[1.]+[0.]*191)
        self.assertEqual(app.part_distance([d], [d, d]), (None, []))

    @requires_scipy
    def test_matching_uses_distinct_parts_and_not_mutate_bank(self):
        frame, seeds = fixture()
        banks, _, _ = app.build_banks(frame, seeds)
        before = copy.deepcopy(banks)
        scores = app.score_candidates(frame, seeds, banks)
        own = scores[0]['distinct_parts'][0]
        self.assertAlmostEqual(own['distance'], 0)
        self.assertEqual(len({p['candidate_part'] for p in own['pairs']}), 2)
        self.assertEqual(len({p['seed_part'] for p in own['pairs']}), 2)
        self.assertIsNone(scores[0]['distinct_parts'][1]['distance'])
        self.assertEqual(banks, before)

    def cost_fixture(self):
        frame, candidates = fixture()
        for c in candidates:
            c['shared_keypoint'] = False
        states = [dict(missed=0, flow_valid=True, upper=temporal.upper(c['xy_openpose18']).tolist(),
                       scale=120, reference=[1.]+[0.]*191) for c in candidates]
        banks = [dict(valid=True), dict(valid=True)]
        scores = [dict(distinct_parts=[dict(distance=0.), dict(distance=None)]),
                  dict(distinct_parts=[dict(distance=None), dict(distance=0.)])]
        return states, candidates, [s['reference'] for s in states], scores, banks

    def test_expired_and_shared_candidates_not_rescued(self):
        states, candidates, descs, scores, banks = self.cost_fixture()
        states[0]['missed'] = 4
        candidates[1]['shared_keypoint'] = True
        costs, _ = app.appearance_costs(states, candidates, descs, 'distinct_parts', scores, banks)
        self.assertTrue(np.isinf(costs).all())

    def test_invalid_rival_bank_abstains(self):
        states, candidates, descs, scores, banks = self.cost_fixture()
        banks[1]['valid'] = False
        costs, info = app.appearance_costs(states, candidates, descs, 'distinct_parts', scores, banks)
        self.assertTrue(np.isinf(costs).all())
        self.assertEqual(info[0][0]['reason'], 'insufficient_seed_parts')

    def test_missing_rival_support_explicit(self):
        states, candidates, descs, scores, banks = self.cost_fixture()
        costs, info = app.appearance_costs(states, candidates, descs, 'distinct_parts', scores, banks)
        self.assertEqual(costs[0, 0], 0.)
        self.assertTrue(info[0][0]['rival_no_support'])
        self.assertIsNone(info[0][0]['rival'])

    @requires_scipy
    def test_optional_cost_hook_and_default_engine_unchanged(self):
        states, _, _, _, _ = self.cost_fixture()
        for s in states:
            s.update(points=[], candidate_index=None, supported_legs=[], seed_only=True)
        frame = np.zeros((200, 300, 3), np.uint8)
        before = copy.deepcopy(states)
        baseline, _ = temporal.advance(frame, frame, states, [], 'motion_appearance', 'flow_kalman', .1)
        called = []
        def callback(s, c, d, arm):
            called.append(arm)
            return np.empty((2, 0)), [[], []]
        result, info = temporal.advance(frame, frame, states, [], 'custom', 'flow_kalman', .1, callback)
        self.assertEqual(called, ['custom'])
        self.assertEqual(result, baseline)
        self.assertEqual(states, before)
        self.assertEqual(info, [[], []])


if __name__ == '__main__':
    unittest.main()
