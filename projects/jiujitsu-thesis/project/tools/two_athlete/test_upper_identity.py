import copy
import importlib.util
import unittest

import numpy as np

import upper_identity as upper
import torso_temporal as temporal

requires_scipy = unittest.skipUnless(importlib.util.find_spec('scipy'), 'Use .venv-maskpose for assignment tests')


def fixture():
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[:, :150] = [0, 0, 255]
    frame[:, 150:] = [255, 0, 0]
    candidates, states, banks = [], [], []
    for row, x in enumerate((70, 230)):
        anchors = {'1': [x, 50], '2': [x-20, 50], '5': [x+20, 50], '0': [x, 20]}
        xy, ids = [None]*18, [-1]*18
        for j, p in anchors.items():
            xy[int(j)], ids[int(j)] = p, row*100+int(j)
        candidates.append(dict(xy_openpose18=xy, joint_ids=ids, shared_keypoint=False,
                               audit=dict(edges={'0': {'supported': True}, '1': {'supported': True}},
                                          legs={s: {'torso_and_chain_supported': False} for s in ('left', 'right')})))
        masks = upper.patch_masks(anchors, frame.shape, 10.)
        bank = {j: temporal.descriptor(frame, m) for j, m in masks.items()}
        banks.append(bank)
        states.append(dict(target='AB'[row], upper=[xy[j] for j in (1, 2, 5)], anchor_memory=copy.deepcopy(anchors),
                           anchor_age={j: 0 for j in anchors}, observed_upper=anchors, scale=100., radius=10.,
                           points=[], missed=0, flow_valid=True, seed_only=True, reference=bank['1'],
                           supported_legs=[], identity_verified=False, measurement_eligible=False, candidate_index=None))
    return frame, candidates, states, banks


class UpperIdentityTests(unittest.TestCase):
    def test_patches_disjoint(self):
        masks = upper.patch_masks({'1': [30, 30], '2': [32, 30]}, (80, 80, 3), 12)
        self.assertLessEqual(sum(m > 0 for m in masks.values()).max(), 1)
        self.assertTrue(all(np.count_nonzero(m) >= 48 for m in masks.values()))

    def test_bad_patch_geometry(self):
        for xy in ([float('nan'), 30], [-1, 30], [90, 30]):
            with self.assertRaises(ValueError):
                upper.patch_masks({'1': xy}, (80, 80, 3), 10)

    def test_missing_hips_do_not_remove_upper_anchors(self):
        frame, candidates, _, _ = fixture()
        self.assertEqual(len(upper.unique_anchors(candidates, frame.shape)[0]), 4)
        self.assertFalse(temporal.torso_mask(candidates[0]['xy_openpose18'], frame.shape).any())

    def test_shared_anchor_removed_not_whole_body(self):
        frame, candidates, _, _ = fixture()
        fragment = copy.deepcopy(candidates[0])
        fragment['joint_ids'] = [-1]*18
        fragment['joint_ids'][5] = candidates[0]['joint_ids'][5]
        candidates.append(fragment)
        anchors = upper.unique_anchors(candidates, frame.shape)
        self.assertNotIn('5', anchors[0])
        self.assertEqual(set(anchors[0]), {'0', '1', '2'})

    def test_lower_only_overlap_does_not_remove_upper(self):
        frame, candidates, _, _ = fixture()
        for c in candidates:
            c['joint_ids'][10] = 999
            c['shared_keypoint'] = True
        self.assertEqual([len(x) for x in upper.unique_anchors(candidates, frame.shape)], [4, 4])

    def test_head_only_not_enough(self):
        _, candidates, _, _ = fixture()
        self.assertFalse(upper.has_upper_edge(candidates[0], ['0', '2', '5']))
        self.assertTrue(upper.has_upper_edge(candidates[0], ['1', '2']))

    def test_weak_paf_rejected(self):
        frame, candidates, states, banks = fixture()
        candidates[0]['audit']['edges'] = {}
        anchors = upper.unique_anchors(candidates, frame.shape)
        matrix, info = upper.costs(states, candidates, anchors, frame, banks, 'upper_motion')
        self.assertTrue(np.isinf(matrix[0, 0]))
        self.assertEqual(info[0][0]['reason'], 'no_unshared_neck_shoulder_edge')

    def test_hipless_appearance_can_match(self):
        frame, candidates, states, banks = fixture()
        anchors = upper.unique_anchors(candidates, frame.shape)
        matrix, _ = upper.costs(states, candidates, anchors, frame, banks, 'upper_appearance')
        self.assertAlmostEqual(matrix[0, 0], 0)
        self.assertAlmostEqual(matrix[1, 1], 0)

    def test_missing_rival_reference_abstains(self):
        frame, candidates, states, banks = fixture()
        banks[1] = {}
        matrix, _ = upper.costs(states, candidates, upper.unique_anchors(candidates, frame.shape), frame, banks, 'upper_appearance')
        self.assertTrue(np.isinf(matrix).all())

    def test_same_appearance_ambiguous(self):
        frame, candidates, states, banks = fixture()
        banks[1] = copy.deepcopy(banks[0])
        matrix, _ = upper.costs(states, candidates, upper.unique_anchors(candidates, frame.shape), frame, banks, 'upper_appearance')
        self.assertTrue(np.isinf(matrix).all())

    def test_expired_identity_not_reconnected(self):
        frame, candidates, states, banks = fixture()
        for s in states:
            s['missed'] = 4
        matrix, _ = upper.costs(states, candidates, upper.unique_anchors(candidates, frame.shape), frame, banks, 'upper_motion')
        self.assertTrue(np.isinf(matrix).all())

    def test_stale_anchors_not_used_for_association(self):
        frame, candidates, states, banks = fixture()
        for s in states:
            s['anchor_age'] = {j: 4 for j in s['anchor_memory']}
        matrix, _ = upper.costs(states, candidates, upper.unique_anchors(candidates, frame.shape), frame, banks, 'upper_motion')
        self.assertTrue(np.isinf(matrix).all())

    def test_shared_group_never_attaches_lower_chain(self):
        _, candidates, _, _ = fixture()
        candidates[0]['shared_keypoint'] = True
        candidates[0]['audit']['legs']['right']['torso_and_chain_supported'] = True
        self.assertEqual(upper.lower_candidates(candidates[0]), ({}, 'shared_group_lower_withheld'))

    def test_lower_missing_endpoint_rejected(self):
        _, candidates, _, _ = fixture()
        candidates[0]['audit']['legs']['right']['torso_and_chain_supported'] = True
        with self.assertRaises(ValueError):
            upper.lower_candidates(candidates[0])

    def test_lower_coordinates_remain_unverified(self):
        _, candidates, _, _ = fixture()
        c = candidates[0]
        c['audit']['legs']['right']['torso_and_chain_supported'] = True
        for j in (8, 9, 10):
            c['xy_openpose18'][j] = [50, 10*j]
        lower, status = upper.lower_candidates(c)
        self.assertEqual(status, 'unverified_chain_candidates')
        self.assertFalse(lower['right']['measurement_eligible'])
        lower['right']['xy'][0][0] = -1
        self.assertEqual(c['xy_openpose18'][8][0], 50)

    @requires_scipy
    def test_partial_upper_observation_is_not_completed_output(self):
        frame, candidates, states, banks = fixture()
        candidates[0]['xy_openpose18'][5] = None
        candidates[0]['joint_ids'][5] = -1
        before, frozen = copy.deepcopy(states), copy.deepcopy(banks)
        result, _ = upper.advance(frame, frame, states, candidates, banks, 'upper_appearance', .1)
        self.assertEqual(result[0]['candidate_index'], 0)
        self.assertNotIn('5', result[0]['observed_upper'])
        self.assertEqual(result[0]['anchor_age']['5'], 1)
        self.assertEqual(result[0]['lower_body_candidates'], {})
        self.assertFalse(result[0]['measurement_eligible'])
        self.assertEqual(states, before)
        self.assertEqual(banks, frozen)

    @requires_scipy
    def test_no_detection_never_renders_memory_as_observation(self):
        frame, _, states, banks = fixture()
        result, _ = upper.advance(frame, frame, states, [], banks, 'upper_motion', .1)
        self.assertTrue(all(s['observed_upper'] == {} and s['lower_body_candidates'] == {} for s in result))

    @requires_scipy
    def test_shared_lower_only_allows_identity_but_not_lower(self):
        frame, candidates, states, banks = fixture()
        for c in candidates:
            c['shared_keypoint'] = True
            c['joint_ids'][10] = 999
        result, _ = upper.advance(frame, frame, states, candidates, banks, 'upper_appearance', .1)
        self.assertEqual([s['candidate_index'] for s in result], [0, 1])
        self.assertTrue(all(s['lower_body_candidates'] == {} for s in result))


if __name__ == '__main__':
    unittest.main()
