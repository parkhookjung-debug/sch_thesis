import copy
import json
import unittest
import numpy as np
from test_heel_event_body_v8 import pose
from heel_event_rotation_v10 import bounded_box, restore_person, match_pairs, choose_view
from wholebody_rotation_probe import rotate_box, restore_points


def pair(offset=0):
    return [pose(offset=offset), pose(offset=offset+60)]


def view(k, people):
    return dict(rotation_k=k, people=people)


class RotationTests(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(match_pairs(pair(), pair())['order'], [0, 1])

    def test_reversed_order(self):
        self.assertEqual(match_pairs(pair(), pair()[::-1])['order'], [1, 0])

    def test_same_person_twice_abstains(self):
        self.assertIsNone(match_pairs(pair(), [pose(), pose()]))

    def test_missing_hip_abstains(self):
        other = pair()
        for p in other:
            p['scores'][11] = p['scores'][12] = 0
        self.assertIsNone(match_pairs(pair(), other))

    def test_far_anchor_abstains(self):
        self.assertIsNone(match_pairs(pair(), pair(35)))

    def test_native_preserved(self):
        r = choose_view([view(0, pair()), view(1, pair(200)), view(2, pair(200))])
        self.assertEqual(r['chosen_rotation_k'], 0)
        self.assertEqual(r['status'], 'native_pair_preserved')

    def test_single_rotation_not_enough(self):
        r = choose_view([view(0, [pose()]), view(1, pair())])
        self.assertIsNone(r['chosen_rotation_k'])

    def test_two_rotations_recovery(self):
        r = choose_view([view(0, [pose()]), view(1, pair()), view(2, pair()[::-1])])
        self.assertEqual(r['status'], 'cross_view_pair_candidate')
        self.assertIn(r['chosen_rotation_k'], (1, 2))
        self.assertFalse(r['physical_pair_verified'])
        self.assertFalse(r['joint_fusion'])

    def test_incompatible_supported_pairs_abstain(self):
        r = choose_view([view(0, []), view(1, pair()), view(2, pair(12)), view(3, pair(24))])
        self.assertEqual(r['status'], 'unknown_conflicting_view_pairs')
        self.assertIsNone(r['chosen_rotation_k'])

    def test_view_order_invariant(self):
        views = [view(0, []), view(1, pair()), view(2, pair()), view(3, pair())]
        self.assertEqual(choose_view(views), choose_view(views[::-1]))

    def test_input_unchanged(self):
        views = [view(0, []), view(1, pair()), view(2, pair())]
        original = copy.deepcopy(views)
        choose_view(views)
        self.assertEqual(views, original)

    def test_selection_json_roundtrip(self):
        for views in ([view(0, pair())], [view(0, []), view(1, pair()), view(2, pair())]):
            result = choose_view(views)
            self.assertEqual(json.loads(json.dumps(result)), result)

    def test_duplicate_view_rejected(self):
        with self.assertRaises(ValueError):
            choose_view([view(0, []), view(0, pair())])

    def test_nonquarter_view_rejected(self):
        with self.assertRaises(ValueError):
            choose_view([view(0, []), view(4, pair())])

    def test_bounded_box(self):
        self.assertEqual(bounded_box([-10, 2, 660, 380], 640, 360), [0, 2, 640, 360])

    def test_invalid_box_rejected(self):
        for b in ([700, 0, 800, 20], [0, 0, float('nan'), 10], [1, 1, 0, 0]):
            with self.assertRaises(ValueError):
                bounded_box(b, 640, 360)

    def test_pixel_centers_and_edge_roundtrip(self):
        original = pose()
        original['box_xyxy'] = [40, 20, 220, 340]
        xy = np.asarray(original['xy'])
        for k in (0, 1, 2, 3):
            rw, rh = (360, 640) if k % 2 else (640, 360)
            rotated = dict(original, xy=restore_points(xy, (4-k) % 4, rw, rh).tolist(),
                           box_xyxy=rotate_box(original['box_xyxy'], k, 640, 360))
            restored = restore_person(rotated, k)
            np.testing.assert_array_equal(restored['xy'], xy)
            self.assertEqual(restored['box_xyxy'], original['box_xyxy'])
            self.assertEqual(restored['scores'], original['scores'])

    def test_outside_joint_not_clipped_into_image(self):
        p = pose()
        p['box_xyxy'] = [0, 0, 50, 50]
        p['xy'][0] = [900, 100]
        self.assertEqual(restore_person(p, 0)['xy'][0], [900, 100])


if __name__ == '__main__':
    unittest.main()
