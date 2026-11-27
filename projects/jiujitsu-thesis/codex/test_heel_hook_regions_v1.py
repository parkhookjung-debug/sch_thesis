import copy
import unittest
import numpy as np
from heel_hook_regions_v1 import temporal_windows, enclosing_crop, region_plan, resize_gain, FRAME


def fixture():
    people = []
    for x in (210., 300.):
        xy = np.tile([x, 170.], (17, 1))
        xy[0] = [x, 100.]
        xy[5] = [x - 10, 130.]
        xy[6] = [x + 10, 130.]
        people.append(dict(xy=xy.tolist(), scores=[.9] * 17, detector_score=.9))
    rows = [dict(pose_reference='a') for _ in range(16)]
    associations = {'a': dict(status='geometry_only_unverified', detection_order=[0, 1],
                             rows=[dict(actor_track='g0:T0')])}
    return dict(native_indices=list(range(16))), rows, {'a': dict(people=people)}, associations


class RegionTests(unittest.TestCase):
    def test_native25_windows(self):
        self.assertEqual(len(temporal_windows(np.arange(250) / 25, 10)), 28)

    def test_native30_windows(self):
        self.assertEqual(len(temporal_windows(np.arange(208) / (30000 / 1001), 208 / (30000 / 1001))), 18)

    def test_same_target_times_across_fps(self):
        a = temporal_windows(np.arange(250) / 25, 10)
        b = temporal_windows(np.arange(300) / 30, 10)
        self.assertEqual([r['targets_s'] for r in a], [r['targets_s'] for r in b])

    def test_past_rgb_only(self):
        times = np.arange(300) / 30
        for row in temporal_windows(times, 10):
            for i, t in zip(row['native_indices'], row['targets_s']):
                self.assertLessEqual(times[i], t + 1e-8)

    def test_bad_timestamps(self):
        for times in ([0, 0], [0, -1], [0, float('nan')], [1, 2]):
            with self.assertRaises(ValueError):
                temporal_windows(times, 4)

    def test_insufficient_rgb_fps(self):
        with self.assertRaises(ValueError):
            temporal_windows(np.arange(20) / 4, 5)

    def test_short_clip(self):
        self.assertEqual(temporal_windows([0, .04], .08), [])

    def test_crop_edges(self):
        for point in ([0, 0], [639, 359], [10, 340]):
            crop = enclosing_crop([point], 36)
            self.assertGreaterEqual(crop[2] - crop[0], 160)
            self.assertGreaterEqual(crop[3] - crop[1], 160)
            self.assertLessEqual(crop[0], point[0])
            self.assertGreater(crop[2], point[0])
            self.assertLessEqual(crop[1], point[1])
            self.assertGreater(crop[3], point[1])

    def test_frame_enclosure(self):
        self.assertEqual(enclosing_crop([[0, 0], [639, 359]], 24), FRAME)

    def test_invalid_points(self):
        for points in ([], [[float('nan'), 0]], [[640, 0]], [[0, -1]]):
            with self.assertRaises(ValueError):
                enclosing_crop(points, 24)

    def test_resize_gain(self):
        self.assertEqual(resize_gain(FRAME), 1)
        self.assertEqual(resize_gain([0, 0, 160, 160]), 4)

    def test_invalid_gain(self):
        with self.assertRaises(ValueError):
            resize_gain([0, 0, 0, 100])

    def test_contact_hypothesis_not_label(self):
        result = region_plan(*fixture())
        self.assertEqual(result['contact_frames'], 16)
        self.assertFalse(result['semantic_grip'])
        self.assertIsNone(result['event_label'])
        self.assertFalse(result['physical_identity_verified'])

    def test_missing_pose_fallback(self):
        w, rows, cache, assoc = fixture()
        for r in rows:
            r['pose_reference'] = None
        result = region_plan(w, rows, cache, assoc)
        self.assertEqual(result['contact_bounds'], FRAME)
        self.assertEqual(result['pair_bounds'], FRAME)

    def test_generation_change_abstains(self):
        w, rows, cache, assoc = fixture()
        cache['b'] = copy.deepcopy(cache['a'])
        assoc['b'] = copy.deepcopy(assoc['a'])
        assoc['b']['rows'][0]['actor_track'] = 'g1:T0'
        rows[-1]['pose_reference'] = 'b'
        result = region_plan(w, rows, cache, assoc)
        self.assertEqual(result['reason'], 'local_generation_changed')
        self.assertEqual(result['pair_bounds'], FRAME)

    def test_minimum_observations(self):
        w, rows, cache, assoc = fixture()
        for row in rows[7:]:
            row['pose_reference'] = None
        self.assertEqual(region_plan(w, rows, cache, assoc)['pair_status'], 'full_scene_fallback')

    def test_low_joint_confidence(self):
        w, rows, cache, assoc = fixture()
        for p in cache['a']['people']:
            for j in (9, 10):
                p['scores'][j] = .1
        self.assertEqual(region_plan(w, rows, cache, assoc)['contact_status'], 'full_scene_fallback')

    def test_no_force_two(self):
        w, rows, cache, assoc = fixture()
        assoc['a']['status'] = 'person_count_unknown'
        self.assertEqual(region_plan(w, rows, cache, assoc)['pair_frames'], 0)

    def test_no_input_mutation(self):
        inputs = fixture()
        before = copy.deepcopy(inputs)
        region_plan(*inputs)
        self.assertEqual(inputs, before)


if __name__ == '__main__':
    unittest.main()
