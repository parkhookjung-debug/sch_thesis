import copy
import unittest

import numpy as np

from upper_hypothesis_groups import group_candidates
from upper_sequence_tracker import UpperTracker, conservative_assignment


def person(x=100.):
    xy = [[x, 100.] for _ in range(17)]
    xy[0], xy[5], xy[6] = [x+10, 80.], [x, 100.], [x+40, 100.]
    for j in range(11, 17):
        xy[j] = [x+10, 120.+j*3]
    return dict(xy=xy, scores=[.9]*17)


def groups(*people):
    return group_candidates(list(people), 640, 360)['groups']


class TrackerTests(unittest.TestCase):
    def test_unique_assignment(self):
        self.assertEqual([(r, c) for r, c, _ in conservative_assignment([[.1, .9], [.8, .2]])], [(0, 0), (1, 1)])

    def test_row_tie_withheld(self):
        self.assertEqual(conservative_assignment([[.1, .1]]), [])

    def test_column_tie_withheld(self):
        self.assertEqual(conservative_assignment([[.1], [.1]]), [])

    def test_unmatched_cost_gate(self):
        self.assertEqual(conservative_assignment([[1.1]]), [])

    def test_empty_matrix(self):
        self.assertEqual(conservative_assignment(np.empty((0, 3))), [])
        self.assertEqual(conservative_assignment(np.empty((2, 0))), [])

    def test_invalid_matrix(self):
        for c in ([[float('nan')]], [[-1]], [1, 2]):
            with self.assertRaises(ValueError):
                conservative_assignment(c)

    def test_two_people_confirm_without_promoting_identity(self):
        tr = UpperTracker()
        for i in range(3):
            result = tr.step(groups(person(), person(300)), 640, 360, i*.1)
        self.assertEqual([r['state'] for r in result['rows']], ['continued']*2)
        self.assertEqual([r['track_id'] for r in result['rows']], [1, 2])
        self.assertIsNone(result['selected_athlete_pair'])
        self.assertTrue(all(not r['identity_verified'] for r in result['rows']))
        self.assertTrue(all(not j['measurement_eligible'] for r in result['rows'] for j in r['lower']))

    def test_reordering_preserves_ids(self):
        tr = UpperTracker()
        tr.step(groups(person(), person(300)), 640, 360, 0.)
        r = tr.step(groups(person(300), person()), 640, 360, .1)
        self.assertEqual([x['track_id'] for x in r['rows']], [2, 1])

    def test_scene_cut_never_reuses_ids(self):
        tr = UpperTracker()
        tr.step(groups(person()), 640, 360, 0., 0)
        r = tr.step(groups(person()), 640, 360, .1, 1)
        self.assertTrue(r['shot_reset'])
        self.assertEqual(r['rows'][0]['track_id'], 2)

    def test_expiration_does_not_reidentify(self):
        tr = UpperTracker()
        tr.step(groups(person()), 640, 360, 0.)
        r = tr.step(groups(person()), 640, 360, .5)
        self.assertEqual(r['expired_ids'], [1])
        self.assertEqual(r['rows'][0]['track_id'], 2)

    def test_missed_frame_requires_reconfirmation(self):
        tr = UpperTracker()
        for i in range(3):
            tr.step(groups(person()), 640, 360, i*.1)
        self.assertEqual(tr.step([], 640, 360, .3)['rows'], [])
        r = tr.step(groups(person()), 640, 360, .4)['rows'][0]
        self.assertEqual(r['track_id'], 1)
        self.assertEqual(r['state'], 'tentative')

    def test_missing_shoulders_cannot_create_track(self):
        p = person()
        p['scores'][5] = .1
        r = UpperTracker().step(groups(p), 640, 360, 0.)['rows'][0]
        self.assertIsNone(r['track_id'])
        self.assertEqual(r['state'], 'upper_unavailable')

    def test_ambiguous_candidates_do_not_spawn_recycled_ids(self):
        tr = UpperTracker()
        tr.step(groups(person()), 640, 360, 0.)
        duplicate = groups(person())[0]
        r = tr.step([duplicate, copy.deepcopy(duplicate)], 640, 360, .1)
        self.assertEqual([x['state'] for x in r['rows']], ['ambiguous_withheld']*2)
        self.assertEqual(tr.next_id, 2)

    def test_lower_conflict_is_withheld(self):
        tr = UpperTracker()
        a, b = person(), person()
        b['xy'][15][0] += 30
        for i in range(3):
            r = tr.step(groups(a, b), 640, 360, i*.1)
        lower = r['rows'][0]['lower'][4]
        self.assertEqual(lower['status'], 'within_frame_conflict')
        self.assertIsNone(lower['xy'])

    def test_lower_outlier_is_not_smoothed(self):
        tr = UpperTracker()
        for i in range(3):
            tr.step(groups(person()), 640, 360, i*.1)
        p = person()
        p['xy'][15][0] += 80
        r = tr.step(groups(p), 640, 360, .3)['rows'][0]['lower'][4]
        self.assertEqual(r['status'], 'temporal_motion_outlier')
        self.assertIsNone(r['xy'])

    def test_continuous_points_equal_source(self):
        tr, p = UpperTracker(), person()
        for i in range(3):
            r = tr.step(groups(p), 640, 360, i*.1)
        for item in r['rows'][0]['lower']:
            self.assertEqual(item['xy'], p['xy'][item['joint']])

    def test_three_people_not_forced_to_two(self):
        tr = UpperTracker()
        for i in range(3):
            r = tr.step(groups(person(), person(300), person(500)), 640, 360, i*.1)
        self.assertEqual(len(r['rows']), 3)
        self.assertIsNone(r['selected_athlete_pair'])

    def test_pts_validation(self):
        tr = UpperTracker()
        tr.step([], 640, 360, 1.)
        for pts in (1., .5, float('nan')):
            with self.assertRaises(ValueError):
                tr.step([], 640, 360, pts)


if __name__ == '__main__':
    unittest.main()
