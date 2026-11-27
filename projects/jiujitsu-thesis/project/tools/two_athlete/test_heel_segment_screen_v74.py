import copy
import unittest

from heel_segment_screen_v74 import times, validate


def row():
    return dict(video_id='case',duration_s=80,candidate_windows_s=[[50,60]],
        expert_verified=False,used_for_training=False,joint_GT=False,continuity_verified=False,
        tap_time_s=None,release_time_s=None)


class ScreeningTests(unittest.TestCase):
    def test_twelve_interior_times(self):
        values = times(80)
        self.assertEqual(len(values),12)
        self.assertEqual(values,sorted(set(values)))
        self.assertTrue(all(0<t<80 for t in values))

    def test_invalid_durations(self):
        for duration in (False,True,0,-1,float('nan'),float('inf'),'80'):
            with self.subTest(duration=duration), self.assertRaises(ValueError): times(duration)

    def test_valid_screening_without_mutation(self):
        rows = [row()]; original = copy.deepcopy(rows)
        self.assertTrue(validate(rows)); self.assertEqual(rows,original)

    def test_empty_windows_are_allowed(self):
        r=row(); r['candidate_windows_s']=[]
        self.assertTrue(validate([r]))

    def test_duplicate_source_rejected(self):
        with self.assertRaises(ValueError): validate([row(),row()])

    def test_reversed_window_rejected(self):
        r=row(); r['candidate_windows_s']=[[60,50]]
        with self.assertRaises(ValueError): validate([r])

    def test_out_of_bounds_rejected(self):
        for window in ([-1,10],[1,81],[10,10]):
            r=row(); r['candidate_windows_s']=[window]
            with self.subTest(window=window),self.assertRaises(ValueError): validate([r])

    def test_non_finite_window_rejected(self):
        for window in ([1,float('nan')],[1,float('inf')],[True,10]):
            r=row(); r['candidate_windows_s']=[window]
            with self.subTest(window=window),self.assertRaises(ValueError): validate([r])

    def test_no_automatic_truth_or_training(self):
        for key in ('expert_verified','used_for_training','joint_GT','continuity_verified'):
            r=row(); r[key]=True
            with self.subTest(key=key),self.assertRaises(ValueError): validate([r])

    def test_no_tap_or_release_measurement(self):
        for key in ('tap_time_s','release_time_s'):
            r=row(); r[key]=55
            with self.subTest(key=key),self.assertRaises(ValueError): validate([r])


if __name__=='__main__': unittest.main()
