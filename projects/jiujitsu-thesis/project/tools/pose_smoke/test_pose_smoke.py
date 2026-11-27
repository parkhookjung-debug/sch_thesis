import unittest
from pose_smoke import accepted, validate_pts


class SmokeHelpersTest(unittest.TestCase):
    def test_gate(self):
        point = dict(x=0.5, y=0.5, visibility=0.9, presence=0.9)
        self.assertTrue(accepted(point))
        for change in (dict(x=-0.1), dict(y=1.1), dict(visibility=0.49),
                       dict(presence=None), dict(x=float("nan"))):
            self.assertFalse(accepted(point | change))

    def test_pts(self):
        self.assertEqual(validate_pts([dict(best_effort_timestamp_time="0.0"),
                                       dict(best_effort_timestamp_time="0.04")]), [0.0, 0.04])
        for times in ([], [0, 0], [1, 0], [float("nan")]):
            with self.assertRaises(ValueError):
                validate_pts([dict(best_effort_timestamp_time=t) for t in times])


if __name__ == "__main__":
    unittest.main()
