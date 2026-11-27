import unittest
import numpy as np

from cotracker_probe import scale_points, select_queries, validate_predictions, validate_frame_count, validate_raw_visibility


class CoTrackerProbeTests(unittest.TestCase):
    def test_raw_visibility_excludes_forced_query_frame(self):
        raw = np.array([[.1,.2],[.9,.91]], dtype=np.float32)
        visible = np.array([[True,True],[False,True]])
        validate_raw_visibility(raw, visible)
        visible[1,0] = True
        with self.assertRaises(ValueError): validate_raw_visibility(raw, visible)

    def test_bounded_six_second_protocol(self):
        for count in (2, 61, 181):
            validate_frame_count(count)
        for count in (1, 182, -1, True, 61.5):
            with self.assertRaises(ValueError):
                validate_frame_count(count)

    def test_same_queries_deterministic_and_unique(self):
        seed = [{"point_id": f"{a}-{i}", "seed_athlete_id": a, "xy": [i*10, i%3*20]}
                for a in "AB" for i in range(20)]
        selected = select_queries(seed)
        self.assertEqual(selected, select_queries(seed))
        self.assertEqual(len({p["point_id"] for p in selected}), 32)
        self.assertEqual(sum(p["seed_athlete_id"] == "A" for p in selected), 16)

    def test_coordinate_roundtrip_and_corners(self):
        xy = np.array([[0,0],[1279,719],[347.4,501.7]], dtype=np.float32)
        small = scale_points(xy, (1280,720), (512,384))
        np.testing.assert_allclose(small[1], [511,383])
        np.testing.assert_allclose(scale_points(small, (512,384), (1280,720)), xy, atol=.0002)

    def test_predictions_fail_closed(self):
        xy = np.zeros((61,32,2), dtype=np.float32)
        visible = np.zeros((61,32), dtype=bool)
        validate_predictions(xy, visible, 61,32)
        with self.assertRaises(ValueError): validate_predictions(xy, visible.astype(float), 61,32)
        with self.assertRaises(ValueError): validate_predictions(xy[:2], visible, 61,32)
        xy[0,0,0] = np.nan
        with self.assertRaises(ValueError): validate_predictions(xy, visible, 61,32)


if __name__ == "__main__":
    unittest.main()
