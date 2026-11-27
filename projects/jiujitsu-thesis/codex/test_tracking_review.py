import unittest
from tracking_review import blank_frame, check_records, flag_intervals


def record(index, flags=()):
    return {"source_frame_index": index, "decoded_pts_s": index / 30,
            "athletes": [{"athlete_id": "A", "review_flags": list(flags)},
                         {"athlete_id": "B", "review_flags": []}]}


class ReviewTests(unittest.TestCase):
    def test_flags_close_and_reopen(self):
        result = flag_intervals([record(0, ["x"]), record(1, ["x"]), record(2), record(3, ["x"])])
        self.assertEqual([(r["start_frame"], r["end_frame_inclusive"], r["frame_count"])
                          for r in result], [(0, 1, 2), (3, 3, 1)])
        self.assertTrue(all(r["human_verification"] == "pending" for r in result))

    def test_overlapping_and_unknown_flags_preserved(self):
        result = flag_intervals([record(0, ["new_flag", "x"]), record(1, ["x"])])
        self.assertEqual({r["machine_flag"]: r["frame_count"] for r in result},
                         {"new_flag": 1, "x": 2})

    def test_no_flags(self):
        self.assertEqual(flag_intervals([record(0)]), [])

    def test_noncontiguous_rejected(self):
        with self.assertRaises(ValueError):
            check_records([record(0), record(2)])

    def test_invalid_pts_rejected(self):
        for pts in (0, float("nan"), float("inf")):
            second = record(1)
            second["decoded_pts_s"] = pts
            with self.assertRaises(ValueError):
                check_records([record(0), second])

    def test_blank_not_prediction(self):
        blank = blank_frame(record(180))
        self.assertEqual(blank["review_status"], "pending")
        for athlete in blank["athletes"]:
            self.assertIsNone(athlete["visible_mask_path"])
            for point in athlete["keypoints"].values():
                self.assertEqual(point, {"xy": None, "visibility": "unreviewed"})
        blank["athletes"][0]["keypoints"]["left_knee"]["xy"] = [1, 2]
        self.assertIsNone(blank["athletes"][1]["keypoints"]["left_knee"]["xy"])


if __name__ == "__main__":
    unittest.main()
