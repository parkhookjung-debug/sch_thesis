import copy
import unittest

from landmark_review import blank_landmark_frame, validate_review


class LandmarkReviewTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"source_sha256": "test", "images": [
            {"source_frame_index": 30, "decoded_pts_s": 1.001, "width": 1280, "height": 720}]}
        self.review = {"source_sha256": "test", "not_ground_truth": True, "reviewer_id": None,
                       "frames": [blank_landmark_frame(self.manifest["images"][0])]}

    def point(self):
        return self.review["frames"][0]["athletes"][0]["keypoints"]["left_knee"]

    def test_blank_has_24_unreviewed_and_no_ground_truth(self):
        result = validate_review(self.review, self.manifest)
        self.assertEqual(result["unreviewed_landmarks"], 24)
        self.assertFalse(result["ground_truth_approved"])

    def test_visible_requires_known_owner(self):
        self.point().update(visibility="visible", xy=[10, 20])
        with self.assertRaises(ValueError):
            validate_review(self.review, self.manifest)
        self.review["frames"][0]["athletes"][0]["identity_visibility"] = "identifiable"
        self.assertEqual(validate_review(self.review, self.manifest)["visible_landmarks"], 1)

    def test_no_hidden_guesses(self):
        for state in ("occluded", "uncertain", "out_of_frame", "unreviewed"):
            self.point().update(visibility=state, xy=[10, 20])
            with self.subTest(state=state), self.assertRaises(ValueError):
                validate_review(self.review, self.manifest)

    def test_coordinate_boundaries_nonfinite_and_boolean(self):
        self.review["frames"][0]["athletes"][0]["identity_visibility"] = "identifiable"
        for xy in ([1280, 10], [10, 720], [-1, 10], [float("nan"), 10], [True, 10]):
            self.point().update(visibility="visible", xy=xy)
            with self.subTest(xy=xy), self.assertRaises(ValueError):
                validate_review(self.review, self.manifest)

    def test_completed_uncertain_is_allowed_but_unreviewed_is_not(self):
        frame = self.review["frames"][0]
        frame.update(review_status="complete", shot_or_replay_transition=False)
        self.review["reviewer_id"] = "reviewer-test"
        with self.assertRaises(ValueError):
            validate_review(self.review, self.manifest)
        for athlete in frame["athletes"]:
            athlete["identity_visibility"] = "uncertain"
            for point in athlete["keypoints"].values():
                point["visibility"] = "uncertain"
        self.assertEqual(validate_review(self.review, self.manifest)["complete_frames"], 1)

    def test_missing_toe_and_wrong_source_rejected(self):
        for mutation in ("toe", "source", "pts", "approval"):
            review = copy.deepcopy(self.review)
            if mutation == "toe":
                del review["frames"][0]["athletes"][0]["keypoints"]["left_small_toe"]
            elif mutation == "source":
                review["source_sha256"] = "another"
            elif mutation == "pts":
                review["frames"][0]["decoded_pts_s"] = 1.0
            else:
                review["not_ground_truth"] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_review(review, self.manifest)


if __name__ == "__main__":
    unittest.main()
