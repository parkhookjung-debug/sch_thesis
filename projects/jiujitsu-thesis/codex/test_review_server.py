import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

from landmark_review import blank_landmark_frame

spec = importlib.util.spec_from_file_location("review_server", Path(__file__).with_name("review_app") / "review_server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class ReviewServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.packet = self.root / "packet"
        (self.packet / "frames").mkdir(parents=True)
        image = self.packet / "frames/00000.png"
        image.write_bytes(b"test-image-hash-only")
        row = {"source_frame_index": 0, "decoded_pts_s": 0., "width": 1280, "height": 720, "sha256": server.sha(image)}
        manifest = {"source_sha256": "test", "images": [row]}
        review = {"source_sha256": "test", "not_ground_truth": True, "reviewer_id": None,
                  "frames": [blank_landmark_frame(row)]}
        (self.packet / "manifest.json").write_bytes(server.encoded(manifest))
        for i in (1, 2):
            (self.packet / f"reviewer_{i}.json").write_bytes(server.encoded(review))
        self.original = server.sha(self.packet / "reviewer_1.json")
        self.store = server.ReviewStore(self.packet, self.root / "work")

    def tearDown(self):
        self.temp.cleanup()

    def test_independent_working_copies_and_immutable_seed(self):
        first = self.store.load("1")
        review = copy.deepcopy(first["review"])
        review["reviewer_id"] = "test-reviewer"
        saved = self.store.save("1", review, first["revision"])
        self.assertNotEqual(saved["revision"], first["revision"])
        self.assertIsNone(self.store.load("2")["review"]["reviewer_id"])
        self.assertEqual(server.sha(self.packet / "reviewer_1.json"), self.original)
        self.assertTrue((self.root / "work/reviewer_1/revisions" / f"{first['revision']}.json").exists())

    def test_conflicting_save_refused(self):
        first = self.store.load("1")
        review = copy.deepcopy(first["review"])
        review["reviewer_id"] = "new"
        self.store.save("1", review, first["revision"])
        with self.assertRaises(server.Conflict):
            self.store.save("1", first["review"], first["revision"])

    def test_invalid_hidden_coordinate_never_saved(self):
        first = self.store.load("1")
        review = copy.deepcopy(first["review"])
        review["frames"][0]["athletes"][0]["keypoints"]["left_knee"].update(visibility="occluded", xy=[1, 2])
        with self.assertRaises(ValueError):
            self.store.save("1", review, first["revision"])
        self.assertEqual(self.store.load("1")["revision"], first["revision"])

    def test_source_metadata_cannot_be_edited(self):
        first = self.store.load("1")
        review = copy.deepcopy(first["review"])
        review["extra"] = "not allowed"
        with self.assertRaises(ValueError):
            self.store.save("1", review, first["revision"])

    def test_identical_save_and_restart(self):
        first = self.store.load("1")
        self.assertEqual(self.store.save("1", first["review"], first["revision"])["revision"], first["revision"])
        restarted = server.ReviewStore(self.packet, self.root / "work")
        self.assertEqual(restarted.load("1")["revision"], first["revision"])

    def test_tampered_revision_and_path_rejected(self):
        first = self.store.load("1")
        path = self.root / "work/reviewer_1/revisions" / f"{first['revision']}.json"
        path.write_text("{}")
        with self.assertRaises(ValueError):
            self.store.load("1")
        with self.assertRaises(ValueError):
            self.store.directory("../other")


if __name__ == "__main__":
    unittest.main()
