import copy
import tempfile
import unittest
from pathlib import Path

from bjj_pilot.intake import add_candidate, canonical_url, reviewer_dataset
from bjj_pilot.media import resolve_ffprobe
from test_pilot import PROTOCOL, fixture, interval


class CandidateTests(unittest.TestCase):
    def test_youtube_aliases_merge(self):
        registry = {"schema_version": "1.0", "candidates": []}
        first, identity, added = add_candidate(registry, "https://youtu.be/abcdefghijk?t=30", "Title", "Official")
        first["candidates"][0]["review"]["status"] = "consider"
        second, duplicate, added_again = add_candidate(first, "https://www.youtube.com/watch?v=abcdefghijk&list=LIST", "Other", "Other")
        self.assertTrue(added)
        self.assertFalse(added_again)
        self.assertEqual(identity, duplicate)
        self.assertEqual(len(second["candidates"]), 1)
        self.assertEqual(second["candidates"][0]["review"]["status"], "consider")
        self.assertEqual(registry["candidates"], [])

    def test_non_youtube_query_preserved(self):
        self.assertNotEqual(canonical_url("https://example.org/watch?id=1"), canonical_url("https://example.org/watch?id=2"))

    def test_bad_urls_rejected(self):
        for url in ("file:///C:/test", "javascript:alert(1)", "https://user:password@example.org/a",
                    "https://youtube.com/playlist?list=x", "https://youtu.be/short"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                canonical_url(url)

    def test_live_link_normalizes(self):
        self.assertEqual(canonical_url("https://youtube.com/live/abcdefghijk?si=x"),
                         "https://www.youtube.com/watch?v=abcdefghijk")


class ReviewerTests(unittest.TestCase):
    def test_existing_answers_and_notes_removed(self):
        dataset, inventory = fixture()
        dataset["intervals"] = [interval("answer", "r1", 0, 2, "concern_present")]
        dataset["clips"][0]["selection_reason"] = "REVEALING ANSWER"
        dataset["clips"][0]["outcome"] = "REVEALING ANSWER"
        dataset["attempts"][0]["notes"] = "REVEALING ANSWER"
        before = copy.deepcopy(dataset)
        result = reviewer_dataset(dataset, inventory, PROTOCOL, "new_reviewer", "User-supplied expertise")
        self.assertEqual(result["intervals"], [])
        self.assertEqual(result["events"], [])
        self.assertNotIn("REVEALING ANSWER", str(result))
        self.assertFalse(result["annotators"][0]["confirmed"])
        self.assertEqual(dataset, before)

    def test_empty_data_does_not_create_fake_assignment(self):
        dataset, inventory = fixture()
        dataset["clips"] = []
        dataset["attempts"] = []
        with self.assertRaises(ValueError):
            reviewer_dataset(dataset, inventory, PROTOCOL, "r3", "Expert")

    def test_excluded_clips_not_exported(self):
        dataset, inventory = fixture()
        dataset["clips"][0].update(selection="excluded", selection_reason="Poor visibility")
        with self.assertRaises(ValueError):
            reviewer_dataset(dataset, inventory, PROTOCOL, "r3", "Expert")

    def test_explicit_missing_probe_still_fails_with_bundled_probe(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                resolve_ffprobe(Path(folder) / "missing.exe")
