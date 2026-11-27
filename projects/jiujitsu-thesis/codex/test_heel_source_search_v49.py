import unittest
from heel_source_search_v49 import video_id, ids_in, eligible, choose_metadata


class SourceSearchTests(unittest.TestCase):
    def test_watch_id(self):
        self.assertEqual(video_id('https://www.youtube.com/watch?v=n00pr7Cotvg&x=1'), 'n00pr7Cotvg')

    def test_short_and_shortlink(self):
        for u in ('https://youtu.be/n00pr7Cotvg', 'https://youtube.com/shorts/n00pr7Cotvg'):
            self.assertEqual(video_id(u), 'n00pr7Cotvg')

    def test_foreign_host_rejected(self):
        self.assertIsNone(video_id('https://youtube.com.evil.test/watch?v=n00pr7Cotvg'))

    def test_invalid_id_rejected(self):
        self.assertIsNone(video_id('https://youtube.com/watch?v=123'))

    def test_structured_nested_ids(self):
        self.assertEqual(ids_in({'sources': [{'video_id': 'n00pr7Cotvg'}, {'source_url': 'https://youtu.be/S46WqRwc9v4'}]}), {'n00pr7Cotvg', 'S46WqRwc9v4'})

    def test_unrelated_id_not_video(self):
        self.assertEqual(ids_in({'id': 'n00pr7Cotvg'}), set())

    def test_eligible_motion_candidate(self):
        self.assertTrue(eligible(dict(title='BJJ heel hook drill', duration=180)))

    def test_solo_robot_mma_excluded(self):
        for title in ('heel hook solo drill', 'BJJ Robot', 'MMA heel hooks'):
            self.assertFalse(eligible(dict(title=title, duration=100)))

    def test_duration_live_gate(self):
        for d in (None, 2, 1201): self.assertFalse(eligible(dict(title='heel hook', duration=d)))
        self.assertFalse(eligible(dict(title='heel hook', duration=100, live_status='is_live')))

    def test_selection_diversity_prior_exclusion(self):
        rows = [dict(id=str(i), title='BJJ drill', duration=100, channel_id=g,
            query_strata=[c], previously_discovered=old) for i, g, c, old in
            [(0, 'a', 'heel', True), (1, 'a', 'heel', False), (2, 'a', 'heel', False),
             (3, 'b', 'other_foot', False), (4, 'c', 'sparring', False)]]
        self.assertEqual(choose_metadata(rows, 3), ['1', '3', '4'])


if __name__ == '__main__': unittest.main()
