import unittest

from heel_youtube_focus_v73 import HEEL, select
from heel_youtube_relevance_v73 import normalized


class HeelTitleShortlistTests(unittest.TestCase):
    def test_title_languages(self):
        for title in ('Inside Heel Hook', 'heelhook defense', 'Chave de CALCANHAR', '힐훅 시범'):
            self.assertIsNotNone(HEEL.search(normalized(title)))

    def test_not_all_lower_limb_titles_are_heel_hooks(self):
        for title in ('Ankle Lock Setups', 'Kneebar', 'Ashi Garami'):
            self.assertIsNone(HEEL.search(normalized(title)))

    def test_channel_cap_and_limit(self):
        rows = [dict(id=str(i), channel_id=str(i//5), title='Heel Hook',
                     duration=60, metadata_verified=True) for i in range(15)]
        selected = select(rows, limit=3, channel_cap=1)
        self.assertEqual(len(selected), 3)
        self.assertEqual(len({r['channel_id'] for r in selected}), 3)

    def test_no_synthetic_ground_truth_and_no_mutation(self):
        rows = [dict(id='a', channel_id='c', title='Heel Hook Breakdown',
                     duration=60, metadata_verified=True),
                dict(id='b', channel_id='d', title='Heel Hook Drill',
                     duration=60, metadata_verified=True)]
        original = [dict(r) for r in rows]
        self.assertEqual(select(rows, limit=1)[0]['id'], 'b')
        self.assertEqual(rows, original)
        self.assertNotIn('heel_hook_verified', rows[0])


if __name__ == '__main__':
    unittest.main()
