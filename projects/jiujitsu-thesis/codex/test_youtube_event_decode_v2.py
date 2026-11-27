import unittest
from youtube_event_decode_v2 import selection_runs


class DecodeTests(unittest.TestCase):
    def expand(self, values):
        return [i for start, end, step in selection_runs(values) for i in range(start, end + 1, step)]

    def test_regular_run_compressed(self):
        self.assertEqual(selection_runs(list(range(3400, 4245, 4))), [(3400, 4244, 4)])

    def test_irregular_runs_exact(self):
        values = [0, 2, 5, 7, 10, 11, 12, 18, 22, 26, 30, 55]
        self.assertEqual(self.expand(values), values)

    def test_order_and_duplicates(self):
        self.assertEqual(self.expand([9, 4, 4, 3, 1]), [1, 3, 4, 9])

    def test_invalid_indices(self):
        for values in ([], [-1], [2.5]):
            with self.assertRaises(ValueError):
                selection_runs(values)


if __name__ == '__main__':
    unittest.main()
