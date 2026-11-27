import unittest
from heel_event_stability_report_v5 import mirror_pair


class PairTests(unittest.TestCase):
    def test_symmetric(self):
        self.assertEqual(mirror_pair([.2,.7],[.6,.1]),mirror_pair([.6,.1],[.2,.7]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            mirror_pair([.2],[float('nan')])


if __name__ == '__main__':
    unittest.main()
