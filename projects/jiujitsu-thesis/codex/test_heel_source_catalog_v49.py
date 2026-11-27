import unittest
from heel_source_catalog_v49 import merge_candidate
from heel_source_gate_v49 import relevance


class CatalogTests(unittest.TestCase):
    def test_relevance_heel_drill(self):
        self.assertTrue(relevance(dict(title='BJJ heel hook drill', duration=200)))

    def test_relevance_other_foot(self):
        self.assertTrue(relevance(dict(title='Straight ankle lock', duration=200)))

    def test_relevance_5050_not_age(self):
        self.assertTrue(relevance(dict(title='BJJ 50/50 finishing', duration=200)))
        self.assertFalse(relevance(dict(title='Crushing it in your 50s anti-aging BJJ', duration=200)))

    def test_relevance_street_and_highlight_rejected(self):
        for title in ('street fight heel hook', 'BJJ heel hook highlights', '50 50 guard HL'):
            self.assertFalse(relevance(dict(title=title, duration=100)))

    def test_relevance_generic_nonmotion_rejected(self):
        self.assertFalse(relevance(dict(title='Benefits of BJJ', duration=100)))

    def test_relevance_sparring(self):
        self.assertTrue(relevance(dict(title='BJJ positional sparring', duration=100)))

    def row(self):
        return dict(id='n00pr7Cotvg', previously_discovered=False, prior_local_file=False,
            query_strata=['heel'], queries=['first'])

    def test_union_duplicate_ids_not_two_sources(self):
        rows = {}; r = self.row(); merge_candidate(rows, r, 'a'); merge_candidate(rows, r, 'b')
        self.assertEqual(len(rows), 1); self.assertEqual(rows[r['id']]['discovery_batches'], ['a', 'b'])

    def test_union_queries_not_labels(self):
        rows = {}; r = self.row(); merge_candidate(rows, r, 'a')
        merge_candidate(rows, dict(r, query_strata=['other_foot'], queries=['second']), 'b')
        self.assertEqual(rows[r['id']]['query_strata'], ['heel', 'other_foot'])

    def test_prior_inventory_disagreement_rejected(self):
        rows = {}; r = self.row(); merge_candidate(rows, r, 'a')
        with self.assertRaises(ValueError): merge_candidate(rows, dict(r, prior_local_file=True), 'b')


if __name__ == '__main__': unittest.main()
