import unittest
from heel_contrast_packet_v41 import RANGES,check_cc
from heel_new_review_v38 import drafts_from_model
from heel_semantic_v34 import blank,validate


class ContrastTests(unittest.TestCase):
    def test_primary_and_auxiliary_separate(self):
        self.assertEqual(sum(r[4]=='BJJ' for r in RANGES),3)
        self.assertEqual(sum(r[4]=='Sambo_auxiliary' for r in RANGES),2)

    def test_primary_one_source_not_three_groups(self):
        self.assertEqual(len({r[1] for r in RANGES if r[4]=='BJJ'}),1)

    def test_excluded_crowded_new_source_not_in_packet(self):
        self.assertNotIn('PSLIvCJe3HM',[r[1] for r in RANGES])

    def test_title_never_creates_foot_control_truth(self):
        units=[dict(reference_time_s=.64,start_s=0.,end_s=1.28)]
        rows=drafts_from_model(units,[0],1.28)
        self.assertEqual(rows[0]['suggested_label'],'unreviewed')
        p=dict(packet_id='fixture',clips=[dict(id='c',duration_s=1.28,draft_segments=rows)])
        self.assertEqual(validate(blank(p,'1'),p,'1',False)['pending_segments'],1)

    def test_license_change_rejected(self):
        p=dict(id='v',channel_id='author',license='Creative Commons Attribution')
        with self.assertRaises(ValueError):check_cc(dict(p,license=None),p)

    def test_author_change_rejected(self):
        p=dict(id='v',channel_id='author',license='Creative Commons Attribution')
        with self.assertRaises(ValueError):check_cc(dict(p,channel_id='another'),p)

    def test_source_ranges_fixed_and_disjoint(self):
        for vid in {r[1] for r in RANGES}:
            ranges=sorted((r[2],r[3]) for r in RANGES if r[1]==vid)
            self.assertTrue(all(0<=a<b for a,b in ranges))
            self.assertTrue(all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])))


if __name__=='__main__':unittest.main()
