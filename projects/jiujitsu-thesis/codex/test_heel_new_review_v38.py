import unittest
from heel_new_review_v38 import drafts_from_model
from heel_semantic_v34 import blank,validate


def units():
    return [dict(reference_time_s=.64,start_s=0.,end_s=1.28),
            dict(reference_time_s=1.28,start_s=.64,end_s=1.92)]


class ProposalTests(unittest.TestCase):
    def test_negative_prediction_stays_unreviewed(self):
        rows=drafts_from_model(units(),[0,0],1.92)
        self.assertTrue(all(r['suggested_label']=='unreviewed' for r in rows))
        self.assertTrue(all(r['verified'] is False for r in rows))

    def test_exact_coverage_and_positive_not_confirmed(self):
        rows=drafts_from_model(units(),[0,1],1.92)
        self.assertEqual(rows[0]['start_s'],0.)
        self.assertEqual(rows[-1]['end_s'],1.92)
        self.assertEqual(rows[0]['end_s'],rows[1]['start_s'])
        self.assertEqual(rows[1]['suggested_label'],'heel_control_visible')
        p=dict(packet_id='fixture',clips=[dict(id='c',duration_s=1.92,draft_segments=rows)])
        r=blank(p,'1');s=validate(r,p,'1',False)
        self.assertEqual(s['pending_segments'],len(rows))
        self.assertFalse(r['submitted'])

    def test_no_foot_control_truth_from_binary_prediction(self):
        rows=drafts_from_model(units(),[0,1],1.92)
        self.assertNotIn('other_foot_control',[r['suggested_label'] for r in rows])

    def test_gap_not_silently_covered(self):
        with self.assertRaises(ValueError):
            drafts_from_model([dict(reference_time_s=.64,start_s=0.,end_s=1.28),
                dict(reference_time_s=2.64,start_s=2.,end_s=3.28)],[0,1],3.28)


if __name__=='__main__':unittest.main()
