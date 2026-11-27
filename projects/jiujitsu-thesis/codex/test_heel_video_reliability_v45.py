import unittest

from heel_video_reliability_v45 import selective,RULE


class ReliabilityTests(unittest.TestCase):
    def test_disagreement_is_unknown_not_negative(self):
        r=selective([0,1,1],[1,0,1],[0,1,1])
        self.assertEqual(r['retained_centers'],1);self.assertEqual(r['undetermined_centers'],2)
        self.assertEqual(r['class_accounting']['target']['undetermined'],1)

    def test_agreed_false_positive_retained_and_counted(self):
        r=selective([0,1],[1,1],[1,1])
        self.assertEqual(r['class_accounting']['non_target']['retained_wrong'],1)
        self.assertEqual(r['coverage'],1.)

    def test_empty_coverage_metrics_undefined(self):
        r=selective([0,1],[0,0],[1,1])
        self.assertEqual(r['coverage'],0.);self.assertIsNone(r['retained_only_metrics']['accuracy'])

    def test_unknown_truth_excluded(self):
        r=selective([-100,0],[0,0],[0,0])
        self.assertEqual(r['known_centers'],1);self.assertEqual(r['retained_centers'],1)

    def test_class_accounting_balances(self):
        r=selective([0,0,1,1],[0,1,0,1],[0,1,1,1])
        for c in r['class_accounting'].values():
            self.assertEqual(c['total'],c['retained_correct']+c['retained_wrong']+c['undetermined'])

    def test_bad_mapping_rejected(self):
        with self.assertRaises(ValueError):selective([0,1],[0],[0])

    def test_no_certainty_claim(self):
        self.assertFalse(RULE['clinical_warning']);self.assertFalse(RULE['calibrated'])
        self.assertTrue(RULE['agreement_is_not_correctness'])


if __name__=='__main__':unittest.main()
