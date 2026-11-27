import unittest
from heel_event_consistency_v6 import observed_windows,training_indices,coefficient,success


def row(key='a',role='weak_train',group='g',weight=.35):
    return dict(key=key,role=role,source_group=group,weak_weights=[0,weight,0,0],weak_targets=[0,1,0,0])


class ProtocolTests(unittest.TestCase):
    def test_unknown_excluded(self):
        self.assertEqual(len(observed_windows([row(),row('b',weight=0)])),1)

    def test_no_probe_labels(self):
        with self.assertRaises(ValueError):
            observed_windows([row(role='unlabeled_development_probe')])

    def test_no_tap_training(self):
        r=row();r['weak_weights'][2]=.35
        with self.assertRaises(ValueError):
            observed_windows([r])

    def test_no_group_leak(self):
        self.assertEqual(training_indices([row(),row('b',group='held')],['g']),[0])

    def test_group_required(self):
        with self.assertRaises(ValueError):
            training_indices([row()],['held'])

    def test_warmup(self):
        self.assertAlmostEqual(coefficient(1),.5/15)
        self.assertEqual(coefficient(15),.5)
        self.assertEqual(coefficient(60),.5)

    def test_invalid_step(self):
        with self.assertRaises(ValueError):
            coefficient(0)

    def test_success_requires_both(self):
        self.assertFalse(success(dict(gap=.1,bce=.5),dict(gap=.01,bce=.6,separation=.2))['passed'])
        self.assertFalse(success(dict(gap=.1,bce=.5),dict(gap=.01,bce=.5,separation=0))['passed'])

    def test_success_not_accuracy(self):
        r=success(dict(gap=.1,bce=.5),dict(gap=.05,bce=.5,separation=.2))
        self.assertTrue(r['passed']);self.assertIsNone(r['independent_accuracy'])

    def test_zero_gap_not_success(self):
        self.assertFalse(success(dict(gap=0,bce=.5),dict(gap=0,bce=.5))['eligible'])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            observed_windows([row(),row()])

    def test_invalid_weight(self):
        with self.assertRaises(ValueError):
            observed_windows([row(weight=float('nan'))])


if __name__=='__main__':
    unittest.main()
