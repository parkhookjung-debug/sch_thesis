import unittest
import numpy as np
from heel_local_audit_v57 import changes


class LocalAuditTest(unittest.TestCase):
    def test_all_repair_and_loss_types(self):
        result = changes([1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1])
        self.assertEqual(result, dict(recovered_positive=1, lost_positive=1, recovered_negative=1,
            lost_negative=1, changed_known=4, changed_unknown=0))

    def test_unknown_excluded_from_repairs(self):
        result = changes([-100], [0], [1])
        self.assertEqual(result['changed_unknown'], 1); self.assertEqual(result['recovered_positive'], 0)
        self.assertEqual(result['lost_negative'], 0); self.assertEqual(result['changed_known'], 0)

    def test_no_change(self):
        self.assertEqual(changes([0, 1], [0, 1], [0, 1])['changed_known'], 0)

    def test_wrong_shape(self):
        with self.assertRaises(ValueError): changes([0, 1], [0], [0, 1])
        with self.assertRaises(ValueError): changes([[0]], [[0]], [[0]])

    def test_invalid_decisions(self):
        with self.assertRaises(ValueError): changes([2], [0], [1])
        with self.assertRaises(ValueError): changes([0], [0], [-100])

    def test_input_arrays_unchanged(self):
        a = np.array([0, 1]); before = a.copy()
        changes(a, a, a)
        np.testing.assert_array_equal(a, before)


if __name__ == '__main__': unittest.main()
