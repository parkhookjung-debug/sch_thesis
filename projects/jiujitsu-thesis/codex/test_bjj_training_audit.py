import unittest
import torch
from bjj_training_audit import same_tree


class AuditTests(unittest.TestCase):
    def test_equal_nested_states(self):
        self.assertTrue(same_tree({'a':[torch.tensor([1,2]),(1,'x')]},{'a':[torch.tensor([1,2]),(1,'x')]}))

    def test_weight_change(self):
        self.assertFalse(same_tree(torch.tensor([1.]),torch.tensor([1.001])) )

    def test_dtype_change(self):
        self.assertFalse(same_tree(torch.tensor([1.]),torch.tensor([1])))

    def test_history_difference(self):
        self.assertFalse(same_tree([{'step':1}],[{'step':2}]))

    def test_structure_difference(self):
        self.assertFalse(same_tree({'a':1},{'b':1}))
        self.assertFalse(same_tree([1],(1,)))


if __name__ == '__main__':
    unittest.main()
