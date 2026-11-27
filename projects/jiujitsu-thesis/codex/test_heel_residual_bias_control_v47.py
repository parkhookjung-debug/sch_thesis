import unittest

import numpy as np

from heel_residual_bias_control_v47 import fit_bias


class BiasControlTests(unittest.TestCase):
    def test_symmetric_labels_keep_zero(self):
        self.assertEqual(fit_bias(np.zeros((4,2)),np.array([0,0,1,1]),np.zeros(4,bool)),0.)

    def test_bias_can_change_but_remains_bounded(self):
        b=fit_bias(np.array([[0.,1.]]*4),np.array([0,0,1,1]),np.zeros(4,bool))
        self.assertLess(b,0.);self.assertLessEqual(abs(.5*np.tanh(b)),.5)

    def test_base_not_mutated(self):
        base=np.zeros((4,2));before=base.copy()
        fit_bias(base,np.array([0,0,1,1]),np.zeros(4,bool))
        self.assertTrue(np.array_equal(base,before))

    def test_unknown_training_target_rejected(self):
        with self.assertRaises(ValueError):fit_bias(np.zeros((4,2)),np.array([0,0,1,-100]),np.zeros(4,bool))

    def test_invalid_anchor_rejected(self):
        with self.assertRaises(ValueError):fit_bias(np.zeros((4,2)),np.array([0,0,1,1]),np.zeros(3,bool))


if __name__=='__main__':unittest.main()
