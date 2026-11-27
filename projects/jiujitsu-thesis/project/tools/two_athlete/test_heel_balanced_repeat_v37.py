import unittest
import numpy as np
from heel_balanced_repeat_v37 import class_weights,fit
from heel_binary_core_v36 import fit as old_fit


class BalancedTests(unittest.TestCase):
    def test_weighted_class_mass_is_equal(self):
        y=np.array([0]+[1]*50);w=class_weights(y)
        self.assertAlmostEqual(float(w[0]),25.5)
        self.assertAlmostEqual(float(w[1])*50,25.5,places=5)

    def test_unknown_and_missing_class_rejected(self):
        for y in (np.array([-100,1]),np.array([1,1]),np.array([0.,1.])):
            with self.assertRaises(ValueError):class_weights(y)

    def test_same_baseline_initialization(self):
        x=np.eye(4,512,dtype=np.float32);y=np.array([0,0,0,1])
        a=fit(x,y,x,2701);b=old_fit(x,y,x,2701)
        self.assertEqual(a['initial_sha256'],b['initial_sha256'])
        self.assertEqual(a['parameters'],1026)
        self.assertLess(a['final_loss'],a['initial_loss'])


if __name__=='__main__':unittest.main()
