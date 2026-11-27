import copy
import unittest
from limb_parts_experiment import surface_filter


class SurfaceGateTests(unittest.TestCase):
    def make(self, status):
        c = dict(source_index=2, points={'11': [1, 2], '13': [3, 4], '15': [5, 6]}, side='left',
                 evidence=dict(status=status, identity_verified=False, visibility_verified=False, measurement_eligible=False))
        return {'chains': [c]}, dict(source_index=2, points={11: [1, 2], 13: [3, 4], 15: [5, 6]})
    def test_reject_only_arm_contradiction(self):
        for status in ('incompatible_arm_surface', 'leg_surface_supported_unverified', 'indeterminate_surface'):
            sem, candidate = self.make(status); log = []; original = copy.deepcopy(candidate)
            self.assertEqual(surface_filter(sem, log)('left', candidate), status != 'incompatible_arm_surface')
            self.assertEqual(candidate, original); self.assertEqual(len(log), 1)
    def test_mismatch_rejected(self):
        sem, c = self.make('indeterminate_surface'); c['points'][13] = [0, 0]
        with self.assertRaises(ValueError): surface_filter(sem, [])('left', c)
    def test_no_unknown_pairing(self):
        sem, c = self.make('indeterminate_surface')
        with self.assertRaises(ValueError): surface_filter(sem, [])('right', c)
    def test_no_gt_promotion(self):
        sem, c = self.make('leg_surface_supported_unverified')
        sem['chains'][0]['evidence']['identity_verified'] = True
        with self.assertRaises(ValueError): surface_filter(sem, [])('left', c)


if __name__ == '__main__': unittest.main()
