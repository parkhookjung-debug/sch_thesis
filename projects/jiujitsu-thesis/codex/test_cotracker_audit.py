import unittest
import numpy as np
from cotracker_audit import patch


class AuditTests(unittest.TestCase):
    def test_reference_patch_padding_and_dimensions(self):
        frame = np.zeros((100,100,3), dtype=np.uint8)
        self.assertEqual(patch(frame, [0,0]).size, (144,144))
        self.assertEqual(patch(frame, [50,50]).getpixel((72,72)), (255,255,255))

    def test_invalid_predictions_are_not_clamped_into_frame(self):
        frame = np.zeros((100,100,3), dtype=np.uint8)
        for xy in ([-10,10], [100,20], [float('nan'),20]):
            self.assertEqual(patch(frame, xy).getpixel((72,72)), (50,50,50))


if __name__ == "__main__":
    unittest.main()
