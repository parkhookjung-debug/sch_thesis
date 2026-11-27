import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from cross_video_pose_probe import body_candidates, overlay, validate_task, verify_outputs
from recovery_probe import atomic_json, digest, pending_frames


class CrossVideoTests(unittest.TestCase):
    def setUp(self):
        self.task = {'targets': ['A', 'B'], 'boxes': [[0, 1, 40, 70], [20, 30, 72, 128]]}

    def test_valid_boxes(self):
        self.assertEqual(validate_task(self.task, 72, 128).shape, (2, 4))

    def test_wrong_order(self):
        self.task['targets'].reverse()
        with self.assertRaises(ValueError):
            validate_task(self.task, 72, 128)

    def test_invalid_boxes(self):
        for box in [[0, 1, 73, 70], [0, 1, 40, 129], [40, 1, 0, 70], [0, 1, float('nan'), 70]]:
            task = copy.deepcopy(self.task)
            task['boxes'][0] = box
            with self.assertRaises(ValueError):
                validate_task(task, 72, 128)

    def test_outputs_never_approved(self):
        rows = body_candidates(np.ones((2, 23, 2)), np.ones((2, 23)), 72, 128)
        for row in rows:
            self.assertFalse(row['identity_verified'])
            self.assertIsNone(row['athlete_id'])
            self.assertIsNone(row['foot_candidates'])
            self.assertTrue(all(not p['measurement_eligible'] for p in row['body_candidates'].values()))

    def test_portrait_preview(self):
        rgb = np.zeros((128, 72, 3), dtype=np.uint8)
        result = overlay(rgb, validate_task(self.task, 72, 128), np.ones((2, 23, 2)), np.ones((2, 23)), 'test')
        self.assertEqual(result.size, (1200, 580))

    def test_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            provenance = {'planned_frames': [0, 1]}
            checkpoint, pending = pending_frames(root, provenance)
            self.assertEqual(pending, [0, 1])
            atomic_json(root / 'input.json', {'value': 1})
            atomic_json(root / 'frame_00000.json', {'files': {'input.json': digest(root / 'input.json')}})
            checkpoint['completed']['0'] = digest(root / 'frame_00000.json')
            atomic_json(root / 'checkpoint.json', checkpoint)
            self.assertEqual(pending_frames(root, provenance)[1], [1])
            verify_outputs(root, checkpoint)
            atomic_json(root / 'input.json', {'value': 2})
            with self.assertRaises(ValueError):
                verify_outputs(root, checkpoint)


if __name__ == '__main__':
    unittest.main()
