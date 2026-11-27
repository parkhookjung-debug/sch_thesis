"""Synthetic-only tests for eval_v82_conf (AUROC, signal substitution, confident-swap accounting)."""
import json
import tempfile
import unittest
from pathlib import Path

import eval_v82_conf as c8
from test_eval_v79 import GT, META, frame, person


class AurocTests(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(c8.auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(c8.auroc([0.1], [0.9]), 0.0)
        self.assertEqual(c8.auroc([0.5], [0.5]), 0.5)
        self.assertIsNone(c8.auroc([], [0.3]))


class SignalTests(unittest.TestCase):
    def test_signal_replaces_scores_and_keeps_source(self):
        p = person(GT['A']['box'], GT['A'])
        p['probs'] = {'keypoints_visible': [0.25] * 23}
        doc = {'frames': [{'source_frame_index': 0, 'people': [p]}]}
        out = c8.with_signal(doc, 'keypoints_visible')
        self.assertEqual(out['frames'][0]['people'][0]['lower']['left_knee']['score'], 0.25)
        self.assertEqual(out['frames'][0]['people'][0]['lower']['left_hip']['score'], 0.25)
        self.assertNotIn('left_hip', doc['frames'][0]['people'][0]['lower'])


class AnalyseTests(unittest.TestCase):
    def test_confident_swap_is_counted_and_low_visibility_flags_occlusion(self):
        wrong = dict(GT['A']); wrong['left_ankle'] = GT['B']['left_ankle']
        pa, pb = person(GT['A']['box'], wrong, score=0.95), person(GT['B']['box'], GT['B'], score=0.95)
        vis = [0.9] * 23; vis[15] = 0.1            # model says A's left ankle is hidden
        pa['probs'] = {'keypoints_visible': vis}; pb['probs'] = {'keypoints_visible': [0.9] * 23}
        f = frame(); f['athletes'][0]['keypoints']['left_ankle']['occlusion'] = 'L2'
        tmp = Path(tempfile.mkdtemp())
        (tmp/'pmpose_s').mkdir()
        (tmp/'pmpose_s'/'G0.json').write_text(json.dumps({'frames': [{'source_frame_index': 0, 'people': [pa, pb]}]}), encoding='utf-8')
        old = c8.ROOT['pmpose_s']; c8.ROOT['pmpose_s'] = tmp
        try:
            r_score = c8.analyse({'G0': {'frames': [f]}}, META, 'pmpose_s', None)
            r_vis = c8.analyse({'G0': {'frames': [f]}}, META, 'pmpose_s', 'keypoints_visible')
        finally:
            c8.ROOT['pmpose_s'] = old
        self.assertGreater(r_score['ge_0.8']['swap'], 0)          # a confident prediction can still be an ownership swap
        self.assertEqual(r_vis['auroc_detect_L2L3'], 1.0)          # low visibility marks the occluded joint


if __name__ == '__main__':
    unittest.main()
