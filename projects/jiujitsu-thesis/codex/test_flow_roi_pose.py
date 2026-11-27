import copy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from flow_roi_pose import (CropMemory, clip_box, flow_box, validate_prediction,
                           pose_arrays, frame_diagnostics)
from flow_roi_experiment import infer_task, summarize
from recovery_probe import digest


def inputs():
    gray = np.zeros((360, 640), np.uint8)
    people, groups, rows = [], [], []
    for i, x in enumerate((80, 360)):
        xy = [[x+20, 40]]*17
        xy[5] = [x, 80]; xy[6] = [x+60, 80]
        xy[7] = [x-10, 110]; xy[8] = [x+70, 110]
        xy[9] = [x-20, 150]; xy[10] = [x+80, 150]
        xy[11] = [x+10, 150]; xy[12] = [x+50, 150]
        xy[13] = [x+10, 210]; xy[14] = [x+50, 210]
        xy[15] = [x+10, 280]; xy[16] = [x+50, 280]
        people.append(dict(xy=xy, scores=[.9]*17, box=[x-40, 0, x+100, 330]))
        groups.append(dict(representative=i))
        rows.append(dict(group_index=i, track_id=i+1, state='continued'))
    return people, groups, dict(rows=rows), [1, 2], gray


def flow(old, now, points, before, after):
    if not before < after:
        raise ValueError('Noncausal query')
    return copy.deepcopy(points), False


class CropTests(unittest.TestCase):
    def test_clip(self):
        self.assertEqual(clip_box([-10, -20, 700, 400], 640, 360), [0, 0, 640, 360])

    def test_reversed(self):
        with self.assertRaises(ValueError): clip_box([5, 0, 3, 20], 640, 360)

    def test_nonfinite(self):
        with self.assertRaises(ValueError): clip_box([0, 0, np.nan, 20], 640, 360)

    def test_outside_empty(self):
        self.assertIsNone(clip_box([650, 10, 700, 20], 640, 360))

    def test_initial_fallback(self):
        p, g, u, pair, gray = inputs()
        rows = CropMemory(flow).step(p, g, u, pair, gray, 0, 0)
        self.assertTrue(all(r['flow_box'] == r['detector_box'] for r in rows))

    def test_past_body_proposal(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(flow)
        m.step(p, g, u, pair, gray, 0, 0); rows = m.step(p, g, u, pair, gray, .1, 0)
        self.assertTrue(all(r['proposal_status'] == 'past_body_flow_box' for r in rows))
        self.assertTrue(all(r['flow_box'] != r['detector_box'] and r['past_pts'] == 0 for r in rows))

    def test_serialization_exact(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(flow)
        m.step(p, g, u, pair, gray, 0, 0); rows = m.step(p, g, u, pair, gray, .1, 0)
        self.assertEqual(rows, json.loads(json.dumps(rows)))

    def test_lost_flow_fallback(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(lambda *a: ({}, False))
        m.step(p, g, u, pair, gray, 0, 0); rows = m.step(p, g, u, pair, gray, .1, 0)
        self.assertTrue(all(r['proposal_status'] == 'insufficient_flow_body' for r in rows))

    def test_missing_lower_fallback(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(flow)
        for q in p: q['scores'][11:] = [0]*6
        m.step(p, g, u, pair, gray, 0, 0); rows = m.step(p, g, u, pair, gray, .1, 0)
        self.assertTrue(all(r['flow_box'] == r['detector_box'] for r in rows))

    def test_cut_resets(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(flow)
        m.step(p, g, u, pair, gray, 0, 0); rows = m.step(p, g, u, pair, gray, .1, 1)
        self.assertTrue(all(r['past_pts'] is None for r in rows))

    def test_gap_resets(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(flow)
        m.step(p, g, u, pair, gray, 0, 0); rows = m.step(p, g, u, pair, gray, .3, 0)
        self.assertTrue(all(r['past_pts'] is None for r in rows))

    def test_pts_rejected(self):
        p, g, u, pair, gray = inputs(); m = CropMemory(flow)
        m.step(p, g, u, pair, gray, 0, 0)
        with self.assertRaises(ValueError): m.step(p, g, u, pair, gray, 0, 0)

    def test_unavailable_upper_withheld(self):
        p, g, u, pair, gray = inputs(); u['rows'][0]['state'] = 'tentative'
        self.assertEqual(len(CropMemory(flow).step(p, g, u, pair, gray, 0, 0)), 1)

    def test_absent_pair(self):
        p, g, u, pair, gray = inputs()
        self.assertEqual(CropMemory(flow).step(p, g, u, None, gray, 0, 0), [])

    def test_bad_pair(self):
        p, g, u, pair, gray = inputs()
        with self.assertRaises(ValueError): CropMemory(flow).step(p, g, u, [1, 1], gray, 0, 0)

    def test_prefix_invariance(self):
        p, g, u, pair, gray = inputs()
        def run(n):
            m = CropMemory(flow)
            return [m.step(p, g, u, pair, gray, i*.1, 0) for i in range(n)]
        self.assertEqual(run(4)[:2], run(2))

    def test_anchor_exclusion_fallback(self):
        p, g, u, pair, gray = inputs()
        points = {j:[10, 20+j] for j in range(17)}
        b, reason = flow_box(points, p[0], p[0]['box'], 640, 360)
        self.assertIsNone(b); self.assertEqual(reason, 'current_shoulders_outside_flow_box')

    def test_raw_scores_above_one_preserved(self):
        out = validate_prediction(np.ones((1, 133, 2)), np.ones((1, 133))*4)
        self.assertEqual(out['scores'][0], 4)
        self.assertFalse(out['identity_verified']); self.assertIsNone(out['joint_measurements'])

    def test_prediction_shape(self):
        with self.assertRaises(ValueError): validate_prediction(np.ones((2, 133, 2)), np.ones((2, 133)))

    def test_prediction_nonfinite(self):
        with self.assertRaises(ValueError): validate_prediction(np.ones((1, 133, 2))*np.nan, np.ones((1, 133)))

    def test_outside_not_displayed(self):
        xy, scores, valid = pose_arrays(dict(xy=[[-2, 0]]*133, scores=[4]*133), 640, 360, 133)
        self.assertFalse(valid.any())

    def test_inference_reuse_and_budget(self):
        self._inference(False)

    def test_changed_crops_fresh_inference(self):
        self._inference(True)

    def _inference(self, changed):
        p, g, u, pair, gray = inputs()
        m = CropMemory(flow); slots = m.step(p, g, u, pair, gray, 0, 0)
        if changed: slots = m.step(p, g, u, pair, gray, .1, 0)
        class Model:
            calls = 0
            def __call__(self, rgb, bboxes):
                self.calls += 1
                return np.ones((1, 133, 2))*50, np.ones((1, 133))*4
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'rgb.png'; cv2.imwrite(str(path), np.zeros((360, 640, 3), np.uint8))
            task = dict(image=str(path), image_sha256=digest(path), width=640, height=360, slots=slots, clip='test')
            model = Model(); row = infer_task(model, task)
            self.assertEqual(row['pose_forwards'], 4 if changed else 2)
            self.assertEqual(model.calls, row['pose_forwards']); self.assertEqual(row['requested_crops_per_arm'], 2)
            self.assertEqual(summarize([row])['requested_crops_each_arm'], 2)

    def test_empty_inference_no_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'rgb.png'; cv2.imwrite(str(path), np.zeros((360, 640, 3), np.uint8))
            task = dict(image=str(path), image_sha256=digest(path), width=640, height=360, slots=[], clip='test')
            self.assertEqual(infer_task(None, task)['pose_forwards'], 0)

    def test_excess_crops_rejected(self):
        with self.assertRaises(ValueError): infer_task(None, dict(slots=[{}, {}, {}]))


if __name__ == '__main__':
    unittest.main()
