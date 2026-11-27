"""Synthetic checks for agreement_v89 (no real annotator-2 data needed)."""
import copy
import unittest

import agreement_v89 as A


def frame(i, boxA, boxB, ptsA, ptsB, occ='L0', pos='other_entanglement'):
    def ath(aid, box, pts):
        return dict(athlete_id=aid, identity_visibility='identifiable', body_box=box, lr_uncertain=False,
                    keypoints={n: dict(xy=list(pts[n]), occlusion=occ) for n in pts})
    return dict(source_frame_index=i, review_status='complete', shot_or_replay_transition=False, position_name=pos,
                athletes=[ath('A', boxA, ptsA), ath('B', boxB, ptsB)])


NAMES = ('left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
PA = {n: (100 + 10*k, 100 + 20*k) for k, n in enumerate(NAMES)}
PB = {n: (400 + 10*k, 100 + 20*k) for k, n in enumerate(NAMES)}


def review(frames): return dict(frames=frames)


def three_groups(fr):
    return {g: review([copy.deepcopy(fr)]) for g in ('G1', 'G2', 'G3')}


class T(unittest.TestCase):
    def test_identical(self):
        r1 = three_groups(frame(1, [90, 90, 200, 260], [390, 90, 500, 260], PA, PB))
        s = A.summarize(A.compare(r1, copy.deepcopy(r1)))
        self.assertEqual(s['frames_compared'], 3); self.assertEqual(s['ab_label_swaps'], 0)
        self.assertEqual(s['coordinates']['within_005'], 1.0); self.assertEqual(s['ownership']['agree'], 1.0)
        self.assertEqual(s['occlusion']['exact'], 1.0); self.assertEqual(s['body_box_iou']['median'], 1.0)

    def test_ab_label_swap_is_mapped(self):
        f = frame(1, [90, 90, 200, 260], [390, 90, 500, 260], PA, PB)
        r1 = three_groups(f)
        g = frame(1, [390, 90, 500, 260], [90, 90, 200, 260], PB, PA)   # annotator 2 called them B/A
        s = A.summarize(A.compare(r1, three_groups(g)))
        self.assertEqual(s['ab_label_swaps'], 3); self.assertEqual(s['coordinates']['within_005'], 1.0)
        self.assertEqual(s['ownership']['agree'], 1.0)

    def test_overlapping_boxes_use_joints(self):
        """Entangled athletes: annotator 2's boxes overlap so that cross IoU > same IoU, but the joints agree on labels."""
        r1 = three_groups(frame(1, [90, 90, 300, 260], [200, 90, 500, 260], PA, PB))
        r2 = three_groups(frame(1, [180, 90, 500, 260], [90, 90, 320, 260], PA, PB))
        s = A.summarize(A.compare(r1, r2))
        self.assertEqual(s['ab_label_swaps'], 0); self.assertEqual(s['ownership']['agree'], 1.0)

    def test_ownership_disagreement(self):
        r1 = three_groups(frame(1, [90, 90, 200, 260], [390, 90, 500, 260], PA, PB))
        pa2 = dict(PA); pa2['left_knee'] = (300, 100)   # annotator 2 put A's knees on/near B's knees
        pa2['right_knee'] = (300, 100)
        pb2 = dict(PB); pb2['left_knee'] = PA['left_knee']; pb2['right_knee'] = PA['right_knee']
        s = A.summarize(A.compare(r1, three_groups(frame(1, [90, 90, 200, 260], [390, 90, 500, 260], pa2, pb2))))
        self.assertLess(s['ownership']['agree'], 1.0); self.assertLess(s['coordinates']['within_005'], 1.0)

    def test_incomplete_frames_skipped(self):
        r1 = three_groups(frame(1, [90, 90, 200, 260], [390, 90, 500, 260], PA, PB))
        r2 = copy.deepcopy(r1); r2['G1']['frames'][0]['review_status'] = 'pending'
        self.assertEqual(A.summarize(A.compare(r1, r2))['frames_compared'], 2)


if __name__ == '__main__':
    unittest.main()
