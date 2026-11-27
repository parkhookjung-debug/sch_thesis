import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

import tracked_pose_refine as refine
from test_upper_identity import fixture
from recovery_probe import atomic_json


class TrackedPoseTests(unittest.TestCase):
    def test_observed_prompts_only(self):
        frame, candidates, states, _ = fixture()
        s = states[0]
        s.update(seed_only=False, candidate_index=0)
        s['anchor_memory']['1'] = [999,999]
        p = refine.track_prompts(s, candidates, frame.shape)
        self.assertEqual(p['joint_ids'], ['1','2','5'])
        self.assertEqual(p['xy'][0], [70,50])

    def test_lost_withheld(self):
        frame, candidates, states, _ = fixture()
        s = states[0]
        s.update(seed_only=False, candidate_index=None, observed_upper={})
        self.assertEqual(refine.track_prompts(s,candidates,frame.shape)['xy'], [])

    def test_lost_with_points_rejected(self):
        frame, candidates, states, _ = fixture()
        states[0]['seed_only'] = False
        with self.assertRaises(ValueError):
            refine.track_prompts(states[0],candidates,frame.shape)

    def test_changed_observed_rejected(self):
        frame, candidates, states, _ = fixture()
        states[0].update(seed_only=False,candidate_index=0)
        states[0]['observed_upper']['1'] = [20,20]
        with self.assertRaises(ValueError):
            refine.track_prompts(states[0],candidates,frame.shape)

    def test_shared_anchor_rejected(self):
        frame, candidates, states, _ = fixture()
        states[0].update(seed_only=False,candidate_index=0)
        candidates.append(copy.deepcopy(candidates[0]))
        with self.assertRaises(ValueError):
            refine.track_prompts(states[0],candidates,frame.shape)

    def test_seed_outside_rejected(self):
        frame, candidates, states, _ = fixture()
        states[0]['observed_upper']['1'] = [-1,50]
        with self.assertRaises(ValueError):
            refine.track_prompts(states[0],candidates,frame.shape)

    def test_empty_mask_not_full_image_fallback(self):
        self.assertIsNone(refine.mask_box(np.zeros((30,30),np.uint8)))

    def test_mask_bounds(self):
        mask = np.zeros((100,100),np.uint8)
        mask[30:50,20:60] = 1
        self.assertEqual(refine.mask_box(mask), [16,26,64,54])

    def test_nonbinary_mask_rejected(self):
        with self.assertRaises(ValueError):
            refine.mask_box(np.full((10,10),255,np.uint8))

    def test_box_clipping(self):
        self.assertEqual(refine.bounds([[1,1],[90,90]],(100,100),20),[0,0,100,100])

    def test_box_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            refine.bounds([[np.nan,1],[90,90]],(100,100),20)

    def test_upper_mapping(self):
        xy = np.zeros((23,2))
        xy[0],xy[5],xy[6] = [50,20],[70,50],[30,50]
        self.assertEqual(refine.upper_distance(xy,{'0':[50,20],'2':[30,50],'5':[70,50]},100),0)

    def test_neck_not_wrongly_mapped(self):
        self.assertIsNone(refine.upper_distance(np.zeros((23,2)),{'1':[0,0],'2':[0,0]},100))

    def test_good_proxy_never_approves(self):
        xy = np.full((23,2),50.)
        state = dict(observed_upper={'0':[50,50],'2':[50,50]},scale=100.)
        rival = dict(observed_upper={})
        masks = np.zeros((2,100,100),np.uint8)
        masks[0] = 1
        fields = {k:np.ones(23) for k in refine.FIELDS}
        result = refine.diagnostics(xy,fields,state,rival,masks,0)
        self.assertEqual(result['upper_review_reasons'],[])
        self.assertFalse(result['identity_verified'])
        self.assertTrue(all(not j['measurement_eligible'] for j in result['lower'].values()))

    def test_rival_mask_flags(self):
        xy = np.full((23,2),50.)
        state = dict(observed_upper={'0':[50,50],'2':[50,50]},scale=100.)
        masks = np.ones((2,100,100),np.uint8)
        fields = {k:np.ones(23) for k in refine.FIELDS}
        result = refine.diagnostics(xy,fields,state,state,masks,0)
        self.assertIn('upper_owner_ambiguous',result['upper_review_reasons'])
        self.assertIn('inside_rival_mask',result['lower']['11']['review_reasons'])

    def test_changed_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as p:
            output = Path(p)
            atomic_json(output/'progress.json',{'provenance':{'a':1}})
            with self.assertRaises(ValueError):
                refine.checkpoint(output,{'a':2})


if __name__ == '__main__':
    unittest.main()
