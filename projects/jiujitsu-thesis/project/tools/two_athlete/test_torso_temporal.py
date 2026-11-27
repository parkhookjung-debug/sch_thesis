import copy
import importlib.util
import tempfile
from pathlib import Path
import unittest

import numpy as np
from torso_temporal import (appearance_distance, costs_for, descriptor, match,
                            torso_mask, validate_progress, initialize, advance, predict_kalman)

requires_scipy = unittest.skipUnless(importlib.util.find_spec('scipy'), 'Use .venv-maskpose for assignment tests')


def points():
    p = [None]*18
    for j,xy in {1:[50,20],2:[30,20],5:[70,20],8:[30,90],11:[70,90]}.items():
        p[j]=xy
    return p


class TemporalTorsoTests(unittest.TestCase):
    def test_mask_only_upper_torso(self):
        m=torso_mask(points(),(120,120,3))
        self.assertGreater(np.count_nonzero(m),48)
        self.assertEqual(np.count_nonzero(m[60:]),0)

    def test_missing_or_outside_hip_rejected(self):
        p=points()
        p[8]=None
        self.assertFalse(torso_mask(p,(120,120,3)).any())
        p[8]=[150,20]
        self.assertFalse(torso_mask(p,(120,120,3)).any())

    def test_hist_same_and_different_color(self):
        m=torso_mask(points(),(120,120,3))
        red=np.full((120,120,3),[0,0,255],np.uint8)
        blue=np.full((120,120,3),[255,0,0],np.uint8)
        a,b=descriptor(red,m),descriptor(blue,m)
        self.assertAlmostEqual(appearance_distance(a,a),0)
        self.assertAlmostEqual(appearance_distance(a,b),1)

    def test_empty_descriptor_is_missing_not_zero_distance(self):
        self.assertIsNone(descriptor(np.zeros((12,12,3),np.uint8),np.zeros((12,12),np.uint8)))
        self.assertIsNone(appearance_distance(None,None))

    def test_bad_descriptor(self):
        with self.assertRaises(ValueError):
            appearance_distance([1],[1])

    def fixture(self):
        a,b=np.zeros(192),np.zeros(192)
        a[0],b[1]=1,1
        states=[dict(missed=0,flow_valid=True,upper=[[50,20],[30,20],[70,20]],scale=70,reference=x.tolist()) for x in (a,b)]
        candidate=dict(xy_openpose18=points(),shared_keypoint=False)
        return states,[candidate],[b.tolist()]

    def test_appearance_blocks_motion_favored_wrong_color(self):
        states,candidates,descs=self.fixture()
        a,_=costs_for(states,candidates,descs,'motion')
        b,_=costs_for(states,candidates,descs,'motion_appearance')
        self.assertEqual(a[0,0],0)
        self.assertTrue(np.isinf(b[0,0]))
        self.assertEqual(b[1,0],0)

    def test_identical_appearance_is_ambiguous(self):
        states,candidates,descs=self.fixture()
        states[0]['reference']=states[1]['reference']
        c,_=costs_for(states,candidates,descs,'motion_appearance')
        self.assertTrue(np.isinf(c).all())

    def test_expired_track_never_reconnected_by_appearance(self):
        states,candidates,descs=self.fixture()
        for s in states:
            s['missed']=4
        c,_=costs_for(states,candidates,descs,'motion_appearance')
        self.assertTrue(np.isinf(c).all())

    def test_no_flow_no_match(self):
        states,candidates,descs=self.fixture()
        for s in states:
            s['flow_valid']=False
        c,_=costs_for(states,candidates,descs,'motion')
        self.assertTrue(np.isinf(c).all())

    def test_kalman_initial_center_does_not_invent_velocity(self):
        states,_,_=self.fixture()
        _,center=predict_kalman(states[0],.1)
        np.testing.assert_allclose(center,[50,20])
        self.assertNotIn('kalman',states[0])

    def test_kalman_velocity_prediction(self):
        states,_,_=self.fixture()
        states[0]['kalman']=dict(mean=[50,20,10,-5],covariance=np.eye(4).tolist())
        _,center=predict_kalman(states[0],.2)
        np.testing.assert_allclose(center,[52,19])

    def test_kalman_invalid_time_rejected(self):
        states,_,_=self.fixture()
        for dt in (0,-1,.6,float('nan')):
            with self.assertRaises(ValueError):
                predict_kalman(states[0],dt)

    @requires_scipy
    def test_kalman_fallback_bounded_and_reference_frozen(self):
        states,_,_=self.fixture()
        for i,s in enumerate(states):
            s.update(target='AB'[i],points=[],candidate_index=None,supported_legs=[],seed_only=True)
        frozen=copy.deepcopy([s['reference'] for s in states])
        frame=np.zeros((120,120,3),np.uint8)
        result,_=advance(frame,frame,states,[],'motion_appearance','flow_kalman',.1)
        self.assertEqual([s['reference'] for s in result],frozen)
        self.assertTrue(all(s['prediction_source']=='bounded_kalman_prediction' for s in result))
        for s in states:
            s['missed']=4
        result,_=advance(frame,frame,states,[],'motion_appearance','flow_kalman',.1)
        self.assertTrue(all(s['decision']=='lost' and s['prediction_source']=='none' for s in result))

    def test_shared_group_no_match(self):
        states,candidates,descs=self.fixture()
        candidates[0]['shared_keypoint']=True
        c,_=costs_for(states,candidates,descs,'motion')
        self.assertTrue(np.isinf(c).all())

    @requires_scipy
    def test_assignment_unique(self):
        self.assertEqual(match([[.1,.8],[.9,.2]],.15),[0,1])

    @requires_scipy
    def test_assignment_no_forced_match(self):
        self.assertEqual(match(np.empty((2,0)),.15),[None,None])
        self.assertEqual(match([[.1],[.15]],.15),[None,None])
        self.assertEqual(match([[1.1],[1.2]],.15),[None,None])

    @requires_scipy
    def test_bad_cost(self):
        with self.assertRaises(ValueError):
            match([[np.nan],[0]],.15)

    def test_seed_requires_texture(self):
        s=dict(xy_openpose18=points())
        with self.assertRaises(ValueError):
            initialize(np.zeros((120,120,3),np.uint8),[s,s])

    def test_checkpoint_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            for indices in ([1],[0,2],[0,0]):
                with self.assertRaises(ValueError):
                    validate_progress(Path(tmp),dict(completed=indices,status='in_progress',files={}))

    def test_checkpoint_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                validate_progress(Path(tmp),dict(completed=[0],status='complete',files={}))

    @requires_scipy
    def test_rejected_match_does_not_update_reference(self):
        states,_,_=self.fixture()
        for i,s in enumerate(states):
            s.update(target='AB'[i],points=[],candidate_index=None,supported_legs=[],seed_only=True)
        frozen=copy.deepcopy([s['reference'] for s in states])
        frame=np.zeros((120,120,3),np.uint8)
        result,_=advance(frame,frame,states,[],'motion_appearance')
        self.assertEqual([s['reference'] for s in result],frozen)
        self.assertTrue(all(s['decision']=='lost' for s in result))
        self.assertTrue(all(s['missed']==0 for s in states))


if __name__=='__main__':
    unittest.main()
