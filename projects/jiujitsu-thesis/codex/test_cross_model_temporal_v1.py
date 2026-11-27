import unittest
import numpy as np
import cross_model_temporal_v1 as c


def people():
    xy = np.zeros((2, 17, 2), float)
    xy[0] = [100, 100]; xy[1] = [400, 100]
    xy[:, 5, 0] -= 20; xy[:, 6, 0] += 20
    xy[:, 13:17, 1] = [170, 190, 220, 240]
    return xy, np.ones((2, 17))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.xy, self.scores = people()
        self.rtmo = [dict(xy=p.tolist(), scores=s.tolist()) for p, s in zip(self.xy, self.scores)]
        self.pm = dict(xy=self.xy.tolist(), fields={k:self.scores.tolist() for k in ('keypoints_probs','keypoints_visible')})
        self.old = dict(video_id='a', clip='x', shot=0, frame=1, pts_s=0.)
        self.new = dict(self.old, frame=2, pts_s=.1)
        self.flow = np.zeros((360, 640, 2), np.float32)

    def test_identity_match(self):
        self.assertEqual(c.cross(self.rtmo, self.pm)['association']['mapping'], [0,1])

    def test_swapped_model_rows(self):
        p = dict(self.pm, xy=self.xy[::-1].tolist())
        r = c.cross(self.rtmo, p)
        self.assertEqual(r['association']['mapping'], [1,0])
        self.assertEqual(len(r['points']), 8)

    def test_duplicate_upper_abstains(self):
        xy = self.xy.copy(); xy[1] = xy[0]
        self.assertIsNone(c.cross(self.rtmo, dict(self.pm,xy=xy.tolist()))['association']['mapping'])

    def test_one_upper_point_insufficient(self):
        s = self.scores.copy(); s[:,5:7] = 0
        pm = dict(self.pm, fields={k:s.tolist() for k in self.pm['fields']})
        self.assertFalse(c.cross(self.rtmo,pm)['points'])

    def test_lower_disagreement_not_averaged(self):
        xy = self.xy.copy(); xy[0,13,0] += 30
        r = c.cross(self.rtmo,dict(self.pm,xy=xy.tolist()))
        self.assertEqual(len(r['points']),7)
        self.assertIn('models_disagree',r['decisions'][0]['reasons'])

    def test_accepted_coordinate_is_current_pm(self):
        xy = self.xy.copy(); xy[:,13:,0] += 5
        r = c.cross(self.rtmo,dict(self.pm,xy=xy.tolist()))
        self.assertEqual(r['points'][0]['xy'],xy[0,13].tolist())

    def test_named_duplicate_withheld(self):
        xy = self.xy.copy(); xy[1,13] = xy[0,13]
        r = c.cross(self.rtmo,dict(self.pm,xy=xy.tolist()))
        self.assertEqual(len(r['points']),6)

    def test_nonfinite_unavailable(self):
        xy = self.xy.copy(); xy[0,13] = np.nan
        self.assertEqual(len(c.cross(self.rtmo,dict(self.pm,xy=xy.tolist()))['points']),7)

    def test_outside_unavailable(self):
        xy = self.xy.copy(); xy[0,13,0] = 640
        self.assertEqual(len(c.cross(self.rtmo,dict(self.pm,xy=xy.tolist()))['points']),7)

    def test_visibility_not_presence(self):
        s = self.scores.copy(); s[0,13]=.1
        pm = dict(self.pm,fields=dict(self.pm['fields'],keypoints_visible=s.tolist()))
        self.assertEqual(len(c.cross(self.rtmo,pm)['points']),7)

    def temporal(self, new=None, old_points=None, current_points=None, backward=None, rtmo=None):
        points = c.cross(self.rtmo,self.pm)['points']
        return c.temporal(self.old,new or self.new,self.rtmo,rtmo or self.rtmo,
            points if old_points is None else old_points, points if current_points is None else current_points,
            self.flow,self.flow if backward is None else backward)

    def test_zero_flow_support(self): self.assertEqual(len(self.temporal()['points']),8)

    def test_swapped_current_rows(self):
        pts = c.cross(self.rtmo,self.pm)['points']
        pts = [dict(p,owner=1-p['owner']) for p in pts]
        r=self.temporal(rtmo=self.rtmo[::-1],current_points=pts)
        self.assertEqual(r['association']['mapping'],[1,0]); self.assertEqual(len(r['points']),8)

    def test_future_and_gap_and_cut_and_source_reset(self):
        for changes in (dict(pts_s=-1.),dict(pts_s=.26),dict(shot=1),dict(video_id='b'),dict(clip='y'),dict(frame=1)):
            self.assertFalse(self.temporal(new=dict(self.new,**changes))['points'])

    def test_flow_only_never_fills(self): self.assertFalse(self.temporal(current_points=[])['points'])

    def test_missing_prior_abstains(self): self.assertFalse(self.temporal(old_points=[])['points'])

    def test_fb_failure_abstains(self):
        backward=self.flow.copy();backward[:,:,0]=10
        self.assertFalse(self.temporal(backward=backward)['points'])

    def test_no_accuracy_claim(self):
        for p in self.temporal()['points']:
            self.assertFalse(p['measurement_eligible']);self.assertFalse(p['identity_verified'])
            self.assertFalse(p['propagated_only']);self.assertTrue(p['current_model_candidate'])

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):c.valid(self.xy[0],self.scores,.3)


if __name__=='__main__': unittest.main()
