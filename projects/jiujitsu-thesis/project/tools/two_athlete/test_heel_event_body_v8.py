import unittest
import numpy as np
from heel_event_body_v8 import angle,points,aligned,limb,hand_points,relations,derivative


def pose(count=17,offset=0):
    xy=np.full((count,2),[100.+offset,100.]);s=np.ones(count)
    xy[5]=[100+offset,60];xy[6]=[130+offset,60];xy[11]=[100+offset,140];xy[12]=[130+offset,140]
    xy[13]=[100+offset,180];xy[15]=[100+offset,220];xy[14]=[130+offset,180];xy[16]=[130+offset,220]
    if count==133:
        for heel,a,b in ((19,17,18),(22,20,21)):xy[heel]=[100+offset,220];xy[a]=[120+offset,220];xy[b]=[120+offset,225]
        xy[91:133]=[100+offset,100]
    return dict(xy=xy.tolist(),scores=s.tolist())


def pair_fixture():
    body=[pose(),pose(offset=60)];whole=[pose(133),pose(133,60)]
    body[0]['xy'][9]=[160,220];whole[0]['xy'][9]=[160,220];whole[0]['xy'][91:112]=[[160,220]]*21
    rows=[dict(actor_track=f'g0:T{a}',target_track=f'g0:T{1-a}',side_unverified=s,leg_distance_torso=.75)
          for a in (0,1) for s in ('left','right')]
    context=dict(status='geometry_only_unverified',detection_order=[0,1],torso_scale_px=80,rows=rows,continued=True)
    return context,body,whole


class BodyTests(unittest.TestCase):
    def test_straight_angle(self):self.assertEqual(angle([0,-1],[0,1]),180)
    def test_right_angle(self):self.assertEqual(angle([1,0],[0,1]),90)
    def test_zero_vector(self):self.assertIsNone(angle([0,0],[0,1]))
    def test_wrong_shape(self):
        with self.assertRaises(ValueError):points(pose(),133)
    def test_low_score_unknown(self):
        p=pose();p['scores'][15]=.1;self.assertFalse(points(p,17)[1][15])
    def test_outside_unknown(self):
        p=pose();p['xy'][15]=[-1,2];self.assertFalse(points(p,17)[1][15])
    def test_alignment_agreement(self):self.assertTrue(aligned(pose(),pose(133),pose(offset=150),80)['usable'])
    def test_alignment_wrong_owner(self):self.assertFalse(aligned(pose(),pose(133,150),pose(offset=150),80)['usable'])
    def test_alignment_ambiguity(self):self.assertFalse(aligned(pose(),pose(133),pose(offset=1),80)['usable'])
    def test_leg_usable_is_not_verified(self):
        r=limb(pose(),pose(133),'left',80);self.assertTrue(r['usable']);self.assertFalse(r['anatomy_verified'])
    def test_heel_missing(self):
        p=pose(133);p['scores'][19]=.1;self.assertFalse(limb(pose(),p,'left',80)['usable'])
    def test_disagreement(self):
        p=pose(133);p['xy'][13]=[200,180];self.assertFalse(limb(pose(),p,'left',80)['usable'])
    def test_hand_usable(self):self.assertEqual(len(hand_points(pose(),pose(133),'left',80)),21)
    def test_hand_missing(self):
        p=pose(133);p['scores'][91:112]=[.1]*21;self.assertEqual(hand_points(pose(),p,'left',80),[])
    def test_person_count_abstention(self):
        self.assertEqual(relations(dict(status='unknown_person_count'),[],None,'case')['rows'],[])
    def test_derivative_missing(self):self.assertIsNone(derivative(None,dict(usable=True),1))
    def test_derivative_gap(self):self.assertIsNone(derivative(dict(time_s=0,usable=True),dict(usable=True),1))
    def test_derivative_is_projected(self):
        a=dict(usable=True,projected_knee_interior_deg=100,projected_shank_foot_axis_deg=90)
        r=derivative(dict(a,time_s=0),dict(a,projected_knee_interior_deg=110),.2)
        self.assertAlmostEqual(r['projected_knee_deg_per_s'],50);self.assertFalse(r['clinical_angular_velocity'])
    def test_relation_proximity_is_not_contact(self):
        context,body,whole=pair_fixture();result=relations(context,body,whole,'c')
        self.assertTrue(result['rows'][0]['hand_heel_continued_proxy'])
        self.assertFalse(result['rows'][0]['physical_contact_verified'])
        self.assertEqual(result['rows'][0]['target_candidate_track'],'c:g0:T1')
    def test_reordered_detection_preserves_local_mapping(self):
        context,body,whole=pair_fixture();expected=relations(context,body,whole,'c')
        context['detection_order']=[1,0]
        actual=relations(context,body[::-1],whole[::-1],'c')
        self.assertEqual(actual,expected)
    def test_missing_heel_never_becomes_negative_contact(self):
        context,body,whole=pair_fixture();whole[1]['scores'][19]=.1
        result=relations(context,body,whole,'c')
        self.assertIsNone(result['rows'][0]['hand_heel_static_proxy'])


if __name__=='__main__':unittest.main()
