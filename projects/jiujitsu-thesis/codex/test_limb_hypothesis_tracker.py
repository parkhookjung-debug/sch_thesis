import copy
import unittest
from unittest.mock import patch

import numpy as np

from limb_hypothesis_tracker import LimbHypothesisTracker, LimbSettings, SIDES, image_prior
from upper_hypothesis_groups import group_candidates
from upper_sequence_tracker import UpperTracker


def person(x=100):
    xy = [[x+20., 110.] for _ in range(17)]
    xy[0], xy[5], xy[6] = [x+20.,65.], [x,90.], [x+40.,90.]
    for j, p in zip((11,13,15,12,14,16), ((20,130),(30,175),(60,210),(55,130),(70,160),(100,210))):
        xy[j] = [x+p[0],float(p[1])]
    return dict(xy=xy, scores=[.9]*17)


class Harness:
    def __init__(self, image_motion=False):
        self.upper = UpperTracker()
        self.limb = LimbHypothesisTracker(LimbSettings(image_motion=image_motion))
        self.gray = np.zeros((360,640), np.uint8)

    def step(self, people, pts, shot=0):
        groups = group_candidates(people,640,360)['groups']
        upper = self.upper.step(groups,640,360,pts,shot)
        return self.limb.step(people,groups,upper,self.gray,pts,shot)

    def prime(self):
        for t in (0., .1, .2):
            out = self.step([person()], t)
        return out


class LimbTests(unittest.TestCase):
    def test_candidate_filter_abstains_without_mutating_original(self):
        h = Harness(); original = [person()]; before = copy.deepcopy(original)
        h.limb.candidate_filter = lambda side, c: side == 'right'
        for t in (0., .1, .2): out = h.step(original, t)
        self.assertFalse(out['rows'][0]['limbs'][0]['points'])
        self.assertEqual(out['rows'][0]['limbs'][0]['surface_rejected_candidates'], 1)
        self.assertTrue(out['rows'][0]['limbs'][1]['points'])
        self.assertEqual(original, before)

    def test_filter_contract(self):
        with self.assertRaises(ValueError): LimbHypothesisTracker(candidate_filter=1)
        h = Harness(); h.limb.candidate_filter = lambda side, c: 'true'
        with self.assertRaises(ValueError): h.step([person()], 0.)

    def test_confirmed_output_is_current_single_source(self):
        h = Harness();out = h.prime()
        for limb in out['rows'][0]['limbs']:
            self.assertEqual(limb['status'],'current_chain_unverified')
            for point in limb['points']:
                self.assertEqual(point['xy'],person()['xy'][point['joint']])
            self.assertEqual(limb['selected_source_index'],0)
            self.assertFalse(limb['measurement_eligible'])
            self.assertFalse(limb['identity_verified'])

    def test_tentative_bootstrap_does_not_emit_joints(self):
        out = Harness().step([person()],0.)
        self.assertTrue(all(not l['points'] for l in out['rows'][0]['limbs']))

    def test_competing_source_can_replace_upper_representative(self):
        h = Harness();h.prime()
        wrong, right = person(), person()
        wrong['scores'][0] = wrong['scores'][5] = wrong['scores'][6] = .99
        for j in SIDES['left']:
            wrong['xy'][j][0] += 50
        out = h.step([wrong,right],.3)['rows'][0]['limbs'][0]
        self.assertEqual(out['selected_source_index'],1)
        self.assertEqual(out['cluster_count'],2)
        self.assertEqual([p['xy'] for p in out['points']],[right['xy'][j] for j in SIDES['left']])

    def test_initial_conflict_without_history_withheld(self):
        a,b=person(),person()
        for j in SIDES['left']:b['xy'][j][0]+=50
        out=Harness().step([a,b],0.)['rows'][0]['limbs'][0]
        self.assertEqual(out['status'],'no_unambiguous_history')
        self.assertEqual(out['points'],[])

    def test_equal_temporal_alternatives_withheld(self):
        h=Harness();h.prime()
        a,b=person(),person()
        for j in SIDES['left']:
            a['xy'][j][0]-=10;b['xy'][j][0]+=10
        out=h.step([a,b],.3)['rows'][0]['limbs'][0]
        self.assertEqual(out['status'],'motion_or_alternative_ambiguous')
        self.assertEqual(out['points'],[])

    def test_partial_knee_ankle_survives_without_hip_angle(self):
        h=Harness();p=person();p['scores'][11]=.1
        for t in (0.,.1,.2):out=h.step([p],t)['rows'][0]['limbs'][0]
        self.assertTrue(out['partial'])
        self.assertEqual([p['joint'] for p in out['points']],[13,15])
        self.assertIsNone(out['projected_knee_angle_deg'])
        self.assertIsNotNone(out['shank_orientation_deg'])

    def test_missing_knee_is_not_generated(self):
        h=Harness();h.prime();p=person();p['scores'][13]=.1
        out=h.step([p],.3)['rows'][0]['limbs'][0]
        self.assertEqual(out['status'],'no_current_knee_ankle_chain')
        self.assertEqual(out['points'],[])
        self.assertEqual(h.step([person()],.4)['rows'][0]['limbs'][0]['points'],[])

    def test_motion_outlier_withheld_without_coordinate_smoothing(self):
        h=Harness();h.prime();p=person()
        for j in SIDES['left']:p['xy'][j][0]+=70
        out=h.step([p],.3)['rows'][0]['limbs'][0]
        self.assertEqual(out['points'],[])

    def test_gap_resets_confirmation(self):
        h=Harness();h.prime()
        out=h.step([person()],.6)['rows'][0]['limbs'][0]
        self.assertEqual(out['status'],'bootstrap_tentative')

    def test_shot_resets_even_if_geometry_unchanged(self):
        h=Harness();h.prime();out=h.step([person()],.3,1)
        self.assertTrue(out['shot_reset'])
        self.assertTrue(all(not l['points'] for l in out['rows'][0]['limbs']))

    def test_shared_chain_across_people_is_withheld_for_both(self):
        h=Harness();a,b=person(),person(300)
        for j in SIDES['left']:b['xy'][j]=a['xy'][j][:]
        for t in (0.,.1,.2):out=h.step([a,b],t)
        self.assertEqual([r['limbs'][0]['status'] for r in out['rows']],['shared_chain_ambiguous']*2)

    def test_left_right_same_chain_withheld(self):
        h=Harness();p=person()
        for a,b in zip(SIDES['left'],SIDES['right']):p['xy'][b]=p['xy'][a][:]
        out=h.step([p],0.)
        self.assertTrue(all(l['status']=='shared_chain_ambiguous' for l in out['rows'][0]['limbs']))

    def test_image_motion_guides_selection_but_never_becomes_output(self):
        h=Harness(True);h.prime();p=person()
        for j in SIDES['left']:p['xy'][j][0]+=25
        def shifted(previous,current,points):
            return {j:[xy[0]+24,xy[1]] for j,xy in points.items()},False
        with patch('limb_hypothesis_tracker.image_prior',side_effect=shifted):
            out=h.step([p],.3)['rows'][0]['limbs'][0]
        self.assertEqual(out['status'],'current_chain_unverified')
        self.assertEqual([x['xy'] for x in out['points']],[p['xy'][j] for j in SIDES['left']])

    def test_failed_image_correspondence_withheld(self):
        h=Harness(True);h.prime()
        with patch('limb_hypothesis_tracker.image_prior',return_value=({},False)):
            out=h.step([person()],.3)['rows'][0]['limbs'][0]
        self.assertEqual(out['status'],'image_correspondence_unavailable')
        self.assertEqual(out['points'],[])

    def test_actual_lk_translation(self):
        rng=np.random.default_rng(19)
        gray=rng.integers(0,256,(120,160),dtype=np.uint8)
        current=np.roll(gray,3,axis=1)
        prior,duplicate=image_prior(gray,current,{13:[60.,60.],15:[100.,80.]})
        self.assertFalse(duplicate)
        self.assertEqual(set(prior),{13,15})
        np.testing.assert_allclose(prior[13],[63.,60.],atol=.3)

    def test_inputs_not_mutated_and_prefix_causal(self):
        inputs=[person(),person(102),person(104),person(106)]
        frozen=copy.deepcopy(inputs)
        def run(tail):
            h=Harness()
            return [h.step([p],i*.1) for i,p in enumerate(inputs+tail)]
        self.assertEqual(run([person(110)])[:4],run([person(500)])[:4])
        self.assertEqual(inputs,frozen)

    def test_degenerate_shank_withheld(self):
        p=person();p['xy'][15]=p['xy'][13][:]
        self.assertEqual(Harness().step([p],0.)['rows'][0]['limbs'][0]['candidate_count'],0)

    def test_invalid_time_settings_and_mapping(self):
        h=Harness();h.step([person()],0.)
        with self.assertRaises(ValueError):h.step([person()],0.)
        with self.assertRaises(ValueError):LimbSettings(max_gap_s=float('nan'))
        with self.assertRaises(ValueError):LimbSettings(confirmation_observations=1.5)
        p=person();groups=group_candidates([p],640,360)['groups']
        upper=UpperTracker().step(groups,640,360,0.)
        upper['rows'][0]['source_indices']=[20]
        with self.assertRaises(ValueError):LimbHypothesisTracker().step([p],groups,upper,h.gray,0.)


if __name__=='__main__':unittest.main()
