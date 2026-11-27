import copy
import unittest
import numpy as np
from test_heel_event_flow_v11 import pair
from heel_event_condition_v13 import shared_box,conditions,diagnostics,paired_comparison
from heel_event_condition_analyze_v13 import validate_controls


def prediction(offsets=(0,60)):
    people = pair()
    return dict(xy=[pair(offset)[0]['xy'] for offset in offsets],heatmap_peak=[[1]*17]*2)


def records():
    result = {a:dict(rgb_tensor_sha256=['rgb','rgb'],condition_tensor_sha256=['zero','zero'],
                     condition_xy=np.zeros((2,17,2)).tolist(),condition_valid=np.zeros((2,17),bool).tolist(),
                     prediction=dict(input_sha256=['blank','blank'])) for a in ('blank','own_torso','swapped_torso')}
    result['own_torso']['condition_tensor_sha256'] = ['own0','own1']
    result['own_torso']['prediction']['input_sha256'] = ['full0','full1']
    result['swapped_torso']['condition_tensor_sha256'] = ['own1','own0']
    result['swapped_torso']['prediction']['input_sha256'] = ['full1','full0']
    return result


class ConditionTests(unittest.TestCase):
    def test_shared_union(self):
        self.assertEqual(shared_box(pair()),[70,35,240,245])

    def test_union_clips_image_edges(self):
        people = pair()
        people[0]['box_xyxy'] = [-10,-20,150,200]
        self.assertEqual(shared_box(people),[0,0,240,245])

    def test_wrong_people_count(self):
        with self.assertRaises(ValueError):
            shared_box(pair()[:1])

    def test_only_named_torso_coordinates(self):
        xy,valid = conditions(pair(),'own_torso')
        self.assertEqual(np.flatnonzero(valid[0]).tolist(),[5,6,11,12])
        self.assertFalse(valid[:,13:].any())
        self.assertFalse(xy[:,13:].any())

    def test_face_and_hands_excluded(self):
        xy,valid = conditions(pair(),'own_torso')
        self.assertFalse(valid[:,:5].any())
        self.assertFalse(valid[:,7:11].any())

    def test_blank_is_empty(self):
        xy,valid = conditions(pair(),'blank')
        self.assertFalse(xy.any())
        self.assertFalse(valid.any())

    def test_swap_only_changes_person_rows(self):
        own,ov = conditions(pair(),'own_torso')
        swap,sv = conditions(pair(),'swapped_torso')
        np.testing.assert_array_equal(swap,own[::-1])
        np.testing.assert_array_equal(sv,ov[::-1])

    def test_unknown_arm_rejected(self):
        with self.assertRaises(ValueError):
            conditions(pair(),'future')

    def test_missing_hip_abstains(self):
        people = pair()
        people[0]['scores'][11:13] = [0,0]
        with self.assertRaises(ValueError):
            conditions(people,'own_torso')

    def test_missing_shoulder_abstains(self):
        people = pair()
        people[0]['scores'][5:7] = [0,0]
        with self.assertRaises(ValueError):
            conditions(people,'own_torso')

    def test_transported_prompt_rejected(self):
        people = pair()
        people[0]['search_only'] = True
        with self.assertRaises(ValueError):
            conditions(people,'own_torso')

    def test_inputs_not_mutated(self):
        people = pair()
        before = copy.deepcopy(people)
        conditions(people,'swapped_torso')
        self.assertEqual(people,before)

    def test_prediction_shape_validated(self):
        p = prediction()
        p['xy'] = []
        with self.assertRaises(ValueError):
            diagnostics(p,pair())

    def test_nan_prediction_rejected(self):
        p = prediction()
        p['xy'][0][0][0] = float('nan')
        with self.assertRaises(ValueError):
            diagnostics(p,pair())

    def test_anchor_response_not_verified_owner(self):
        d = diagnostics(prediction(),pair())
        self.assertTrue(all(r['prefers_own_with_margin'] for r in d['upper_anchor_rows']))
        self.assertTrue(all(not r['physical_owner_verified'] for r in d['upper_anchor_rows']))

    def test_source_chain_agreement_not_measurement(self):
        d = diagnostics(prediction(),pair())
        self.assertTrue(all(r['agrees_with_current_rtmo'] for r in d['source_chain_rows']))
        self.assertTrue(all(not r['measurement_eligible'] for r in d['source_chain_rows']))

    def test_shared_lower_joint_flag(self):
        self.assertEqual(diagnostics(prediction((0,0)),pair())['same_named_lower_within_6px'],4)

    def test_counterfactual_swap_equivariance(self):
        p = {'blank':prediction((0,0)),'own_torso':prediction(),'swapped_torso':prediction((60,0))}
        d = paired_comparison(p)
        self.assertEqual(d['swapped_vs_reversed_own_max_difference_px'],0)
        self.assertEqual(d['blank_repeated_slot_max_difference_px'],0)
        self.assertEqual(d['own_vs_swapped_lower_mean_change_px'],60)

    def test_missing_arm_rejected(self):
        with self.assertRaises(ValueError):
            paired_comparison({'blank':prediction()})

    def test_nonpositive_peak_is_not_valid_point(self):
        p = prediction()
        p['heatmap_peak'] = [[0]*17]*2
        self.assertEqual(diagnostics(p,pair())['lower_predicted_in_frame_count'],0)

    def test_all_pixel_controls_validated(self):
        self.assertEqual(validate_controls(records())['same_rgb_slot_checks'],3)

    def test_pair_rgb_difference_rejected(self):
        r = records()
        r['blank']['rgb_tensor_sha256'][1] = 'other'
        with self.assertRaises(ValueError):
            validate_controls(r)

    def test_cross_arm_rgb_difference_rejected(self):
        r = records()
        r['blank']['rgb_tensor_sha256'] = ['other','other']
        with self.assertRaises(ValueError):
            validate_controls(r)

    def test_swap_changes_beyond_prompt_rejected(self):
        r = records()
        r['swapped_torso']['prediction']['input_sha256'][0] = 'changed'
        with self.assertRaises(ValueError):
            validate_controls(r)

    def test_lower_prompt_leak_rejected(self):
        r = records()
        r['own_torso']['condition_valid'][0][13] = True
        with self.assertRaises(ValueError):
            validate_controls(r)


if __name__=='__main__':
    unittest.main()
