import copy
import unittest
from test_heel_event_flow_v11 import pair
from test_heel_event_body_v8 import pose
from heel_event_fallback_v12 import choose,supplementary_geometry,preserve_primary
from heel_event_fallback_analyze_v12 import canonical_geometry,usable_slots


def baseline(selected=True):
    task = dict(key='c_w_0',case='c',frame_time_s=1.,available_s=1.1,image_sha256='abc')
    return dict(task=task,selection=dict(status='pair' if selected else 'unknown',selected_indices=[2,4] if selected else None),
                selected_people=pair() if selected else [],wholebody=[pose(133),pose(133,60)] if selected else None)


def candidate():
    return dict(task=baseline()['task'],tracking=dict(complete_pair=True,pair_people=pair(),
                origins=[dict(scope='native',index=0),dict(scope='roi',slot=1,index=0)],continued=True,generation=3),
                wholebody=[pose(133),pose(133,60)],transported_measurements=0)


class FallbackTests(unittest.TestCase):
    def test_baseline_wins_even_when_supplementary_malformed(self):
        self.assertEqual(choose(baseline(),{'bad':True})['scope'],'baseline_preserved')

    def test_baseline_arrays_and_selection_exact(self):
        b = baseline()
        result = choose(b,candidate())
        for k in ('task','selection','selected_people','wholebody'):
            self.assertEqual(result[k],b[k])

    def test_output_mutation_cannot_modify_inputs(self):
        b = baseline()
        before = copy.deepcopy(b)
        result = choose(b,candidate())
        result['selected_people'][0]['xy'][5][0] += 99
        self.assertEqual(b,before)

    def test_unknown_stays_unknown_without_candidate(self):
        result = choose(baseline(False),None)
        self.assertEqual(result['selected_people'],[])
        self.assertIsNone(result['wholebody'])

    def test_partial_does_not_force_two(self):
        c = candidate()
        c['tracking']['complete_pair'] = False
        c['tracking']['pair_people'] = []
        self.assertEqual(choose(baseline(False),c)['scope'],'unknown')

    def test_native_only_reranking_not_fallback(self):
        c = candidate()
        c['tracking']['origins'] = [dict(scope='native',index=0),dict(scope='native',index=1)]
        self.assertEqual(choose(baseline(False),c)['scope'],'unknown')

    def test_current_roi_pair_added(self):
        c = candidate()
        result = choose(baseline(False),c)
        self.assertEqual(result['scope'],'current_roi_fallback')
        self.assertEqual(result['selected_people'],c['tracking']['pair_people'])
        self.assertEqual(result['wholebody'],c['wholebody'])
        self.assertFalse(result['physical_identity_verified'])

    def test_indices_not_misrepresented_as_native(self):
        result = choose(baseline(False),candidate())
        self.assertEqual(result['selected_indices_namespace'],'supplementary_pair_order_not_native_indices')

    def test_wrong_availability_rejected(self):
        c = candidate()
        c['task']['available_s'] = 2
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_wrong_frame_rejected(self):
        c = candidate()
        c['task']['key'] = 'other'
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_transported_pose_rejected(self):
        c = candidate()
        c['tracking']['pair_people'][0]['search_only'] = True
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_transported_count_rejected(self):
        c = candidate()
        c['transported_measurements'] = 1
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_wrong_wholebody_contract_rejected(self):
        c = candidate()
        c['wholebody'] = []
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_wrong_pose_shape_rejected(self):
        c = candidate()
        c['tracking']['pair_people'][0]['xy'] = [[1,2]]
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_invalid_origin_rejected(self):
        c = candidate()
        c['tracking']['origins'][0] = dict(scope='manual')
        with self.assertRaises(ValueError):
            choose(baseline(False),c)

    def test_isolated_ids_and_velocity(self):
        c = candidate()
        extra = supplementary_geometry(choose(baseline(False),c),c)
        self.assertFalse(extra['body']['continued'])
        self.assertFalse(extra['shares_primary_ids'])
        self.assertTrue(all(m['projected_velocity'] is None for m in extra['guarded']['measurements']))
        self.assertTrue(all(m['target_candidate_track'].startswith('aux_v12/') for m in extra['guarded']['measurements']))

    def test_native_geometry_not_replaced(self):
        c = candidate()
        self.assertIsNone(supplementary_geometry(choose(baseline(),c),c))

    def test_primary_row_deepcopy_exact(self):
        primary = dict(guarded=dict(measurements=[dict(usable=True,projected_velocity=123)]),continued=True)
        result = preserve_primary(primary,{'unknown':True})
        self.assertEqual(result['primary'],primary)
        self.assertFalse(result['primary_state_modified'])
        result['primary']['guarded']['measurements'][0]['usable'] = False
        self.assertTrue(primary['guarded']['measurements'][0]['usable'])

    def test_no_notifications_or_shared_ids(self):
        result = preserve_primary({'unknown':True},None)
        self.assertFalse(result['ids_merged'])
        self.assertEqual(result['notifications'],[])

    def test_source_tracking_not_mutated_by_isolation(self):
        c = candidate()
        before = copy.deepcopy(c)
        supplementary_geometry(choose(baseline(False),c),c)
        self.assertEqual(c,before)

    def test_semantic_comparison_ignores_generation_name_only(self):
        row = dict(upper_pair=dict(status='geometry_only_unverified',continued=True,detection_order=[0,1]),
                   guarded=dict(measurements=[dict(target_candidate_track='c:g0:T0',side_unverified='left',
                       usable=True,projected_knee_interior_deg=110,projected_shank_foot_axis_deg=80,projected_velocity=None)]))
        renamed = copy.deepcopy(row)
        renamed['guarded']['measurements'][0]['target_candidate_track'] = 'c:g999:T0'
        self.assertEqual(canonical_geometry(row,[2,4]),canonical_geometry(renamed,[2,4]))

    def test_semantic_comparison_detects_slot_mapping_change(self):
        row = dict(upper_pair=dict(status='geometry_only_unverified',continued=True,detection_order=[0,1]),guarded=dict(measurements=[]))
        swapped = copy.deepcopy(row)
        swapped['upper_pair']['detection_order'] = [1,0]
        self.assertNotEqual(canonical_geometry(row,[2,4]),canonical_geometry(swapped,[2,4]))

    def test_semantic_comparison_detects_velocity_change(self):
        row = dict(upper_pair=dict(status='geometry_only_unverified',continued=True,detection_order=[0,1]),
                   guarded=dict(measurements=[dict(target_candidate_track='c:g0:T0',side_unverified='left',
                       usable=True,projected_knee_interior_deg=110,projected_shank_foot_axis_deg=80,projected_velocity=None)]))
        changed = copy.deepcopy(row)
        changed['guarded']['measurements'][0]['projected_velocity'] = dict(projected_knee_deg_per_s=3)
        self.assertNotEqual(canonical_geometry(row,[2,4]),canonical_geometry(changed,[2,4]))

    def test_usable_slot_is_native_candidate_not_track_name(self):
        signature = dict(measurements=[dict(native_index=4,side='left',usable=True),dict(native_index=2,side='right',usable=False)])
        self.assertEqual(usable_slots(signature),{(4,'left')})


if __name__=='__main__':
    unittest.main()
