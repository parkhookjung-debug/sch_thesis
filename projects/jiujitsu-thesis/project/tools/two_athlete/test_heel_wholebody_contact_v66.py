"""Contracts for unknown-safe whole-body hypotheses, not empirical pose accuracy."""
import copy
import unittest
import numpy as np
import heel_wholebody_contact_v66 as m


def example():
    poses = []
    for offset in (0, 170):
        xy = np.zeros((133, 2)); scores = np.zeros(133)
        coords = {5:(100,100), 6:(140,100), 7:(120,130), 8:(160,130), 9:(160,160), 10:(180,160),
                  11:(100,180), 12:(140,180), 13:(120,200), 14:(160,200), 15:(160,220), 16:(200,220),
                  19:(170,222), 17:(190,224), 18:(192,224), 22:(210,222), 20:(230,224), 21:(232,224),
                  91:(160,160), 112:(180,160)}
        for j, point in coords.items(): xy[j] = np.asarray(point)+[offset,0]; scores[j] = .9
        for indices in m.HANDS:
            root = indices[3]
            for k, j in enumerate(indices[4:]): xy[j] = xy[root]+[k+1, 3]; scores[j] = .9
        poses.append(dict(xy=xy.tolist(), scores=scores.tolist()))
    # Align one first-slot hand with the other slot's left heel, keeping torso anchors distinct.
    p = poses[0]; p['xy'][7] = [300,190]; p['xy'][9] = [340,222]; p['xy'][91] = [340,222]
    for k, j in enumerate(m.HANDS[0][4:]): p['xy'][j] = [341+k,225]
    people = [dict(xy=p['xy'][:17], scores=p['scores'][:17], detector_score=.9) for p in poses]
    return people, poses


class WholeBodyContracts(unittest.TestCase):
    def test_official_foot_mapping(self):
        self.assertEqual([j[3] for j in m.FEET], [19,22])

    def test_official_hand_mapping(self):
        self.assertEqual([j[3] for j in m.HANDS], [91,112])
        self.assertEqual(m.HANDS[1][4:], (113,117,121,125,129))

    def test_fixed_sampling_without_label_input(self):
        tasks = [dict(source_group=g, index=i) for g in ('b','a') for i in range(10)]
        rows = m.selected(tasks)
        self.assertEqual([r['index'] for r in rows], [0,3,6,9]*2)
        self.assertEqual(rows[0]['source_group'], 'a')

    def test_no_duplicate_sampling(self):
        with self.assertRaises(ValueError): m.selected([dict(source_group='a')]*3)

    def test_no_force_two(self):
        people, _ = example()
        self.assertFalse(m.automatic_boxes(people[:1])['available'])
        self.assertFalse(m.automatic_boxes([])['available'])

    def test_deduplication_retains_two(self):
        people, _ = example()
        r = m.automatic_boxes([*people, copy.deepcopy(people[0])])
        self.assertTrue(r['available']); self.assertEqual(r['kept_indices'], [0,1])

    def test_extra_distinct_person_not_forced(self):
        people, _ = example(); third = copy.deepcopy(people[0])
        third['xy'] = (np.asarray(third['xy'])+[0,70]).tolist()
        self.assertFalse(m.automatic_boxes([*people,third])['available'])

    def test_automatic_boxes_clipped(self):
        people, _ = example(); r = m.automatic_boxes(people)
        self.assertTrue(r['available'])
        for x1,y1,x2,y2 in r['boxes']:
            self.assertTrue(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360)

    def test_insufficient_body_anchors_unknown(self):
        people, _ = example(); people[0]['scores'] = [0.]*17
        self.assertEqual(m.automatic_boxes(people)['reason'], 'insufficient_body_anchors')

    def test_bad_shape_rejected(self):
        with self.assertRaises(ValueError): m.valid_points(np.zeros((17,2)),np.zeros(17))

    def test_nonfinite_outside_low_score_unavailable(self):
        xy = np.ones((133,2))*20; s = np.ones(133)*.9
        xy[0] = [640,10]; xy[1] = [np.nan,10]; s[2] = .49
        _, valid = m.valid_points(xy,s)
        self.assertFalse(valid[:3].any()); self.assertTrue(valid[3:].all())

    def test_torso_matching_is_not_owner_truth(self):
        people, poses = example(); r = m.diagnostics(people,poses)
        self.assertTrue(all(x['consistent'] for x in r['torso']))
        self.assertFalse(r['physical_identity_verified']); self.assertIsNone(r['contact_label'])

    def test_swapped_torso_rejected(self):
        people, poses = example(); r = m.diagnostics(people,list(reversed(poses)))
        self.assertFalse(any(x['consistent'] for x in r['torso']))
        self.assertFalse(r['gated_candidates']); self.assertEqual(r['geometry_status'],'unknown')

    def test_missing_comparator_torso_rejected(self):
        people, poses = example()
        for j in (5,6,11,12): people[1]['scores'][j] = 0
        r = m.diagnostics(people,poses)
        self.assertFalse(r['torso'][0]['consistent'])

    def test_hand_root_disconnection_rejected(self):
        _, poses = example(); xy,v = m.valid_points(poses[0]['xy'],poses[0]['scores'])
        xy[91] += [20,0]; self.assertIsNone(m.hand(xy,v,m.HANDS[0]))

    def test_too_few_palm_bases_rejected(self):
        _, poses = example(); xy,v = m.valid_points(poses[0]['xy'],poses[0]['scores'])
        v[list(m.HANDS[0][4:7])] = False; self.assertIsNone(m.hand(xy,v,m.HANDS[0]))

    def test_degenerate_shank_rejected(self):
        _, poses = example(); xy,v = m.valid_points(poses[0]['xy'],poses[0]['scores'])
        xy[15] = xy[13]; self.assertIsNone(m.foot(xy,v,m.FEET[0]))

    def test_unconnected_heel_rejected(self):
        _, poses = example(); xy,v = m.valid_points(poses[0]['xy'],poses[0]['scores'])
        xy[19] += [100,0]; self.assertIsNone(m.foot(xy,v,m.FEET[0]))

    def test_missing_toes_rejected(self):
        _, poses = example(); xy,v = m.valid_points(poses[0]['xy'],poses[0]['scores'])
        v[[17,18]] = False; self.assertIsNone(m.foot(xy,v,m.FEET[0]))

    def test_compatible_candidate_not_semantic_label(self):
        people, poses = example(); r = m.diagnostics(people,poses)
        self.assertTrue(r['raw_candidates']); self.assertTrue(r['gated_candidates'])
        self.assertFalse(r['semantic_contact_verified']); self.assertIsNone(r['contact_label'])

    def test_duplicate_heel_ambiguity_abstains(self):
        people, poses = example(); poses[0]['xy'][22] = poses[1]['xy'][19]
        r = m.diagnostics(people,poses)
        self.assertTrue(r['duplicate_heel_pairs']); self.assertFalse(r['gated_candidates'])

    def test_low_heel_confidence_unknown_not_negative(self):
        people, poses = example()
        for p in poses:
            p['scores'][19] = 0.; p['scores'][22] = 0.
        r = m.diagnostics(people,poses)
        self.assertEqual(r['geometry_status'],'unknown'); self.assertIsNone(r['contact_label'])

    def test_frame_local_slots_contract(self):
        self.assertFalse(m.METHOD['temporal_tracking']); self.assertFalse(m.METHOD['manual_boxes'])
        self.assertFalse(m.METHOD['label_inputs']); self.assertEqual(m.METHOD['training_steps'],0)

    def test_unavailable_box_cache_cannot_contain_pose(self):
        t = dict(boxes=dict(available=False))
        with self.assertRaises(ValueError): m.validate_record(t,dict(task=t,poses=[{}],diagnostics=None))


if __name__ == '__main__': unittest.main()
