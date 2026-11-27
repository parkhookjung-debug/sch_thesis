import copy
import json
import unittest
import numpy as np
from test_heel_event_body_v8 import pose
from heel_event_flow_v11 import query, match_queries, search_box, flow_valid, TemporalQueries, body_context, fingerprint, transport


def person(offset=0):
    p = pose(offset=offset)
    p.update(box_xyxy=[70+offset, 35, 180+offset, 245], detector_score=.8)
    return p


def pair(offset=0):
    return [person(offset), person(offset+60)]


def step(tracker, people, time_s):
    tracker.begin(time_s, lambda q:(q, dict(lk_calls=0)))
    return tracker.finish(people, time_s)


class FlowTests(unittest.TestCase):
    def test_queries_exclude_lower_measurements(self):
        q = query(person())
        self.assertTrue(q['search_only'])
        self.assertEqual(q['scores'][13:17], [0., 0., 0., 0.])

    def test_exact_and_reversed_match(self):
        qs = [query(p) for p in pair()]
        self.assertEqual(match_queries(qs, pair())['indices'], [0,1])
        self.assertEqual(match_queries(qs, pair()[::-1])['indices'], [1,0])

    def test_single_current_person_no_force(self):
        self.assertEqual(match_queries([query(p) for p in pair()], [person()])['indices'], [0,None])

    def test_duplicate_alternative_abstains(self):
        result = match_queries([query(p) for p in pair()], [person(),person(),person(60)])
        self.assertEqual(result['indices'], [None,2])

    def test_missing_hip_not_match(self):
        p = person()
        p['scores'][11] = p['scores'][12] = 0
        self.assertEqual(match_queries([query(p),query(person(60))], pair())['indices'], [None,None])

    def test_far_candidate_not_match(self):
        self.assertEqual(match_queries([query(p) for p in pair()], pair(200))['indices'], [None,None])

    def test_seed_without_image_x_separation(self):
        people = pair()
        people[1]['xy'] = [[x-60,y+50] for x,y in people[1]['xy']]
        tracker = TemporalQueries('memory_native')
        self.assertTrue(step(tracker, people, 0)['complete_pair'])

    def test_partial_is_not_pair(self):
        tracker = TemporalQueries('memory_native')
        step(tracker,pair(),0)
        record = step(tracker,[person()],.32)
        self.assertEqual(len(record['observed_people']),1)
        self.assertEqual(record['pair_people'],[])
        self.assertEqual(body_context(record,.32)['rows'],[])

    def test_reacquired_not_continued_contact(self):
        tracker = TemporalQueries('memory_native')
        step(tracker,pair(),0)
        step(tracker,[person()],.32)
        r = step(tracker,pair(),.64)
        self.assertTrue(r['complete_pair'])
        self.assertFalse(r['continued'])
        self.assertTrue(step(tracker,pair(),.96)['continued'])

    def test_expiry_starts_new_generation(self):
        tracker = TemporalQueries('memory_native')
        step(tracker,pair(),0)
        step(tracker,[person()],.32)
        step(tracker,[person()],.64)
        r = step(tracker,pair(),.96)
        self.assertTrue(r['initialized'])
        self.assertEqual(r['generation'],1)

    def test_gap_resets(self):
        tracker = TemporalQueries('memory_native')
        step(tracker,pair(),0)
        self.assertFalse(step(tracker,pair(),1)['continued'])

    def test_nonmonotone_rejected(self):
        tracker = TemporalQueries('memory_native')
        step(tracker,pair(),0)
        with self.assertRaises(ValueError):
            tracker.begin(0)

    def test_snapshot_continuation(self):
        tracker = TemporalQueries('memory_native')
        first = step(tracker,pair(),0)
        clone = TemporalQueries('memory_native')
        clone.restore(json.loads(json.dumps(first['state'])))
        self.assertEqual(step(tracker,pair()[::-1],.32),step(clone,pair()[::-1],.32))

    def test_wrong_arm_snapshot_rejected(self):
        with self.assertRaises(ValueError):
            TemporalQueries('flow_roi').restore(TemporalQueries('memory_native').state)

    def test_roi_matches_current_detected_pose(self):
        tracker = TemporalQueries('flow_roi')
        step(tracker,pair(),0)
        tracker.begin(.32,lambda q:(q,dict(lk_calls=0)))
        r = tracker.finish([person()],.32,roi_people=[[],[person(60)]])
        self.assertTrue(r['complete_pair'])
        self.assertEqual(r['origins'][1]['scope'],'roi')
        self.assertEqual(r['pair_people'][1],person(60))

    def test_empty_roi_never_fills_person(self):
        tracker = TemporalQueries('flow_roi')
        step(tracker,pair(),0)
        tracker.begin(.32,lambda q:(q,dict(lk_calls=0)))
        self.assertFalse(tracker.finish([person()],.32,roi_people=[[],[]])['complete_pair'])

    def test_input_unchanged(self):
        people = pair()
        original = copy.deepcopy(people)
        step(TemporalQueries('memory_native'),people,0)
        self.assertEqual(people,original)

    def test_search_box_clipped(self):
        q = query(person())
        q['box_xyxy'] = [0,0,640,360]
        self.assertEqual(search_box(q),[0,0,640,360])

    def test_flow_filters(self):
        old = np.asarray([[100,100]]*5,float)
        new = old+2
        back = old.copy()
        back[1] += 3
        new[2] = [-1,20]
        status = [1,1,1,0,1]
        self.assertEqual(flow_valid(old,new,back,status,[1]*5,[0,0,0,0,21]).tolist(),[True,False,False,False,False])

    def test_nan_flow_rejected(self):
        self.assertFalse(flow_valid([[100,100]],[[float('nan'),100]],[[100,100]],[1],[1],[0])[0])

    def test_bad_flow_shape_rejected(self):
        with self.assertRaises(ValueError):
            flow_valid([1,2],[[1,2]],[[1,2]],[1],[1],[0])

    def test_context_uses_observed_lower_only(self):
        tracker = TemporalQueries('memory_native')
        r = step(tracker,pair(),0)
        self.assertEqual(body_context(r,0)['detection_order'],[0,1])
        self.assertEqual(len(body_context(r,0)['rows']),4)
        self.assertFalse(r['physical_identity_verified'])

    def test_fingerprint_json_stable(self):
        state = step(TemporalQueries('memory_native'),pair(),0)['state']
        self.assertEqual(fingerprint(state),fingerprint(json.loads(json.dumps(state))))

    def test_actual_lk_translation(self):
        import cv2
        p = query(person())
        gray = np.zeros((360,640),np.uint8)
        for x,y in np.asarray(p['xy'])[[5,6,11,12]]:
            cv2.rectangle(gray,(int(x)-5,int(y)-5),(int(x)+5,int(y)+5),200,-1)
        shifted = cv2.warpAffine(gray,np.float32([[1,0,3],[0,1,2]]),(640,360))
        frames = [dict(gray=gray,time_s=0,native_index=0),dict(gray=shifted,time_s=.05,native_index=1)]
        result, diagnostic = transport(p,frames)
        self.assertEqual(diagnostic['valid_upper_points'],4)
        np.testing.assert_allclose(np.asarray(result['xy'])[[5,6,11,12]]-np.asarray(p['xy'])[[5,6,11,12]],
                                   np.tile([3,2],(4,1)),atol=.3)
        self.assertEqual(result['scores'][13:17],[0.,0.,0.,0.])

    def test_native_frame_gap_invalidates_flow_queries(self):
        frames = [dict(gray=np.zeros((360,640),np.uint8),time_s=0,native_index=0),
                  dict(gray=np.zeros((360,640),np.uint8),time_s=.2,native_index=1)]
        result, diagnostic = transport(query(person()),frames)
        self.assertEqual(diagnostic['lk_calls'],0)
        self.assertEqual(diagnostic['valid_upper_points'],0)

    def test_textureless_patch_not_observation(self):
        gray = np.zeros((360,640),np.uint8)
        frames = [dict(gray=gray,time_s=0,native_index=0),dict(gray=gray,time_s=.05,native_index=1)]
        result, diagnostic = transport(query(person()),frames)
        self.assertEqual(diagnostic['valid_upper_points'],0)
        self.assertTrue(result['search_only'])


if __name__=='__main__':
    unittest.main()
