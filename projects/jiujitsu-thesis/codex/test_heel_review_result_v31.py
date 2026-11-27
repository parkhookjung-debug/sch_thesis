import copy
import unittest
from heel_interval_v26 import blank, packet_id
from heel_review_result_v31 import confirmed_subset, evaluate, report


def fixture():
    clips = [dict(id=f'case{i}', duration_s=3., draft_segments=[dict(id='a', start_s=0., end_s=3.)]) for i in range(3)]
    p = dict(clips=clips, frames=[], media={}); p['packet_id']=packet_id(p)
    r = blank(p,'1'); r['reviewer_name']='UNIT_TEST_ONLY'
    for i, c in enumerate(clips):
        d=r['clips'][c['id']]; d['scene']='two_target_athletes' if i<2 else 'unreviewed'
        d['segments'][0].update(label='heel_control_visible' if i==0 else 'other_or_none',reviewed=True,
            evidence=['heel_control','leg_control'] if i==0 else [])
    outputs=[dict(id=c['id'],duration_s=3.,predictions=[dict(start_s=0.,end_s=3.,label='heel_control_visible' if i==0 else 'other_or_none')]) for i,c in enumerate(clips)]
    preview=dict(methods=[dict(arm='UNIT_TEST_ONLY',clips=outputs)])
    sources=[dict(id=c['id'],source_group='same' if i<2 else 'different') for i,c in enumerate(clips)]
    return p,r,preview,sources


class PartialTests(unittest.TestCase):
    def test_confirmed_subset_does_not_submit_review(self):
        p,r,_,_=fixture(); before=copy.deepcopy(r); included,excluded=confirmed_subset(p,r)
        self.assertEqual(len(included),2); self.assertEqual(len(excluded),1); self.assertEqual(r,before)
        self.assertFalse(r['submitted'])
    def test_partial_scope_explicit_and_denominator_not_whole_packet(self):
        a=evaluate(*fixture()); self.assertFalse(a['full_review_submitted'])
        self.assertEqual(a['included_seconds'],6.); self.assertEqual(a['whole_packet_seconds'],9.)
        self.assertEqual(a['original_groups'],1); self.assertIn('provisional',a['evaluation_scope'])
    def test_qa_provenance_cannot_be_evaluated_as_human(self):
        p,r,v,s=fixture(); r['qa_fixture']=True
        with self.assertRaises(ValueError): evaluate(p,r,v,s)
    def test_uncertain_scene_not_negative(self):
        p,r,v,s=fixture(); r['clips']['case2'].update(scene='unassessable_scene')
        r['clips']['case2']['segments'][0].update(label='unassessable')
        a=evaluate(p,r,v,s); self.assertNotIn('case2',a['included_clips'])
    def test_unreviewed_segment_excluded(self):
        p,r,v,s=fixture(); r['clips']['case1']['segments'][0].update(label='unreviewed',reviewed=False)
        a=evaluate(p,r,v,s); self.assertEqual(a['included_clips'],['case0'])
    def test_no_matching_onset_is_null_not_zero(self):
        a=evaluate(*fixture()); self.assertIsNone(a['methods'][0]['aggregate']['onset_mae_s'])
        self.assertIn('미산출',report(a))
    def test_full_submission_retains_development_scope(self):
        p,r,v,s=fixture(); r['clips']['case2']['scene']='two_target_athletes'; r['submitted']=True
        a=evaluate(p,r,v,s); self.assertEqual(a['evaluation_scope'],'submitted_development_review')
        self.assertFalse(a['independent_test']); self.assertIsNone(a['clinical_results'])
    def test_prediction_clip_set_mismatch_rejected(self):
        p,r,v,s=fixture(); v['methods'][0]['clips'].pop()
        with self.assertRaises(ValueError): evaluate(p,r,v,s)


if __name__=='__main__': unittest.main()
