import copy
import tempfile
import unittest
from pathlib import Path
from heel_interval_v26 import blank,validate,reference_export,packet_id
from heel_interval_prepare_v26 import proposed_segments
from heel_interval_metrics_v26 import measure,tiou
from heel_interval_review_app_v26.server import Store
from small_expert_review_app.server import Conflict
from heel_setup_geometry_probe_v1 import read,sha,write


def packet():
    p=dict(clips=[dict(id='case',duration_s=4.,draft_segments=[dict(id='draft_0',start_s=0.,end_s=4.,suggested_label='heel_control_visible')])],frames=[],media={})
    p['packet_id']=packet_id(p);return p


def submitted(p,qa=False):
    r=blank(p,'1',qa);r['reviewer_name']='TEST_ONLY' if qa else 'reviewer'
    r['clips']['case']['scene']='two_target_athletes';s=r['clips']['case']['segments'][0]
    s.update(label='heel_control_visible',reviewed=True,evidence=['heel_control','leg_control']);r['submitted']=True
    return r


def seg(a,b,label,**kwargs):return dict(start_s=a,end_s=b,label=label,**kwargs)


class ReviewTests(unittest.TestCase):
    def test_initial_draft_is_not_a_human_label(self):
        p=packet();r=blank(p,'1');self.assertEqual(validate(r,p,'1')['pending_segments'],1)
        self.assertEqual(r['clips']['case']['segments'][0]['label'],'unreviewed')
    def test_single_reviewer_can_submit(self):
        p=packet();self.assertTrue(validate(submitted(p),p,'1')['submitted'])
    def test_no_unknown_to_negative_conversion(self):
        p=packet();r=submitted(p);s=r['clips']['case']['segments'][0];s.update(label='unassessable',evidence=[])
        ex=reference_export(p,r);self.assertEqual(ex['rows'][0]['segments'][0]['label'],'unassessable')
        self.assertFalse(ex['optimizer_approved']);self.assertFalse(ex['independent_test'])
    def test_missing_evidence_rejected(self):
        p=packet();r=submitted(p);r['clips']['case']['segments'][0]['evidence']=['heel_control']
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_missing_name_rejected(self):
        p=packet();r=submitted(p);r['reviewer_name']=' '
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_unreviewed_submission_rejected(self):
        p=packet();r=blank(p,'1');r['submitted']=True
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_provenance_cannot_be_promoted(self):
        p=packet();r=submitted(p);r['prediction_exposure']=False
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_qa_never_human_export(self):
        p=packet();r=submitted(p,True)
        with self.assertRaises(ValueError):reference_export(p,r,True)
        with self.assertRaises(ValueError):validate(r,p,'1',False)
    def test_exact_partition_required(self):
        p=packet();r=submitted(p);r['clips']['case']['segments'][0]['end_s']=3.999
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_nonfinite_boundary_rejected(self):
        p=packet();r=submitted(p);r['clips']['case']['segments'][0]['start_s']=float('nan')
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_excluded_scene_cannot_keep_positive(self):
        p=packet();r=submitted(p);r['clips']['case']['scene']='unassessable_scene'
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_tap_optional_is_not_negative(self):
        p=packet();ex=reference_export(p,submitted(p));self.assertEqual(ex['rows'][0]['events_status'],'not_reviewed')
        self.assertIsNone(ex['injury_labels'])
    def test_event_at_clip_end_rejected(self):
        p=packet();r=submitted(p);c=r['clips']['case'];c['events_status']='marked'
        c['events']=[dict(id='tap',type='tap_visible',time_s=4.,verified=True)]
        with self.assertRaises(ValueError):validate(r,p,'1')
    def test_censored_onset_not_latency_truth(self):
        p=packet();s=reference_export(p,submitted(p))['rows'][0]['segments'][0]
        self.assertTrue(s['clip_start_censored']);self.assertFalse(s['onset_evaluable']);self.assertFalse(s['offset_evaluable'])
    def test_merge_same_state_before_counting_events(self):
        p=packet();r=submitted(p);c=r['clips']['case'];s=c['segments'][0];s['end_s']=2.
        c['segments'].append(dict(s,id='next',start_s=2.,end_s=4.))
        self.assertEqual(len(reference_export(p,r)['rows'][0]['segments']),1)
    def test_store_append_only_and_conflict(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);p=packet();write(root/'packet.json',p);store=Store(root,root/'answers',True)
            old=store.load('1');path=root/'answers/reviewer_1/revisions'/(old['revision']+'.json');h=sha(path)
            newer=store.save('1',submitted(p,True),old['revision']);self.assertNotEqual(newer['revision'],old['revision'])
            self.assertEqual(sha(path),h)
            with self.assertRaises(Conflict):store.save('1',blank(p,'1',True),old['revision'])
    def test_store_rejects_different_packet(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);p=packet();write(root/'packet.json',p);Store(root,root/'answers',True)
            access=read(root/'answers/access.json');access['packet_id']='wrong';(root/'answers/access.json').write_text(__import__('json').dumps(access))
            with self.assertRaises(ValueError):Store(root,root/'answers',True)


class ProposalTests(unittest.TestCase):
    def windows(self):return [dict(key='a',start_s=0.,end_s=1.28),dict(key='b',start_s=.32,end_s=1.6)]
    def scores(self,a,b):return [dict(key=k,weak_grip_score=v,calibrated=False) for k,v in zip(('a','b'),(a,b))]
    def test_low_scores_not_negatives(self):
        rows=proposed_segments(self.windows(),self.scores(.1,.2),4)
        self.assertEqual(rows[0]['suggested_label'],'unreviewed');self.assertFalse(rows[0]['verified'])
    def test_positive_window_union_no_double_event(self):
        rows=proposed_segments(self.windows(),self.scores(.7,.8),4)
        self.assertEqual(len(rows),2);self.assertEqual(rows[0]['end_s'],1.6)
    def test_prediction_keys_verified(self):
        with self.assertRaises(ValueError):proposed_segments(self.windows(),self.scores(.7,.8)[:1],4)


class MetricTests(unittest.TestCase):
    def test_tiou(self):self.assertEqual(tiou(seg(0,2,'x'),seg(1,3,'x')),1/3)
    def test_perfect_event(self):
        gt=[seg(0,1,'other_or_none'),seg(1,3,'heel_control_visible',onset_evaluable=True),seg(3,4,'other_or_none')]
        r=measure(gt,gt,4);self.assertEqual(r['events']['f1'],1);self.assertEqual(r['onset_errors_s'],[0])
    def test_model_abstention_still_missed_event(self):
        r=measure([seg(0,4,'heel_control_visible')],[seg(0,4,'abstain')],4)
        self.assertEqual(r['events']['fn'],1);self.assertEqual(r['events']['f1'],0)
        self.assertEqual(r['duration_counts']['fn_s'],4);self.assertEqual(r['model_answer_coverage'],0)
    def test_missing_predictions_stay_in_denominator(self):
        r=measure([seg(0,4,'heel_control_visible')],[],4)
        self.assertEqual(r['events']['fn'],1);self.assertEqual(r['model_answer_coverage'],0)
    def test_human_unknown_not_negative_or_completed_event_gt(self):
        r=measure([seg(0,2,'unassessable'),seg(2,4,'other_or_none')],[seg(0,2,'heel_control_visible')],4)
        self.assertIsNone(r['events']);self.assertEqual(r['duration_counts']['fp_s'],0)
        self.assertEqual(r['human_coverage'],.5)
    def test_duplicate_predictions_do_not_get_two_hits(self):
        r=measure([seg(0,4,'heel_control_visible')],[seg(0,2,'heel_control_visible'),seg(2,4,'heel_control_visible')],4)
        self.assertEqual(r['events']['tp'],1)
    def test_false_positive_events_per_minute(self):
        r=measure([seg(0,4,'other_or_none')],[seg(0,1,'heel_control_visible')],4)
        self.assertEqual(r['events']['fp'],1);self.assertEqual(r['events']['false_positive_events_per_minute'],15)
    def test_empty_no_positive_is_not_f1_one(self):
        self.assertIsNone(measure([seg(0,4,'other_or_none')],[],4)['events']['f1'])
    def test_incomplete_human_gt_rejected(self):
        with self.assertRaises(ValueError):measure([seg(0,4,'unreviewed')],[],4)
    def test_overlapping_model_predictions_rejected(self):
        with self.assertRaises(ValueError):measure([seg(0,4,'other_or_none')],[seg(0,3,'heel_control_visible'),seg(2,4,'heel_control_visible')],4)


if __name__=='__main__':unittest.main()
