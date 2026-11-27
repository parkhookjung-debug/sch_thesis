import unittest
from copy import deepcopy
from heel_event_reference_v4 import blank, validate, agreement, descriptive_comparison


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.packet = dict(packet_id='qa_packet', clips=[dict(id='case01', duration_s=3.), dict(id='case02', duration_s=8.)])

    def submitted(self, slot):
        r = blank(self.packet, slot)
        r.update(reviewer_name='QA person '+slot, expert_confirmed=True, independent_review_confirmed=True,
                 prediction_exposure='no', submitted=True)
        for row in r['clips'].values():
            row.update(grip_label='no_grip_visible', tap_label='no_visual_tap')
        return r

    def test_blank_is_unknown_not_negative(self):
        r = blank(self.packet, '1')
        self.assertIsNone(r['clips']['case01']['grip_label'])
        self.assertEqual(validate(r,self.packet,'1')['completed_cases'],0)

    def test_qa_answers_refused(self):
        r = blank(self.packet,'1',qa=True)
        with self.assertRaises(ValueError): validate(r,self.packet,'1')

    def test_missing_case_refused(self):
        r=blank(self.packet,'1'); del r['clips']['case01']
        with self.assertRaises(ValueError): validate(r,self.packet,'1')

    def test_grip_needs_visible_evidence(self):
        r=blank(self.packet,'1'); r['clips']['case01']['grip_label']='heel_grip_visible'
        with self.assertRaises(ValueError): validate(r,self.packet,'1')

    def test_tap_does_not_require_grip(self):
        r=self.submitted('1'); r['clips']['case01'].update(tap_label='visual_tap',tap_times=[1.])
        validate(r,self.packet,'1')

    def test_optional_interval_not_required(self):
        r=self.submitted('1'); r['clips']['case01'].update(grip_label='heel_grip_visible',heel_evidence=True,leg_evidence=True)
        self.assertTrue(validate(r,self.packet,'1')['submitted'])

    def test_interval_out_of_clip_refused(self):
        r=self.submitted('1'); r['clips']['case01'].update(grip_label='heel_grip_visible',heel_evidence=True,leg_evidence=True,
            grip_interval=dict(start_s=1.,end_s=4.,onset_censored=False,offset_censored=False))
        with self.assertRaises(ValueError): validate(r,self.packet,'1')

    def test_referee_cannot_be_tap_enum(self):
        r=self.submitted('1'); r['clips']['case01']['tap_label']='referee_entry'
        with self.assertRaises(ValueError): validate(r,self.packet,'1')

    def test_unreviewed_submission_refused(self):
        r=self.submitted('1'); r['clips']['case02']['grip_label']=None
        with self.assertRaises(ValueError): validate(r,self.packet,'1')

    def test_same_reviewer_not_independent(self):
        a,b=self.submitted('1'),self.submitted('2'); b['reviewer_name']=a['reviewer_name']
        self.assertEqual(agreement(self.packet,a,b)['status'],'distinct_reviewers_required')

    def test_prediction_exposure_blocks_reference(self):
        a,b=self.submitted('1'),self.submitted('2'); b['prediction_exposure']='yes'
        self.assertEqual(agreement(self.packet,a,b)['status'],'prediction_exposed_not_blind_reference')

    def test_unknown_consensus_excluded(self):
        a,b=self.submitted('1'),self.submitted('2')
        for r in (a,b): r['clips']['case01']['grip_label']='unassessable'
        ref=agreement(self.packet,a,b)
        self.assertEqual(ref['agreed_assessable_grip_cases'],1)
        self.assertFalse(ref['independent_ground_truth'])

    def test_disagreement_not_forced_consensus(self):
        a,b=self.submitted('1'),self.submitted('2'); b['clips']['case01']['grip_label']='other_foot_control'
        ref=agreement(self.packet,a,b)
        self.assertEqual(len(ref['disagreements']),1)

    def test_metrics_need_both_classes(self):
        ref=agreement(self.packet,self.submitted('1'),self.submitted('2'))
        self.assertIsNone(descriptive_comparison(ref, {'m':dict(case01=.1,case02=.1)})['metrics'])

    def test_descriptive_counts_not_independent_claim(self):
        a,b=self.submitted('1'),self.submitted('2')
        for r in (a,b): r['clips']['case01'].update(grip_label='heel_grip_visible',heel_evidence=True,leg_evidence=True)
        ref=agreement(self.packet,a,b)
        result=descriptive_comparison(ref, {'m':dict(case01=.8,case02=.2)})
        self.assertEqual(result['metrics']['m']['f1'],1)
        self.assertIsNone(result['independent_accuracy'])
        self.assertFalse(result['operating_alerts_allowed'])


if __name__ == '__main__': unittest.main()
