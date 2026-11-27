import copy
import unittest

from heel_semantic_v34 import blank
from heel_semantic_result_v35 import report, summarize


def fixture():
    packet = dict(packet_id='fixture', clips=[dict(id='edu01', duration_s=3., draft_segments=[
        dict(id='a', start_s=0., end_s=1., suggested_label='unreviewed', provenance='prior_AI'),
        dict(id='b', start_s=1., end_s=2., suggested_label='heel_control_visible', provenance='prior_AI'),
        dict(id='c', start_s=2., end_s=3., suggested_label='unreviewed', provenance='prior_AI')])])
    review = blank(packet, '1'); review['submitted']=True; review['reviewer_name']='QA_TEST_ONLY'
    clip = review['clips']['edu01']; clip['scene']='two_target_athletes'
    for row,label in zip(clip['segments'], ('entanglement','heel_control_visible','heel_control_visible')):
        row.update(label=label, reviewed=True, evidence=['heel_control','leg_control'] if label=='heel_control_visible' else [])
    sources = [dict(id='edu01', source_group='session')]
    return packet, review, sources


class ResultTests(unittest.TestCase):
    def test_coverage_and_merge_without_mutating_truth(self):
        p,r,s=fixture(); before=copy.deepcopy(r); output=summarize(p,r,s)
        self.assertEqual(r,before); self.assertEqual(output['raw_segments'],3)
        self.assertEqual(output['merged_segments'],2)
        self.assertEqual(output['label_seconds']['heel_control_visible'],2.)
        self.assertFalse(output['other_foot_contrast_ready'])

    def test_unreviewed_proposal_not_false_negative_metric(self):
        output=summarize(*fixture())
        changed=[c for c in output['proposal_changes'] if c['confirmed_label']=='heel_control_visible']
        self.assertEqual(sum(c['overlap_s'] for c in changed),1.)
        self.assertNotIn('accuracy',output)
        self.assertNotIn('event_f1',output)

    def test_no_training_approval_from_class_coverage(self):
        output=summarize(*fixture())
        self.assertFalse(output['group_folds'][0]['binary_data_shape_eligible'])
        self.assertFalse(output['group_folds'][0]['training_authorized'])
        self.assertEqual(output['optimizer_steps'],0)
        self.assertFalse(output['independent_test'])

    def test_missing_submission_rejected(self):
        p,r,s=fixture(); r['submitted']=False
        with self.assertRaisesRegex(ValueError,'submitted'): summarize(p,r,s)

    def test_duplicate_source_rejected(self):
        p,r,s=fixture(); s.append(copy.deepcopy(s[0]))
        with self.assertRaisesRegex(ValueError,'unique'): summarize(p,r,s)

    def test_unknown_not_observable_negative(self):
        p,r,s=fixture()
        for row in r['clips']['edu01']['segments']:
            row.update(label='unassessable',evidence=[])
        output=summarize(p,r,s)
        self.assertEqual(output['label_seconds']['unassessable'],3.)
        self.assertFalse(output['group_folds'][0]['held_coverage']['observable_non_target'])

    def test_other_foot_class_reported_only_when_present(self):
        p,r,s=fixture(); r['clips']['edu01']['segments'][0]['label']='other_foot_control'
        output=summarize(p,r,s)
        self.assertTrue(output['other_foot_contrast_ready'])
        self.assertIn('다른 발 제어 표본이 있다',report(output))
        self.assertNotIn('다른 발 제어 표본은 0개',report(output))

    def test_qa_data_rejected_as_actual_submission(self):
        p,r,s=fixture(); r['qa_fixture']=True
        with self.assertRaises(ValueError): summarize(p,r,s)


if __name__=='__main__': unittest.main()
