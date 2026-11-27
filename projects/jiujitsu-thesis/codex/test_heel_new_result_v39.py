import copy
import unittest

import numpy as np

from heel_new_result_v39 import analyze, report
from heel_semantic_v34 import blank, export_reference


def fixture():
    clips = []
    sources = []
    units = []
    for ident, domain in [('bjj1','BJJ'), ('bjj2','BJJ'), ('aux1','Sambo_auxiliary')]:
        clips.append(dict(id=ident, duration_s=2., draft_segments=[
            dict(id='a', start_s=0., end_s=1., suggested_label='unreviewed'),
            dict(id='b', start_s=1., end_s=2., suggested_label='heel_control_visible')]))
        group = 'same_players' if domain == 'BJJ' else 'aux_players'
        sources.append(dict(id=ident, domain=domain, source_group=group))
        for i, t in enumerate([.5, 1.5]):
            units.append(dict(key=ident+str(i), clip=ident, source_group=group,
                              reference_time_s=t, start_s=0., end_s=2.))
    packet = dict(packet_id='fixture', clips=clips, taxonomy={})
    review = blank(packet,'1'); review['reviewer_name']='PRIVATE'; review['submitted']=True
    for clip in review['clips'].values():
        clip['scene']='two_target_athletes'
        for row, label in zip(clip['segments'], ['other_or_none','heel_control_visible']):
            row.update(label=label, reviewed=True,
                       evidence=['heel_control','leg_control'] if label=='heel_control_visible' else [])
    return packet, review, sources, units, np.array([0,1,0,1,0,1]), {'same_players'}


class NewResultTests(unittest.TestCase):
    def test_submitted_and_domains_not_pooled(self):
        r = analyze(*fixture())
        self.assertEqual(r['domains']['BJJ']['seconds'],4.)
        self.assertEqual(r['domains']['Sambo_auxiliary']['seconds'],2.)
        self.assertNotIn('pooled_accuracy',r)

    def test_same_players_are_one_group_and_not_independent(self):
        r = analyze(*fixture())
        self.assertEqual(r['readiness']['new_BJJ_source_groups'],1)
        self.assertEqual(r['readiness']['new_BJJ_groups_unseen_by_proposal'],[])
        self.assertTrue(r['domains']['BJJ']['any_training_group_overlap'])
        self.assertFalse(r['independent_test'])

    def test_no_human_mutation_or_name_export(self):
        args=fixture(); before=copy.deepcopy(args[1]); r=analyze(*args)
        self.assertEqual(before,args[1])
        self.assertNotIn('PRIVATE',str(r))
        self.assertNotIn('PRIVATE',str(export_reference(args[0],args[1])))

    def test_unsubmitted_rejected(self):
        args=fixture(); args[1]['submitted']=False
        with self.assertRaisesRegex(ValueError,'Submitted'): analyze(*args)

    def test_qa_rejected(self):
        args=fixture(); args[1]['qa_fixture']=True
        with self.assertRaises(ValueError): analyze(*args)

    def test_unknown_not_negative(self):
        args=fixture(); args[1]['clips']['bjj1']['segments'][0].update(label='unassessable')
        r=analyze(*args)
        self.assertEqual(r['unknown_centers'],1)
        self.assertEqual(r['domains']['BJJ']['center_metrics']['known_centers'],3)

    def test_excluded_scene_not_scored_as_negative(self):
        args=fixture(); c=args[1]['clips']['aux1']; c['scene']='unassessable_scene'
        for s in c['segments']: s.update(label='unassessable', evidence=[])
        r=analyze(*args)
        self.assertEqual(r['domains']['Sambo_auxiliary']['center_metrics']['known_centers'],0)
        self.assertEqual(r['domains']['Sambo_auxiliary']['interval_diagnostic']['event_metric_clips'],0)

    def test_mapping_and_unit_mismatch_rejected(self):
        args=fixture(); args[2].append(copy.deepcopy(args[2][0]))
        with self.assertRaises(ValueError): analyze(*args)
        args=fixture(); args[3][0]['source_group']='wrong'
        with self.assertRaises(ValueError): analyze(*args)

    def test_predictions_not_ui_drafts(self):
        args=fixture(); args[4][:]=0
        r=analyze(*args)
        self.assertEqual(r['domains']['BJJ']['center_metrics']['positive_recall'],0.)
        self.assertEqual(r['domains']['BJJ']['center_metrics']['confusion'],[[2,0],[2,0]])

    def test_no_training_or_tap_claims(self):
        r=analyze(*fixture())
        self.assertEqual(r['optimizer_steps'],0)
        self.assertFalse(r['readiness']['other_foot_classification_ready'])
        self.assertFalse(r['readiness']['tap_release_delay_ready'])
        self.assertIn('삼보는 주짓수 성적에 합산하지 않는다',report(r))


if __name__ == '__main__':
    unittest.main()
