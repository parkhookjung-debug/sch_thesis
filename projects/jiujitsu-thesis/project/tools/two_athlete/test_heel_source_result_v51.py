import copy
from pathlib import Path
import unittest
from heel_source_result_v51 import analyze,resolve_protection
from test_heel_new_result_v39 import fixture as old_fixture


def fixture():
    packet,review,sources,units,pred,_=old_fixture()
    for s in sources:s.update(domain='BJJ_candidate_unconfirmed',video_id='source_'+s['id'])
    return packet,review,sources,units,pred


class SourceResultTests(unittest.TestCase):
    def test_complete_counts(self):
        r=analyze(*fixture());self.assertEqual(r['total_clips'],3);self.assertEqual(r['class_counts'],[3,3])
        self.assertEqual(r['comparisons']['frozen_pre_review']['balanced_accuracy'],1.)

    def test_domain_not_promoted(self):
        r=analyze(*fixture());self.assertTrue(r['domain_is_provisional']);self.assertEqual(r['verified_source_groups'],0)
        self.assertTrue(all(c['domain']=='BJJ_candidate_unconfirmed' for c in r['clips']))

    def test_readonly_and_private_name_omitted(self):
        args=fixture();before=copy.deepcopy(args[1]);r=analyze(*args)
        self.assertEqual(args[1],before);self.assertNotIn('PRIVATE',str(r));self.assertEqual(r['annotation_writes'],0)

    def test_unsubmitted_refused(self):
        args=fixture();args[1]['submitted']=False
        with self.assertRaises(ValueError):analyze(*args)

    def test_qa_refused(self):
        args=fixture();args[1]['qa_fixture']=True
        with self.assertRaises(ValueError):analyze(*args)

    def test_unknown_not_negative(self):
        args=fixture();args[1]['clips']['bjj1']['segments'][0]['label']='unassessable'
        r=analyze(*args);self.assertEqual(r['unknown_centers'],1);self.assertEqual(r['class_counts'],[2,3])

    def test_unknown_scene_not_negative(self):
        args=fixture();c=args[1]['clips']['aux1'];c['scene']='unassessable_scene'
        for s in c['segments']:s.update(label='unassessable',evidence=[])
        r=analyze(*args);self.assertEqual(r['unknown_centers'],2);self.assertEqual(r['class_counts'],[2,2])

    def test_same_group_is_not_independent(self):
        r=analyze(*fixture());self.assertEqual(len(r['groups']),2);self.assertFalse(r['independent_test'])

    def test_group_mapping_refused(self):
        args=fixture();args[3][0]['source_group']='wrong'
        with self.assertRaises(ValueError):analyze(*args)

    def test_duplicate_native_centers_refused(self):
        args=fixture();args[3][1]['reference_time_s']=args[3][0]['reference_time_s']
        with self.assertRaises(ValueError):analyze(*args)

    def test_audited_domain_cannot_be_silently_assumed(self):
        args=fixture();args[2][0]['domain']='BJJ'
        with self.assertRaises(ValueError):analyze(*args)

    def test_negative_only_balance_not_perfect(self):
        args=fixture()
        for c in args[1]['clips'].values():
            for s in c['segments']:s.update(label='other_or_none',evidence=[])
        r=analyze(*args);self.assertIsNone(r['comparisons']['always_negative']['balanced_accuracy'])
        self.assertFalse(r['readiness']['binary_class_coverage'])

    def test_all_unknown_training_not_ready(self):
        args=fixture()
        for c in args[1]['clips'].values():
            for s in c['segments']:s.update(label='unassessable',evidence=[])
        r=analyze(*args);self.assertEqual(r['class_counts'],[0,0])
        self.assertFalse(r['readiness']['binary_class_coverage']);self.assertFalse(r['readiness']['automatic_training_approved'])

    def test_not_reviewed_events_are_not_absence_truth(self):
        r=analyze(*fixture());self.assertEqual(r['events'],0)
        self.assertTrue(all(c['events_status']=='not_reviewed' for c in r['clips']))
        self.assertFalse(r['readiness']['tap_release_delay_ready'])

    def test_known_relative_input_resolved(self):
        p=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/heel_source_review_v50/review')
        r=resolve_protection(Path('D:/Assign/JIUJITSU'),p,{'output/heel_source_review_v50/screen/receipt.json':'abc'})
        self.assertEqual(r,{str(p.parent/'screen/receipt.json'):'abc'})

    def test_unknown_relative_input_refused(self):
        with self.assertRaises(ValueError):resolve_protection(Path('D:/Assign/JIUJITSU'),Path('D:/somewhere/review'),{'../../unrelated.json':'abc'})


if __name__=='__main__':unittest.main()
