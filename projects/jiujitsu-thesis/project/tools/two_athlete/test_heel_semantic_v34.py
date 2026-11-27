import copy
from pathlib import Path
import tempfile
import unittest

from heel_interval_v26 import blank as old_blank, validate as old_validate
from heel_semantic_v34 import blank, export_reference, packet_id, validate
from heel_semantic_prepare_v34 import proposal
from heel_setup_geometry_probe_v1 import write
from heel_semantic_review_app_v34.server import Store
from small_expert_review_app.server import Conflict


def packet():
    p = dict(schema='heel-semantic-packet-v34', frames=[], media={}, taxonomy={}, clips=[dict(
        id='case', duration_s=3., draft_segments=[dict(id='draft', start_s=0., end_s=3.)])])
    p['packet_id'] = packet_id(p)
    return p


def finished(label='other_foot_control', qa=False):
    p = packet(); r = blank(p, '1', qa)
    r['reviewer_name'] = 'QA_TEST_ONLY'; r['submitted'] = True
    r['clips']['case']['scene'] = 'two_target_athletes'
    row = r['clips']['case']['segments'][0]
    row.update(label=label, reviewed=True, evidence=['heel_control', 'leg_control'] if label == 'heel_control_visible' else [])
    return p, r


class SemanticTests(unittest.TestCase):
    def test_blank_never_promotes_suggestions(self):
        p = packet(); p['clips'][0]['draft_segments'][0]['suggested_label'] = 'heel_control_visible'
        r = blank(p, '1'); row = r['clips']['case']['segments'][0]
        self.assertEqual(row['label'], 'unreviewed')
        self.assertFalse(row['reviewed']); self.assertFalse(r['submitted'])

    def test_other_foot_control_stays_distinct(self):
        p, r = finished(); before = copy.deepcopy(r)
        status = validate(r, p, '1')
        self.assertEqual(status['counts']['other_foot_control'], 1)
        self.assertEqual(r, before)
        self.assertEqual(export_reference(p, r)['rows'][0]['segments'][0]['label'], 'other_foot_control')

    def test_old_review_not_silently_accepted(self):
        p = packet()
        with self.assertRaises(ValueError): validate(old_blank(p, '1'), p, '1')

    def test_old_metric_validator_rejects_new_schema(self):
        p, r = finished('heel_control_visible')
        with self.assertRaises(ValueError): old_validate(r, p, '1')

    def test_heel_requires_both_observed_evidence(self):
        p, r = finished('heel_control_visible'); r['clips']['case']['segments'][0]['evidence'] = ['leg_control']
        with self.assertRaisesRegex(ValueError, 'both'): validate(r, p, '1')

    def test_unknown_scene_not_negative(self):
        p, r = finished(); r['clips']['case']['scene'] = 'unassessable_scene'
        with self.assertRaisesRegex(ValueError, 'Excluded'): validate(r, p, '1')

    def test_qa_cannot_export_human_truth(self):
        p, r = finished(qa=True)
        with self.assertRaisesRegex(ValueError, 'real'): export_reference(p, r, True)

    def test_submission_requires_all_scenes(self):
        p, r = finished(); r['clips']['case']['scene'] = 'unreviewed'
        with self.assertRaisesRegex(ValueError, 'Submission'): validate(r, p, '1')

    def test_no_fake_independence_or_training_approval(self):
        p, r = finished(); output = export_reference(p, r)
        self.assertFalse(output['independent_test']); self.assertFalse(output['optimizer_approved'])
        self.assertIsNone(output['injury_labels']); self.assertFalse(output['old_reference_replaced'])

    def test_native_offset_proposals_partition_full_clock(self):
        rows = proposal([dict(start_s=12.6, end_s=14.4, state='positive')], 7.2, 7.5)
        self.assertEqual(rows[0]['start_s'], 0.)
        self.assertEqual(rows[-1]['end_s'], 7.5)
        self.assertTrue(all(a['end_s'] == b['start_s'] for a, b in zip(rows, rows[1:])))
        self.assertTrue(all(r['verified'] is False for r in rows))
        self.assertAlmostEqual(rows[1]['start_s'], 5.4)

    def test_separate_append_only_store_and_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root/'packet'; source.mkdir()
            write(source/'packet.json', packet())
            store = Store(source, root/'answers', True)
            old = store.load('1'); p, r = finished(qa=True)
            new = store.save('1', r, old['revision'])
            self.assertEqual(new['review']['clips']['case']['segments'][0]['label'], 'other_foot_control')
            self.assertTrue((root/'answers/reviewer_1/revisions'/(old['revision']+'.json')).exists())
            with self.assertRaises(Conflict): store.save('1', r, old['revision'])
            with self.assertRaisesRegex(ValueError, 'purpose'): Store(source, root/'answers', False)


if __name__ == '__main__': unittest.main()
