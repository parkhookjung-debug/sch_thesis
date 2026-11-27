"""Reconfirmation is neither new data nor a substitute for new training."""
import copy
import json
import unittest

from heel_recheck_result_v56 import audit_clip, check_packet, compose, unchanged_targets
from heel_semantic_recheck_v55 import IDS, subset
from heel_semantic_v34 import export_reference, packet_id
from test_heel_semantic_recheck_v55 import fixture


def pair():
    p, old = fixture()
    q = subset(p, old, 'a'*64)
    new = copy.deepcopy(old)
    new['packet_id'] = q['packet_id']
    return p, old, q, new


def seal(packet):
    packet.pop('packet_id', None)
    packet['packet_id'] = packet_id(packet)


class RecheckResultTest(unittest.TestCase):
    def test_packet_digest(self):
        p, *_ = pair()
        check_packet(p)
        p['taxonomy']['changed'] = True
        with self.assertRaises(ValueError): check_packet(p)

    def test_identical_composition(self):
        p, old, q, new = pair()
        self.assertEqual(compose(p, old, q, new), old)

    def test_inputs_not_modified(self):
        args = pair()
        previous = copy.deepcopy(args)
        compose(*args)
        self.assertEqual(args, previous)

    def test_unsubmitted_rejected(self):
        p, old, q, new = pair()
        new['submitted'] = False
        with self.assertRaises(ValueError): compose(p, old, q, new)

    def test_pending_segment_rejected(self):
        p, old, q, new = pair()
        new['clips'][IDS[0]]['segments'][0]['reviewed'] = False
        with self.assertRaises(ValueError): compose(p, old, q, new)

    def test_clock_change_rejected(self):
        p, old, q, new = pair()
        q['clips'][0]['frame_times_s'][1] = .9
        seal(q); new['packet_id'] = q['packet_id']
        with self.assertRaisesRegex(ValueError, 'clock'): compose(p, old, q, new)

    def test_media_change_rejected(self):
        p, old, q, new = pair()
        q['media'][IDS[0]]['sha256'] = 'f'*64
        seal(q); new['packet_id'] = q['packet_id']
        with self.assertRaisesRegex(ValueError, 'media'): compose(p, old, q, new)

    def test_taxonomy_change_rejected(self):
        p, old, q, new = pair()
        q['taxonomy']['changed'] = True
        seal(q); new['packet_id'] = q['packet_id']
        with self.assertRaisesRegex(ValueError, 'Taxonomy'): compose(p, old, q, new)

    def test_changed_target_rejected(self):
        with self.assertRaisesRegex(ValueError, 'new fit'): unchanged_targets([0, 1], [1, 1])
        with self.assertRaises(ValueError): unchanged_targets([0], [0, 0])

    def test_unknown_is_not_negative(self):
        unchanged_targets([-100, 0, 1], [-100, 0, 1])
        with self.assertRaises(ValueError): unchanged_targets([-100], [0])

    def test_split_same_label_is_not_label_change(self):
        _, old, _, _ = pair()
        a = old['clips'][IDS[0]]; b = copy.deepcopy(a)
        s = b['segments'][0]
        b['segments'] = [dict(s, end_s=1.), dict(s, id='split', start_s=1.)]
        diff = audit_clip(a, b)
        self.assertEqual(diff['label_changed_s'], 0.)
        self.assertEqual(diff['evidence_changed_s'], 0.)
        self.assertTrue(diff['boundaries_changed'])

    def test_segment_ids_and_evidence_order_not_semantic_change(self):
        _, old, _, _ = pair()
        a = old['clips'][IDS[0]]; b = copy.deepcopy(a)
        b['segments'][0]['id'] = 'renamed'
        b['segments'][0]['evidence'].reverse()
        diff = audit_clip(a, b)
        self.assertEqual(diff['evidence_changed_s'], 0.)
        self.assertFalse(diff['boundaries_changed'])

    def test_changed_label_duration(self):
        _, old, _, _ = pair()
        a = old['clips'][IDS[0]]; b = copy.deepcopy(a)
        b['segments'][0]['label'] = 'entanglement'
        self.assertEqual(audit_clip(a, b)['label_changed_s'], 2.)

    def test_scene_and_event_status_not_ignored(self):
        _, old, _, _ = pair()
        a = old['clips'][IDS[0]]; b = copy.deepcopy(a)
        b['scene'] = 'unassessable'; b['events_status'] = 'reviewed'
        diff = audit_clip(a, b)
        self.assertTrue(diff['scene_changed']); self.assertTrue(diff['events_changed'])

    def test_gap_rejected(self):
        _, old, _, _ = pair()
        a = old['clips'][IDS[0]]; b = copy.deepcopy(a)
        b['segments'][0]['start_s'] = 1.
        with self.assertRaises(ValueError): audit_clip(a, b)

    def test_export_private_name_removed(self):
        p, old, q, new = pair()
        exported = export_reference(p, compose(p, old, q, new))
        self.assertNotIn(old['reviewer_name'], json.dumps(exported))
        self.assertFalse(exported['independent_test'])


if __name__ == '__main__': unittest.main()
