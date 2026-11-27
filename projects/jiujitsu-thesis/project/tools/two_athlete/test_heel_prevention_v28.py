import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from heel_interval_v26 import blank, canonical, packet_id
from heel_prevention_audit_v28 import snapshot
from heel_prevention_process_v28 import analyse
from heel_setup_geometry_probe_v1 import sha, write


def fixture():
    p = dict(clips=[dict(id='case', duration_s=8., draft_segments=[
        dict(id='draft', start_s=0., end_s=8., suggested_label='heel_control_visible')])], frames=[], media={})
    p['packet_id'] = packet_id(p)
    r = blank(p, '1'); r.update(submitted=True, reviewer_name='TEST_ONLY')
    r['clips']['case'] = dict(scene='two_target_athletes', segments=[
        segment('a', 0., 1., 'other_or_none'), segment('b', 1., 6., 'heel_control_visible'),
        segment('c', 6., 8., 'other_or_none')], events=[event('tap', 'tap_visible', 4.),
        event('release', 'release_visible', 6.)], events_status='marked')
    prov = dict(source_clips=[dict(id='case', source_group='original_bout', source_range=[100., 108.],
        source_url='https://example.org/TEST_ONLY')], reused_sources_not_new=True)
    return p, r, prov


def segment(id_, a, b, label):
    return dict(id=id_, start_s=a, end_s=b, label=label, reviewed=label != 'unreviewed',
        evidence=['heel_control', 'leg_control'] if label == 'heel_control_visible' else [])


def event(id_, type_, t):
    return dict(id=id_, type=type_, time_s=t, verified=True)


class ProcessTests(unittest.TestCase):
    def test_visible_process_only_proposes_clock_differences(self):
        p, r, s = fixture(); a = analyse(p, r, s); candidate = a['clips'][0]['process_candidates'][0]
        self.assertEqual(candidate['candidate_control_onset_to_tap_s'], 3.)
        self.assertEqual(candidate['candidate_tap_to_release_s'], 2.)
        self.assertFalse(candidate['same_attempt_and_actor_confirmed'])
        self.assertEqual(a['confirmed_same_attempt_process_links'], 0)
    def test_input_answers_unchanged(self):
        p, r, s = fixture(); before = copy.deepcopy((p, r, s)); analyse(p, r, s)
        self.assertEqual((p, r, s), before)
    def test_unsubmitted_answers_not_process_truth(self):
        p, r, s = fixture(); r['submitted'] = False; a = analyse(p, r, s)
        self.assertEqual(a['visible_control_episodes'], 0)
        self.assertEqual(a['temporal_candidates'], 0)
    def test_qa_fixture_rejected(self):
        p, _, s = fixture()
        with self.assertRaises(ValueError): analyse(p, blank(p, '1', True), s)
    def test_no_clinical_risk_or_prevention_results(self):
        a = analyse(*fixture())
        for key in ('clinical_injury_labels', 'injury_probability', 'injury_prevention_effect'):
            self.assertIsNone(a[key])
        self.assertEqual(a['automatic_tap_release_detections'], 0)
    def test_unknown_predecessor_is_not_control_onset(self):
        p, r, s = fixture(); r['clips']['case']['segments'][0] = segment('a', 0., 1., 'unassessable')
        a = analyse(p, r, s)
        self.assertIsNone(a['clips'][0]['process_candidates'][0]['candidate_control_onset_to_tap_s'])
    def test_unknown_successor_is_not_release(self):
        p, r, s = fixture(); r['clips']['case']['segments'][-1] = segment('c', 6., 8., 'unassessable')
        a = analyse(p, r, s); self.assertEqual(a['temporal_candidates'], 0)
        self.assertIn('release', a['clips'][0]['unassociated_event_ids'])
    def test_censored_start_does_not_measure_total_control_time(self):
        p, r, s = fixture(); c = r['clips']['case']; c['segments'] = [segment('b', 0., 6., 'heel_control_visible'), c['segments'][-1]]
        a = analyse(p, r, s); e = a['clips'][0]['episodes'][0]
        self.assertTrue(e['clip_start_censored']); self.assertFalse(e['onset_observable'])
        self.assertIsNone(a['clips'][0]['process_candidates'][0]['candidate_control_onset_to_tap_s'])
    def test_clip_end_not_invented_as_release(self):
        p, r, s = fixture(); c = r['clips']['case']; c['segments'] = [c['segments'][0], segment('b', 1., 8., 'heel_control_visible')]
        c['events'] = [event('tap', 'tap_visible', 4.)]
        a = analyse(p, r, s); self.assertEqual(a['temporal_candidates'], 0)
        self.assertFalse(a['clips'][0]['episodes'][0]['offset_observable'])
    def test_interior_release_inconsistent_with_state_unassociated(self):
        p, r, s = fixture(); r['clips']['case']['events'][-1]['time_s'] = 5.
        self.assertEqual(analyse(p, r, s)['temporal_candidates'], 0)
    def test_clock_tolerance_accepts_small_boundary_difference(self):
        p, r, s = fixture(); r['clips']['case']['events'][-1]['time_s'] = 6.05
        a = analyse(p, r, s); self.assertEqual(a['temporal_candidates'], 1)
        self.assertIn('not_safety', a['tolerance_meaning'])
    def test_outside_clock_tolerance_not_associated(self):
        p, r, s = fixture(); r['clips']['case']['events'][-1]['time_s'] = 6.11
        self.assertEqual(analyse(p, r, s)['temporal_candidates'], 0)
    def test_release_before_tap_not_negative_latency(self):
        p, r, s = fixture(); c = r['clips']['case']; c['events'][0]['time_s'] = 5.99; c['events'][1]['time_s'] = 5.95
        self.assertEqual(analyse(p, r, s)['temporal_candidates'], 0)
    def test_tap_outside_control_not_linked(self):
        p, r, s = fixture(); r['clips']['case']['events'][0]['time_s'] = .5
        self.assertEqual(analyse(p, r, s)['temporal_candidates'], 0)
    def test_tap_at_exclusive_control_end_not_linked(self):
        p, r, s = fixture(); r['clips']['case']['events'][0]['time_s'] = 6.
        self.assertEqual(analyse(p, r, s)['temporal_candidates'], 0)
    def test_multiple_taps_remain_multiple_candidates(self):
        p, r, s = fixture(); r['clips']['case']['events'].append(event('tap2', 'tap_visible', 5.))
        a = analyse(p, r, s); self.assertEqual(a['temporal_candidates'], 2)
        self.assertEqual(a['confirmed_same_attempt_process_links'], 0)
    def test_ambiguous_release_not_greedily_assigned(self):
        p, r, s = fixture(); c = r['clips']['case']; c['segments'] = c['segments'][:2] + [
            segment('c', 6., 6.02, 'other_or_none'), segment('d', 6.02, 6.05, 'heel_control_visible'),
            segment('e', 6.05, 8., 'other_or_none')]
        c['events'][-1]['time_s'] = 6.04
        a = analyse(p, r, s); self.assertEqual(a['temporal_candidates'], 0)
        self.assertEqual(len(a['clips'][0]['event_episode_candidates']['release']), 2)
    def test_unknown_gap_not_bridged(self):
        p, r, s = fixture(); r['clips']['case']['segments'] = [segment('a', 0., 1., 'other_or_none'),
            segment('b', 1., 3., 'heel_control_visible'), segment('c', 3., 4., 'unassessable'),
            segment('d', 4., 6., 'heel_control_visible'), segment('e', 6., 8., 'other_or_none')]
        r['clips']['case']['events'][0]['time_s'] = 2.
        self.assertEqual(analyse(p, r, s)['temporal_candidates'], 0)
    def test_adjacent_ui_subdivisions_merge(self):
        p, r, s = fixture(); c = r['clips']['case']; c['segments'][1]['end_s'] = 3.
        c['segments'].insert(2, segment('b2', 3., 6., 'heel_control_visible'))
        self.assertEqual(analyse(p, r, s)['visible_control_episodes'], 1)
    def test_missing_event_not_injury_negative(self):
        p, r, s = fixture(); c = r['clips']['case']; c['events'] = []; c['events_status'] = 'none_visible'
        a = analyse(p, r, s); self.assertFalse(a['clips'][0]['absent_event_labels_available'])
        self.assertIsNone(a['clinical_injury_labels'])
    def test_unreviewed_events_not_negative(self):
        p, r, s = fixture(); c = r['clips']['case']; c['events'] = []; c['events_status'] = 'not_reviewed'
        self.assertIn('events_not_reviewed', analyse(p, r, s)['clips'][0]['blockers'])
    def test_excluded_scene_not_control_negative(self):
        p, r, s = fixture(); r['clips']['case'] = dict(scene='unassessable_scene',
            segments=[segment('a', 0., 8., 'unassessable')], events=[], events_status='unassessable')
        self.assertEqual(analyse(p, r, s)['visible_control_episodes'], 0)
    def test_source_clock_is_preserved(self):
        a = analyse(*fixture()); e = a['clips'][0]['episodes'][0]
        self.assertEqual(e['source_visible_start_s'], 101.); self.assertEqual(e['source_visible_end_s'], 106.)
    def test_same_bout_clips_not_independent_sources(self):
        p, r, s = fixture(); p['clips'].append(dict(p['clips'][0], id='case2'))
        r['clips']['case2'] = copy.deepcopy(r['clips']['case'])
        s['source_clips'].append(dict(s['source_clips'][0], id='case2'))
        self.assertEqual(analyse(p, r, s)['original_sources'], 1)
    def test_missing_source_group_rejected(self):
        p, r, s = fixture(); s['source_clips'][0]['source_group'] = ''
        with self.assertRaises(ValueError): analyse(p, r, s)
    def test_duplicate_source_mapping_rejected(self):
        p, r, s = fixture(); s['source_clips'] *= 2
        with self.assertRaises(ValueError): analyse(p, r, s)
    def test_wrong_original_duration_rejected(self):
        p, r, s = fixture(); s['source_clips'][0]['source_range'][1] = 110.
        with self.assertRaises(ValueError): analyse(p, r, s)
    def test_nonfinite_tolerance_rejected(self):
        with self.assertRaises(ValueError): analyse(*fixture(), alignment_tolerance_s=float('nan'))


class SnapshotTests(unittest.TestCase):
    def setup_files(self, root):
        p, r, s = fixture(); folder = root / 'packet'; folder.mkdir(); write(folder / 'packet.json', p)
        answers = root / 'answers'; answers.mkdir(); write(answers / 'access.json', dict(qa=False, packet_id=p['packet_id']))
        revisions = answers / 'reviewer_1/revisions'; revisions.mkdir(parents=True)
        raw = canonical(dict(review=r)); revision = hashlib.sha256(raw).hexdigest()
        (revisions / (revision + '.json')).write_bytes(raw)
        write(answers / 'reviewer_1/head.json', dict(revision=revision)); write(root / 'provenance.json', s)
        return folder, answers, root / 'provenance.json', root / 'out'
    def test_read_only_snapshot_and_exact_replay(self):
        with tempfile.TemporaryDirectory() as name:
            args = self.setup_files(Path(name)); head = args[1] / 'reviewer_1/head.json'; before = sha(head)
            a, receipt = snapshot(*args); b, receipt2 = snapshot(*args)
            self.assertEqual(a, b); self.assertEqual(receipt, receipt2); self.assertEqual(before, sha(head))
    def test_corrupt_revision_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            args = self.setup_files(Path(name)); path = next((args[1] / 'reviewer_1/revisions').glob('*.json'))
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaises(ValueError): snapshot(*args)
    def test_qa_store_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            args = self.setup_files(Path(name)); access = args[1] / 'access.json'
            access.write_bytes(canonical(dict(qa=True, packet_id='TEST_ONLY')))
            with self.assertRaises(ValueError): snapshot(*args)
    def test_packet_identity_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            args = self.setup_files(Path(name)); path = args[0] / 'packet.json'
            path.write_bytes(canonical(dict(packet_id='wrong')))
            with self.assertRaises(ValueError): snapshot(*args)


if __name__ == '__main__':
    unittest.main()
