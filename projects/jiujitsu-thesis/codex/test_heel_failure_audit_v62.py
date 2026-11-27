"""Clock contracts and non-adjudicating diagnostics."""
import copy
import unittest
import numpy as np
import heel_failure_audit_v62 as m


class FailureAuditTests(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(clip='c', image=f'{i}.png', image_sha256=str(i), native_index=i, source_local_s=20+i*.08) for i in range(16)]
        self.u = dict(clip='c', reference_set='r', key='k', source_group='g', frame_rows=list(range(16)), center_frame_row=8, reference_time_s=.64)
        self.packet = dict(clips=[dict(id='c', frame_times_s=[i*.08 for i in range(16)])])
        self.review = dict(clips=dict(c=dict(scene='two_target_athletes', segments=[dict(start_s=0., end_s=2., label='heel_control_visible', evidence=['heel_control', 'leg_control'])])))
        self.task = dict(key='r_k', source_group='g', clip='c', frames=[dict(image=f['image'], image_sha256=f['image_sha256']) for f in self.frames])

    def run_clock(self, y=1):
        return m.clock_row(self.u, y, self.frames, self.packet, self.review, self.task)

    def test_exact_mapping(self):
        c = self.run_clock(); self.assertEqual(c['center_error_s'], 0.)
        self.assertAlmostEqual(c['source_offset_s'], 20.)
        self.assertEqual(c['reference_time_s'], .64)

    def test_center_error_rejected(self):
        self.u['reference_time_s'] = .7
        with self.assertRaises(ValueError): self.run_clock()

    def test_source_offset_error_rejected(self):
        self.frames[3]['source_local_s'] += .01
        with self.assertRaises(ValueError): self.run_clock()

    def test_wrong_target_rejected(self):
        with self.assertRaises(ValueError): self.run_clock(0)

    def test_unknown_scene(self):
        self.review['clips']['c']['scene'] = 'unassessable'
        self.assertEqual(self.run_clock(-100)['scene'], 'unassessable')
        with self.assertRaises(ValueError): self.run_clock(0)

    def test_unknown_label(self):
        self.review['clips']['c']['segments'][0]['label'] = 'unassessable'
        self.assertEqual(self.run_clock(-100)['label'], 'unassessable')

    def test_encoded_image_rejected(self):
        self.task['frames'][0]['image'] = 'wrong.png'
        with self.assertRaises(ValueError): self.run_clock()

    def test_encoded_hash_rejected(self):
        self.task['frames'][0]['image_sha256'] = 'wrong'
        with self.assertRaises(ValueError): self.run_clock()

    def test_encoded_key_rejected(self):
        self.task['key'] = 'wrong'
        with self.assertRaises(ValueError): self.run_clock()

    def test_frame_clip_rejected(self):
        self.frames[0]['clip'] = 'other'
        with self.assertRaises(ValueError): self.run_clock()

    def test_center_index_rejected(self):
        self.u['center_frame_row'] = 7
        with self.assertRaises(ValueError): self.run_clock()

    def test_incomplete_context_rejected(self):
        self.u['frame_rows'] = list(range(15))
        with self.assertRaises(ValueError): self.run_clock()

    def test_nonmonotonic_clock_rejected(self):
        self.packet['clips'][0]['frame_times_s'][1] = 0.
        with self.assertRaises(ValueError): self.run_clock()

    def test_overlap_answer_rejected(self):
        self.review['clips']['c']['segments'].append(dict(start_s=.5, end_s=1., label='other_or_none'))
        with self.assertRaises(ValueError): self.run_clock()

    def test_boundary_context(self):
        self.review['clips']['c']['segments'] = [dict(start_s=0., end_s=.5, label='other_or_none'), dict(start_s=.5, end_s=2., label='heel_control_visible')]
        c = self.run_clock(); self.assertTrue(c['window_crosses_semantic_boundary'])
        self.assertAlmostEqual(c['distance_to_segment_edge_s'], .14)
        self.review['clips']['c']['segments'][0]['label'] = 'heel_control_visible'
        self.assertFalse(self.run_clock()['window_crosses_semantic_boundary'])

    def test_frame_triplet(self):
        c = self.run_clock(); self.assertEqual([f['native_index'] for f in c['display_frames']], [0, 8, 15])
        self.assertEqual(c['evidence'], ['heel_control', 'leg_control'])

    def test_group_stats_denominator(self):
        u = [dict(source_group=g) for g in ('a', 'a', 'b', 'b')]
        y = np.array([0, 1, 0, -100]); ll = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        s = m.group_stats(u, y, [0, 1, 2, 3], ll)
        self.assertEqual(s['both_class_groups'], 1); self.assertEqual(s['macro_balanced_accuracy'], 1.)
        self.assertEqual(s['pooled']['known_centers'], 3)
        self.assertEqual(s['constant_both_class_groups'], 0)
        with self.assertRaises(ValueError): m.group_stats(u, y, [0, 0], ll[:2])

    def test_example_selection_not_relabel(self):
        u = [dict(source_group='s', reference_set='r', key=str(i), clip='c') for i in range(4)]
        y = np.array([1, 1, 0, -100]); pred = np.array([0, 0, 1, 0])
        clocks = [dict(distance_to_segment_edge_s=v) for v in (.1, .5, .3, .9)]
        a = m.choose_examples(u, y, pred, clocks)
        self.assertEqual([e['outcome'] for e in a], ['FN', 'FP'])
        self.assertEqual(a[0]['index'], 1); self.assertEqual(a[0]['target'], 1)
        self.assertEqual(a[0]['label_correctness'], 'not adjudicated')

    def test_tie_earliest(self):
        u = [dict(source_group='s', reference_set='r', key=str(i), clip='c') for i in range(2)]
        a = m.choose_examples(u, np.array([1, 1]), np.array([1, 1]), [dict(distance_to_segment_edge_s=.5)]*2)
        self.assertEqual(a[0]['index'], 0)

    def test_read_only_protocol(self):
        for k in ('optimizer_steps', 'encoder_updates', 'annotation_writes'): self.assertEqual(m.PROTOCOL[k], 0)
        self.assertFalse(m.PROTOCOL['auto_relabel']); self.assertIsNone(m.PROTOCOL['reviewer_count_causal_effect'])
        self.assertFalse(m.PROTOCOL['visibility_ground_truth']); self.assertTrue(m.PROTOCOL['training_scores_are_resubstitution'])


if __name__ == '__main__': unittest.main()
