import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from recovery_probe import atomic_json
from two_only_refine import (CLIPS, SETTINGS, validate_tasks, upper_prompts,
                             select_prompts, checkpoint, validate_dependency,
                             save_case, diagnostics)


def person():
    return dict(xy=[[50+j, 80+j] for j in range(17)], scores=[.9]*17)


def tasks():
    rows = []
    for clip, vid in CLIPS.items():
        for i in range(21):
            rows.append(dict(clip=clip, video_id=vid, frame=100+3*i, pts_s=1+i/10,
                shot=0, width=640, height=360, slots=[dict(detector_box=[10, 20, 200, 300], current_rtmo=person())]*2))
    return rows


class ScopeTests(unittest.TestCase):
    def test_exact_scope(self):
        validate_tasks(tasks())

    def test_third_person_clip_rejected(self):
        t = tasks()
        t[-1]['clip'] = 'competition_referee'
        with self.assertRaises(ValueError):
            validate_tasks(t)

    def test_changed_video_rejected(self):
        t = tasks()
        t[0]['video_id'] = 'BUsPuOYclnQ'
        with self.assertRaises(ValueError):
            validate_tasks(t)

    def test_one_slot_withheld_contract(self):
        t = tasks()
        t[2]['slots'] = t[2]['slots'][:1]
        with self.assertRaises(ValueError):
            validate_tasks(t)

    def test_reordered_sequence_rejected(self):
        t = tasks()
        t[0], t[1] = t[1], t[0]
        with self.assertRaises(ValueError):
            validate_tasks(t)

    def test_shot_change_rejected(self):
        t = tasks()
        t[3]['shot'] = 1
        with self.assertRaises(ValueError):
            validate_tasks(t)

    def test_invalid_box_rejected(self):
        t = copy.deepcopy(tasks())
        t[2]['slots'][0]['detector_box'][2] = 9
        with self.assertRaises(ValueError):
            validate_tasks(t)

    def test_fixed_prompt_mapping(self):
        p = upper_prompts(person())
        self.assertEqual(p['joint_indices'], [0, 5, 6])
        self.assertFalse(p['owner_verified'])

    def test_not_enough_current_points_withheld(self):
        p = person()
        p['scores'][5] = p['scores'][6] = .1
        self.assertEqual(upper_prompts(p)['xy'], [])

    def test_duplicate_points_not_multiple_prompts(self):
        p = person()
        p['xy'][0] = p['xy'][5] = p['xy'][6]
        self.assertEqual(upper_prompts(p)['xy'], [])

    def test_off_image_points_excluded(self):
        p = person()
        p['xy'][0] = [-1, 10]
        self.assertEqual(upper_prompts(p)['joint_indices'], [5, 6])

    def test_nan_point_rejected(self):
        p = person()
        p['xy'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            upper_prompts(p)

    def test_visibility_not_oks_selection(self):
        xy = np.tile([[10., 20.]], (23, 1))
        vis = np.arange(23)/23
        p = select_prompts(xy, vis, 640, 360)
        self.assertEqual(p['joint_indices'], [22, 21, 20])

    def test_visibility_off_image_excluded(self):
        xy = np.tile([[10., 20.]], (23, 1))
        xy[22] = [-1, 20]
        p = select_prompts(xy, np.arange(23)/23, 640, 360)
        self.assertEqual(p['joint_indices'], [21, 20, 19])

    def test_settings_do_not_enable_risk_or_negatives(self):
        self.assertIsNone(SETTINGS['risk_warning'])
        self.assertFalse(SETTINGS['negative_prompts'])
        self.assertEqual(SETTINGS['training_updates'], 0)

    def test_checkpoint_dependency_hash_guard(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)
            cp = checkpoint(f, {'a': 1})
            for i in range(42):
                save_case(f, cp, i, {'index': i}, [])
            validate_dependency(f)
            atomic_json(f/'frame_000.json', {'tampered': True})
            with self.assertRaises(ValueError):
                validate_dependency(f)

    def test_incomplete_dependency_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)
            checkpoint(f, {'a': 1})
            with self.assertRaises(ValueError):
                validate_dependency(f)

    def test_changed_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)
            checkpoint(f, {'a': 1})
            with self.assertRaises(ValueError):
                checkpoint(f, {'a': 2})

    def test_diagnostics_never_certify(self):
        xy = np.tile([[30., 40.]], (2, 23, 1))
        fields = {k:np.ones((2, 23)) for k in ('keypoints_probs', 'keypoints_visible')}
        result = diagnostics(xy, fields, tasks()[2])
        self.assertEqual(result['near_same_named_lower'], 4)
        self.assertIsNone(result['independent_accuracy'])
        self.assertFalse(result['measurement_eligible'])
        self.assertIsNone(result['risk_warning'])


if __name__ == '__main__':
    unittest.main()
