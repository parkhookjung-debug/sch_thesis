import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from environment_video_prepare import validate_manifest
from environment_pose_probe import availability, diagnostics, read_image, render
from environment_report import relocated, compact_panel


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(fractions=[.10, .25, .40, .55, .70, .85], selection_before_model_outputs=True,
            sources=[dict(video_id=vid, url='https://www.youtube.com/watch?v='+vid,
                          duration_s=400, leakage_group='same_athlete')
                     for vid in ('w-W0ug7Edag', '7k9gz9O2CWE', 'BUsPuOYclnQ')])

    def test_three_bounded_sources(self):
        self.assertEqual(len(validate_manifest(self.cfg)), 3)

    def test_duplicate_rejected(self):
        self.cfg['sources'][1] = copy.deepcopy(self.cfg['sources'][0])
        with self.assertRaises(ValueError):
            validate_manifest(self.cfg)

    def test_unsafe_id_rejected(self):
        self.cfg['sources'][0]['video_id'] = '../bad'
        with self.assertRaises(ValueError):
            validate_manifest(self.cfg)

    def test_url_mismatch_rejected(self):
        self.cfg['sources'][0]['url'] = 'https://example.com'
        with self.assertRaises(ValueError):
            validate_manifest(self.cfg)

    def test_long_source_rejected(self):
        self.cfg['sources'][0]['duration_s'] = 1201
        with self.assertRaises(ValueError):
            validate_manifest(self.cfg)

    def test_sampling_change_rejected(self):
        self.cfg['fractions'][0] = .2
        with self.assertRaises(ValueError):
            validate_manifest(self.cfg)


class DiagnosticTests(unittest.TestCase):
    def person(self):
        return dict(xy=[[20., 30.]]*17, scores=[.8]*17)

    def test_availability_is_not_accuracy(self):
        d = diagnostics([self.person(), self.person()], 100, 100, .3)
        self.assertEqual(d['all_person_lower_available'], 12)
        self.assertEqual(d['all_person_complete_leg_chains'], 4)
        self.assertIsNone(d['accuracy'])
        self.assertIsNone(d['athlete_detection_rate'])
        self.assertFalse(d['identity_verified'])

    def test_empty_outputs(self):
        self.assertEqual(diagnostics([], 100, 100, .3)['all_person_candidates'], 0)

    def test_missing_and_outside_are_not_present(self):
        p = self.person()
        p['xy'][11] = [-1, -1]
        p['xy'][12] = [100, 10]
        p['scores'][13] = .2
        valid = availability(p['xy'], p['scores'], 100, 100, .3)
        self.assertFalse(valid[11:14].any())

    def test_nonfinite_is_not_present(self):
        p = self.person()
        p['xy'][15] = [float('nan'), 20]
        p['scores'][16] = float('inf')
        self.assertFalse(availability(p['xy'], p['scores'], 100, 100, .3)[15:].any())

    def test_bad_schema(self):
        with self.assertRaises(ValueError):
            availability([[1, 2]], [1], 10, 10, .3)

    def test_unicode_path_and_portrait(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'\uacbd\ub85c.png'
            Image.new('RGB', (60, 120), (30, 80, 140)).save(path)
            im = read_image(path)
            self.assertEqual(im.shape, (120, 60, 3))
            panel = render(im, [], .3, 'test')
            self.assertEqual(panel.size, (600, 700))
            self.assertGreater(np.asarray(panel).std(), 0)

    def test_relocation_preserves_unmapped_source(self):
        source = Path('D:/existing/frame.png')
        self.assertEqual(relocated(source, [{'from':'C:/new', 'to':'D:/new'}]), source)

    def test_relocation_does_not_use_string_prefix(self):
        source = Path('C:/new_other/frame.png')
        self.assertEqual(relocated(source, [{'from':'C:/new', 'to':'D:/new'}]), source)

    def test_relocation_maps_descendant(self):
        self.assertEqual(relocated('C:/new/a/frame.png', [{'from':'C:/new', 'to':'D:/new'}]),
                         Path('D:/new/a/frame.png'))

    def test_compact_landscape_preserves_image(self):
        im = np.full((480, 854, 3), [30, 80, 140], dtype=np.uint8)
        panel = compact_panel(im, [], .3, 'test')
        self.assertEqual(panel.width, 600)
        self.assertLess(panel.height, 400)
        self.assertGreater((np.asarray(panel)[:,:,0] == 140).sum(), 100000)


if __name__ == '__main__':
    unittest.main()
