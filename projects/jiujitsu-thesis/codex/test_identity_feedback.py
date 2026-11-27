import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('identity_feedback_backend', Path(__file__).parent/'identity_review_app/server.py')
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


def packet():
    return dict(packet_id='fixed-test-packet', frames=[dict(index=0, width=640, height=480), dict(index=1, width=640, height=480)])


class IdentityFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.packet = packet()
        self.value = backend.blank_feedback(self.packet)

    def athlete(self):
        return self.value['reviews']['0']['upper_motion']['athletes']['A']

    def test_blank_is_not_gt(self):
        backend.validate(self.value, self.packet)
        self.assertTrue(self.value['not_ground_truth'])
        self.assertTrue(self.value['model_assisted'])

    def test_point_feedback_without_forcing_identity_approval(self):
        self.athlete()['points']['neck'] = dict(visibility='visible', xy=[100., 150.])
        backend.validate(self.value, self.packet)
        self.assertEqual(self.athlete()['identity'], 'unreviewed')

    def test_nonvisible_coordinates_rejected(self):
        self.athlete()['points']['neck'] = dict(visibility='occluded', xy=[100, 150])
        with self.assertRaises(ValueError):
            backend.validate(self.value, self.packet)

    def test_nonfinite_boolean_and_outside_rejected(self):
        for xy in ([640, 20], [-1, 20], [20, 480], [float('nan'), 0], [True, 4]):
            self.athlete()['points']['neck'] = dict(visibility='visible', xy=xy)
            with self.assertRaises(ValueError):
                backend.validate(self.value, self.packet)

    def test_immutable_provenance(self):
        for key, value in (('not_ground_truth', False), ('packet_id', 'other'), ('model_assisted', False), ('schema', True)):
            bad = copy.deepcopy(self.value)
            bad[key] = value
            with self.assertRaises(ValueError):
                backend.validate(bad, self.packet)

    def test_method_and_frame_not_removable(self):
        del self.value['reviews']['0']['full_control']
        with self.assertRaises(ValueError):
            backend.validate(self.value, self.packet)

    def test_owner_requires_wrong_identity(self):
        self.athlete()['prediction_owner'] = 'B'
        with self.assertRaises(ValueError):
            backend.validate(self.value, self.packet)
        self.athlete()['identity'] = 'wrong_athlete'
        backend.validate(self.value, self.packet)

    def test_method_feedback_separate(self):
        self.athlete()['identity'] = 'correct'
        self.assertEqual(self.value['reviews']['0']['full_control']['athletes']['A']['identity'], 'unreviewed')
        self.assertEqual(self.value['reviews']['1']['upper_motion']['athletes']['A']['identity'], 'unreviewed')

    def test_notes_bounded(self):
        self.value['reviews']['0']['upper_motion']['notes'] = 'x'*2001
        with self.assertRaises(ValueError):
            backend.validate(self.value, self.packet)

    def test_revision_save_reload_and_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = backend.Store(self.packet, tmp)
            first = store.load()
            self.assertEqual(store.save(first['feedback'], first['revision']), first)
            self.athlete()['identity'] = 'correct'
            changed = store.save(self.value, first['revision'])
            self.assertNotEqual(first['revision'], changed['revision'])
            self.assertEqual(backend.Store(self.packet, tmp).load(), changed)
            self.assertEqual(len(list((Path(tmp)/'revisions').glob('*.json'))), 2)

    def test_stale_save_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = backend.Store(self.packet, tmp)
            original = store.load()
            self.athlete()['identity'] = 'correct'
            store.save(self.value, original['revision'])
            with self.assertRaises(backend.Conflict):
                store.save(original['feedback'], original['revision'])

    def test_tampered_revision_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = backend.Store(self.packet, tmp)
            revision = store.load()['revision']
            (Path(tmp)/'revisions'/f'{revision}.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                store.load()

    def test_wrong_packet_cannot_reuse_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend.Store(self.packet, tmp)
            bad = copy.deepcopy(self.packet)
            bad['packet_id'] = 'different'
            with self.assertRaises(ValueError):
                backend.Store(bad, tmp)


if __name__ == '__main__':
    unittest.main()
