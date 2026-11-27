import io
import pickle
import unittest
import numpy as np
from harmony_subset import adapt, load_publisher_npy
from harmony_packet_audit import readiness_row
from training_readiness import validate_group_splits


class HarmonyTests(unittest.TestCase):
    def poses(self):
        return {s: np.arange(90, dtype=float).reshape(45, 2) for s in ('aria01', 'aria02')}

    def boxes(self):
        return {s: np.array([0, 0, 100, 100]) for s in ('aria01', 'aria02')}

    def packed(self, obj):
        stream = io.BytesIO()
        np.save(stream, obj)
        return stream.getvalue()

    def test_restricted_array_roundtrip(self):
        obj = load_publisher_npy(self.packed(self.poses()))
        np.testing.assert_equal(obj['aria01'], self.poses()['aria01'])

    def test_arbitrary_global_rejected(self):
        class Evil:
            def __reduce__(self):
                return (eval, ('1+1',))
        with self.assertRaisesRegex(ValueError, 'Disallowed pickle global'):
            load_publisher_npy(self.packed({'aria01': Evil(), 'aria02': np.ones(2)}))

    def test_wrong_container(self):
        with self.assertRaises(ValueError):
            load_publisher_npy(self.packed(np.zeros((45, 2))))

    def test_subjects_not_invented(self):
        with self.assertRaises(ValueError):
            load_publisher_npy(self.packed({'person': np.zeros((45, 2))}))

    def test_mapping_exact(self):
        row = adapt(self.poses(), self.boxes(), 100, 100)[0]
        mapped = row['coco17_semantic_candidates']
        self.assertEqual([p['source_index'] for p in mapped if p], [1, 2, 4, 5, 7, 8])
        self.assertEqual(mapped[13]['xy'], [8.0, 9.0])
        self.assertTrue(all(p is None for p in mapped[:11]))

    def test_no_visibility_or_loss_invention(self):
        row = adapt(self.poses(), self.boxes(), 100, 100)[0]
        self.assertEqual(row['training_loss_weights'], [0]*17)
        self.assertFalse(row['training_eligible'])
        self.assertIsNone(row['global_athlete_id'])
        self.assertIsNone(row['foot_mapping'])
        self.assertIsNone(row['coco17_semantic_candidates'][11]['visibility'])

    def test_shape_rejected(self):
        poses = self.poses()
        poses['aria01'] = np.zeros((17, 3))
        with self.assertRaises(ValueError):
            adapt(poses, self.boxes(), 100, 100)

    def test_nonfinite_rejected(self):
        poses = self.poses()
        poses['aria01'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            adapt(poses, self.boxes(), 100, 100)

    def test_out_of_image_retained_not_visible(self):
        rows = adapt(self.poses(), self.boxes(), 5, 5)
        point = rows[0]['coco17_semantic_candidates'][13]
        self.assertEqual(point['xy'], [8.0, 9.0])
        self.assertFalse(point['in_image'])
        self.assertIsNone(point['visibility'])

    def test_box_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            adapt(self.poses(), {'aria01': np.ones(4)}, 100, 100)

    def test_trailing_bytes_rejected(self):
        with self.assertRaises(ValueError):
            load_publisher_npy(self.packed(self.poses()) + b'junk')

    def test_large_annotation_rejected(self):
        with self.assertRaisesRegex(ValueError, 'too large'):
            load_publisher_npy(b'x' * (128*1024+1))

    def test_actual_contract_has_no_automatic_approval(self):
        sample = {'source': {'sequence': 'synthetic', 'frame': 1}, 'image_verified': True,
                  'split': 'development_quarantine', 'all_camera_group': 'synthetic:seq',
                  'conservative_subject_pool_group': 'synthetic:pool'}
        row = readiness_row(sample, {'publisher_instance_id': 'aria01'})
        with self.assertRaisesRegex(ValueError, 'Unreviewed'):
            validate_group_splits([row])

    def test_synthetic_same_subject_pool_cannot_cross_splits(self):
        common = dict(usage_cleared=True, image_verified=True, labels_reviewed=True,
                      group_verified=True, task='body_pose')
        a = dict(common, group_ids=['synthetic:seq1', 'synthetic:pool'], split='train')
        b = dict(common, group_ids=['synthetic:seq2', 'synthetic:pool'], split='validation')
        with self.assertRaisesRegex(ValueError, 'leakage'):
            validate_group_splits([a, b])


if __name__ == '__main__':
    unittest.main()
