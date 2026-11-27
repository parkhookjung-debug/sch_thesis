import copy
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from publisher_weak_data import FLIP17, checked_path, load_candidates, weak_targets23, flip_sample
from recovery_probe import atomic_json, digest
from bjj_training_data import validate_manifest


class WeakDataTests(unittest.TestCase):
    def row(self):
        points = [dict(xy=[20.+j,30.],publisher_score=.9,visibility=None,
                       label_origin='publisher_auto_pose_with_manual_selection') for j in range(17)]
        return dict(width=100,height=80,bbox_xyxy=[10,10,90,70],keep_indices=list(range(17)),
                    owner_hypothesis='synthetic',hold_reason='synthetic',keypoints=points)

    def fixture(self, root):
        row = self.row()
        cv2.imwrite(str(root/'image.jpg'),np.zeros((80,100,3),dtype=np.uint8))
        source = dict(dataset_kind='publisher_weak_pretraining_candidates',rows=[dict(
            image_id='synthetic',image_file='image.jpg',image_sha256=digest(root/'image.jpg'),
            width=100,height=80,conservative_subject_pool_group='synthetic:pool',
            subjects=[dict(publisher_instance_id='pose1',keypoints=row['keypoints'])])])
        atomic_json(root/'candidates.json',source)
        atomic_json(root/'manifest.json',{'files':{n:digest(root/n) for n in ('image.jpg','candidates.json')}})
        review = dict(schema_version=1,source_manifest_sha256=digest(root/'manifest.json'),
                      reviewer_kind='AI_developer_nonblind_quality_screen_not_expert_GT',
                      optimization_authorized=False,score_threshold=.5,
                      rows=[dict(image_id='synthetic',publisher_instance_id='pose1',
                                 **{k:row[k] for k in ('bbox_xyxy','keep_indices','owner_hypothesis','hold_reason')})])
        atomic_json(root/'review.json',review)
        return review

    def test_extra_six_zero(self):
        xy, weights, reasons = weak_targets23(self.row(),.5)
        self.assertEqual(xy.shape,(1,23,2))
        self.assertEqual(weights[0,:17].sum(),17)
        self.assertEqual(weights[0,17:].sum(),0)
        self.assertEqual(reasons,[[] for _ in range(17)])

    def test_score_above_one_becomes_binary_not_probability_weight(self):
        row = self.row()
        row['keypoints'][0]['publisher_score'] = 1.12
        _, weights, _ = weak_targets23(row,.5)
        self.assertEqual(weights[0,0],1)
        self.assertEqual(row['keypoints'][0]['publisher_score'],1.12)

    def test_developer_hold_overrides_high_score(self):
        row = self.row()
        row['keep_indices'] = [0]
        xy, weights, reasons = weak_targets23(row,.5)
        self.assertEqual(weights.sum(),1)
        self.assertIn('developer_hold',reasons[13])
        np.testing.assert_equal(xy[0,13],row['keypoints'][13]['xy'])

    def test_low_score_masked(self):
        row = self.row()
        row['keypoints'][13]['publisher_score'] = .49
        self.assertEqual(weak_targets23(row,.5)[1][0,13],0)

    def test_outside_image_preserved_masked(self):
        row = self.row()
        row['keypoints'][0]['xy'] = [-1,20]
        xy, weights, reasons = weak_targets23(row,.5)
        self.assertEqual(xy[0,0,0],-1)
        self.assertEqual(weights[0,0],0)
        self.assertIn('outside_image',reasons[0])

    def test_outside_crop_masked(self):
        row = self.row()
        row['keypoints'][0]['xy'] = [95,20]
        self.assertIn('outside_developer_crop',weak_targets23(row,.5)[2][0])

    def test_visibility_cannot_be_fabricated(self):
        row = self.row()
        row['keypoints'][0]['visibility'] = 'visible'
        with self.assertRaises(ValueError):
            weak_targets23(row,.5)

    def test_invalid_keep_rejected(self):
        for keep in ([0,0],[23],[True],[],[-1]):
            row = self.row()
            row['keep_indices'] = keep
            with self.assertRaises(ValueError):
                weak_targets23(row,.5)

    def test_invalid_score_and_threshold_rejected(self):
        for value in (True,float('nan'),float('inf'),None):
            row = self.row()
            row['keypoints'][0]['publisher_score'] = value
            with self.assertRaises(ValueError):
                weak_targets23(row,.5)
            with self.assertRaises(ValueError):
                weak_targets23(self.row(),value)

    def test_invalid_bbox_rejected(self):
        row = self.row()
        row['bbox_xyxy'] = [30,10,20,70]
        with self.assertRaises(ValueError):
            weak_targets23(row,.5)

    def test_flip_permutation_and_double_flip(self):
        row = self.row()
        row['keep_indices'] = [0,13,16]
        image = np.arange(80*100*3,dtype=np.uint8).reshape(80,100,3)
        flipped, new_image = flip_sample(row,image)
        self.assertEqual(flipped['keep_indices'],[0,14,15])
        self.assertEqual(flipped['keypoints'][14]['xy'],[66.,30.])
        restored, old_image = flip_sample(flipped,new_image)
        self.assertEqual(restored,row)
        np.testing.assert_equal(image,old_image)

    def test_flip_boundary_fractional_and_full_image_box(self):
        row = self.row()
        row['bbox_xyxy'] = [0,0,99,79]
        row['keypoints'][13]['xy'] = [98.9,79]
        row['keypoints'][14]['xy'] = [0,0]
        image = np.zeros((80,100,3),dtype=np.uint8)
        flipped,_ = flip_sample(row,image)
        a = weak_targets23(row,.5)[1][0,:17]
        b = weak_targets23(flipped,.5)[1][0,:17]
        np.testing.assert_equal(b,a[FLIP17])

    def test_load_keeps_candidate_route_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            before = digest(root/'candidates.json')
            rows,images,_ = load_candidates(root,root/'review.json')
            self.assertEqual(digest(root/'candidates.json'),before)
            self.assertEqual(rows[0]['split'],'development_quarantine')
            self.assertFalse(rows[0]['training_eligible'])
            self.assertIsNone(rows[0]['global_athlete_id'])
            self.assertEqual(len(images),1)

    def test_tampered_source_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            (root/'image.jpg').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'packet changed'):
                load_candidates(root,root/'review.json')

    def test_duplicate_or_missing_decision_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = self.fixture(root)
            for rows in ([],review['rows']*2):
                changed = dict(review,rows=rows)
                atomic_json(root/'review.json',changed)
                with self.assertRaises(ValueError):
                    load_candidates(root,root/'review.json')

    def test_optimization_flag_cannot_enable_candidate_loader_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = self.fixture(root)
            review['optimization_authorized'] = True
            atomic_json(root/'review.json',review)
            with self.assertRaisesRegex(ValueError,'Candidate-only'):
                load_candidates(root,root/'review.json')

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inner = root/'inside'
            inner.mkdir()
            (root/'outside').write_bytes(b'x')
            with self.assertRaises(ValueError):
                checked_path(inner,'../outside')

    def test_existing_reviewed_trainer_still_rejects_route(self):
        with self.assertRaisesRegex(ValueError,'Reviewed BJJ manifest required'):
            validate_manifest(dict(schema_version=1,dataset_kind='publisher_weak_pretraining_candidates'),'.')


if __name__ == '__main__':
    unittest.main()
