import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bjj_training_data import candidate_audit, synthetic_fixture, targets23, validate_manifest
from bjj_head_train import run, verify_progress
from recovery_probe import atomic_json, digest


class TrainingContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture, images = synthetic_fixture()
        self.rows = []
        for i, sample in enumerate(fixture['rows']):
            row = copy.deepcopy(sample)
            name = f'{i}.png'
            cv2.imwrite(str(self.root/name),images[row['sample_id']])
            row.update(image_file=name,image_sha256=digest(self.root/name),
                usage_cleared=True,image_verified=True,labels_reviewed=True,group_verified=True,
                task='body_pose_no_mask',label_origin='human_reviewed',athlete_id=f'athlete{i}',
                reviewer_ids=['unit_test_fixture_not_real_reviewer'],review_reference='fixture',
                usage_reference='fixture',group_ids=[f'bout{i}',f'athlete{i}'])
            self.rows.append(row)
        self.manifest = {'schema_version':1,'dataset_kind':'reviewed_bjj','rows':self.rows}

    def test_reviewed_contract_fixture(self):
        rows, images = validate_manifest(self.manifest,self.root)
        self.assertEqual(len(rows),3)
        self.assertEqual(images['fixture_0'].shape,(256,192,3))

    def test_missing_targets_zero_weight(self):
        xy, weights = targets23(self.rows[0]['keypoints'],192,256)
        self.assertEqual(xy.shape,(1,23,2))
        self.assertEqual(weights.sum(),14)
        self.assertFalse(weights[0,17:].any())
        self.assertFalse(weights[0,[1,4,8]].any())

    def test_nonvisible_coordinates_rejected(self):
        for visibility in ('occluded','out_of_frame','unlabeled'):
            points=copy.deepcopy(self.rows[0]['keypoints'])
            points[0]['visibility']=visibility
            with self.subTest(visibility=visibility), self.assertRaises(ValueError):
                targets23(points,192,256)

    def test_invalid_targets(self):
        for value in ([192,0],[-1,0],[np.nan,0],[1],None):
            points=copy.deepcopy(self.rows[0]['keypoints'])
            points[0]['xy']=value
            with self.subTest(value=value), self.assertRaises(ValueError):
                targets23(points,192,256)

    def test_all_missing_rejected(self):
        with self.assertRaises(ValueError):
            targets23([{'visibility':'unlabeled','xy':None}]*17,192,256)

    def test_wrong_channel_count(self):
        with self.assertRaises(ValueError):
            targets23(self.rows[0]['keypoints']+[None],192,256)

    def test_readiness_flags(self):
        for key in ('usage_cleared','image_verified','labels_reviewed','group_verified'):
            manifest=copy.deepcopy(self.manifest)
            manifest['rows'][0][key]='true'
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_manifest(manifest,self.root)

    def test_candidate_origin_rejected(self):
        self.rows[0]['label_origin']='publisher_model_candidate'
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_synthetic_manifest_rejected(self):
        with self.assertRaises(ValueError):
            validate_manifest(synthetic_fixture()[0],self.root)

    def test_group_leakage(self):
        self.rows[2]['group_ids']=self.rows[0]['group_ids']
        with self.assertRaisesRegex(ValueError,'leakage'):
            validate_manifest(self.manifest,self.root)

    def test_image_leakage(self):
        self.rows[2]['image_file']=self.rows[0]['image_file']
        self.rows[2]['image_sha256']=self.rows[0]['image_sha256']
        with self.assertRaisesRegex(ValueError,'leakage'):
            validate_manifest(self.manifest,self.root)

    def test_athlete_leakage_without_shared_group_label(self):
        self.rows[2]['athlete_id']=self.rows[0]['athlete_id']
        with self.assertRaisesRegex(ValueError,'leakage'):
            validate_manifest(self.manifest,self.root)

    def test_test_only_not_trainable(self):
        for row in self.rows:
            row['split']='test'
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_checksum_rejected(self):
        self.rows[0]['image_sha256']='0'*64
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_bad_crop(self):
        self.rows[0]['bbox_xyxy']=[0,0,0,100]
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_no_review_reference(self):
        self.rows[0]['review_reference']=''
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_path_escape(self):
        self.rows[0]['image_file']=str((self.root/'0.png').resolve())
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_duplicate_sample_id(self):
        self.rows[1]['sample_id']=self.rows[0]['sample_id']
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest,self.root)

    def test_smoke_fixture_deterministic(self):
        a, ai = synthetic_fixture()
        b, bi = synthetic_fixture()
        self.assertEqual(a,b)
        self.assertTrue(all(np.array_equal(ai[k],bi[k]) for k in ai))

    def test_audit_never_approves_missing_metadata(self):
        result=candidate_audit({'items':[{'image_id':'x'}]})
        self.assertEqual(result['eligible_images'],0)
        self.assertFalse(result['labels_automatically_approved'])

    def test_unreviewed_rejected_before_model(self):
        manifest=self.root/'manifest.json'
        atomic_json(manifest,{'items':[]})
        args=SimpleNamespace(mode='reviewed',manifest=manifest,data_root=self.root)
        with patch('bjj_head_train.load_model') as load:
            with self.assertRaises(ValueError):
                run(args)
            load.assert_not_called()


class ProgressTests(unittest.TestCase):
    def test_empty_output(self):
        with tempfile.TemporaryDirectory() as folder:
            result=verify_progress(Path(folder),{'total_steps':4})
            self.assertEqual(result['step'],0)

    def test_changed_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            atomic_json(root/'progress.json',{'provenance':{'total_steps':3}})
            with self.assertRaises(ValueError):
                verify_progress(root,{'total_steps':4})

    def test_corrupt_state_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'step_00001.pt').write_bytes(b'not a checkpoint')
            provenance={'total_steps':4}
            atomic_json(root/'progress.json',{'provenance':provenance,'step':1,'status':'in_progress',
                'state_file':'step_00001.pt','state_sha256':'0'*64})
            with self.assertRaises(ValueError):
                verify_progress(root,provenance)

    def test_checkpoint_path_not_trusted(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            provenance={'total_steps':4}
            atomic_json(root/'progress.json',{'provenance':provenance,'step':1,'status':'in_progress',
                'state_file':'../outside.pt','state_sha256':'0'*64})
            with self.assertRaises(ValueError):
                verify_progress(root,provenance)


if __name__ == '__main__':
    unittest.main()
