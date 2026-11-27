import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from public_mask_packet import select_prompt, verify, load_training_masks
from recovery_probe import atomic_json, digest


def row():
    return dict(width=500,height=400,keep_indices=list(range(17)),
        keypoints=[dict(xy=[20+j*12,30+j*10],publisher_score=.9+j*.001) for j in range(17)])


class MaskPacketTests(unittest.TestCase):
    def test_subset_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            Image.fromarray(np.full((8,8),255,dtype=np.uint8)).save(root/'b_pose1.png')
            atomic_json(root/'progress.json',dict(status='complete',completed=['a','b'],
                provenance=dict(image_ids=['a','b'],sample_ids=['a:pose1','b:pose1']),
                files={'b_pose1.png':digest(root/'b_pose1.png')}))
            result=load_training_masks(root,[dict(sample_id='b:pose1',height=8,width=8)])
            self.assertEqual(int(result['b:pose1'].sum()),64)
            with self.assertRaises(ValueError):
                load_training_masks(root,[dict(sample_id='missing',height=8,width=8)])

    def test_distributed_includes_distal_leg(self):
        self.assertEqual(select_prompt(row(),'distributed')['joint_indices'],[4,6,16])

    def test_bad_policy(self):
        with self.assertRaises(ValueError):
            select_prompt(row(),'invalid')

    def test_distributed_source_groups(self):
        result=select_prompt(row())
        self.assertEqual(result['joint_indices'],[4,6,10])
        self.assertFalse(result['owner_verified'])

    def test_does_not_change_labels(self):
        source=row()
        before=copy.deepcopy(source)
        select_prompt(source)
        self.assertEqual(source,before)

    def test_insufficient_upper_points(self):
        source=row()
        source['keep_indices']=[0,5,11,13,15]
        with self.assertRaises(ValueError):
            select_prompt(source)

    def test_fallback_stays_selected(self):
        source=row()
        source['keep_indices']=[0,1,5,11,13,15]
        self.assertEqual(set(select_prompt(source)['joint_indices']),{0,1,5})

    def test_outside_image(self):
        source=row()
        source['keypoints'][4]['xy']=[600,20]
        with self.assertRaises(ValueError):
            select_prompt(source)

    def test_premature_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                verify(Path(directory),dict(files={},status='complete',completed=[],provenance={'image_ids':['a']}))


if __name__=='__main__':
    unittest.main()
