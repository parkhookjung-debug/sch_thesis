import unittest

import numpy as np

from heel_video_prepare_v45 import frame_order,SETTINGS
from heel_video_compare_v45 import video_rows,fit_head,PROTOCOL


class VideoTests(unittest.TestCase):
    def test_order_preserves_all_frames(self):
        self.assertEqual(frame_order('mvit_ordered'),list(range(16)))
        self.assertEqual(frame_order('r3d_ordered'),list(range(16)))

    def test_reversed_same_content(self):
        self.assertEqual(frame_order('mvit_reversed'),list(range(15,-1,-1)))
        self.assertEqual(sorted(frame_order('mvit_reversed')),frame_order('mvit_ordered'))

    def test_static_uses_real_native_center(self):
        self.assertEqual(frame_order('mvit_static_center'),[8]*16)

    def test_unknown_order_rejected(self):
        with self.assertRaises(ValueError):frame_order('unknown')

    def test_exact_mapping_and_aux_not_fabricated(self):
        a=np.vstack([np.ones(768),np.full(768,2.)]);r=video_rows(a,[2,0],4,768)
        self.assertEqual(r[2,0],1.);self.assertEqual(r[0,0],2.);self.assertTrue((r[1]==0).all())

    def test_duplicate_or_outside_mapping_rejected(self):
        for indices in ([0,0],[0,4]):
            with self.assertRaises(ValueError):video_rows(np.ones((2,768)),indices,4,768)

    def test_feature_contract_rejected(self):
        with self.assertRaises(ValueError):video_rows(np.ones((2,512)),[0,1],4,768)

    def test_nonfinite_video_rejected(self):
        a=np.ones((2,768));a[0,0]=np.nan
        with self.assertRaises(ValueError):video_rows(a,[0,1],4,768)

    def test_both_head_capacities_work_and_updates_are_real(self):
        for dim,parameters in [(512,1026),(768,1538)]:
            x=np.zeros((4,dim),np.float32);x[:2,0]=1.;x[2:,1]=1.
            r=fit_head(x,np.array([0,0,1,1]),x,2701)
            self.assertEqual(r['parameters'],parameters);self.assertEqual(r['steps'],100)
            self.assertLess(r['final_loss'],r['initial_loss'])

    def test_same_seed_and_capacity_initialization(self):
        x=np.eye(4,768,dtype=np.float32);y=np.array([0,0,1,1])
        a=fit_head(x,y,x,2701);b=fit_head(x,y,x,2701)
        self.assertEqual(a['initial_sha256'],b['initial_sha256'])
        self.assertTrue(np.array_equal(a['predictions'],b['predictions']))

    def test_unknown_training_labels_rejected(self):
        with self.assertRaises(ValueError):fit_head(np.ones((4,768)),np.array([0,0,1,-100]),np.ones((2,768)),2701)

    def test_no_clinical_or_independent_claim(self):
        self.assertFalse(PROTOCOL['promoted_model']);self.assertFalse(PROTOCOL['independent_test'])
        self.assertIsNone(PROTOCOL['clinical_results']);self.assertEqual(SETTINGS['encoder_updates'],0)
        self.assertFalse(PROTOCOL['threshold_tuning'])


if __name__=='__main__':unittest.main()
