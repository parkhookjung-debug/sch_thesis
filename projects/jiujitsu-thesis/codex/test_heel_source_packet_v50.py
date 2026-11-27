import unittest
import numpy as np
from heel_source_packet_v50 import clip_bounds,block_drafts,RANGES


class PacketTests(unittest.TestCase):
    def test_native_bounds(self):
        self.assertEqual(clip_bounds([0,.03,.06,.09,.12],.025,.1),(1,4))

    def test_end_outside_refused(self):
        with self.assertRaises(ValueError):clip_bounds([0,.03,.06],.02,.1)

    def test_bad_clock_refused(self):
        for t in ([0,0,.1],[0,np.nan,.1],[.1,0,.2]):
            with self.assertRaises(ValueError):clip_bounds(t,0,.1)

    def test_ranges_have_no_background_class(self):
        self.assertNotIn('Hxnxl1YruU8',{r[1] for r in RANGES})
        self.assertEqual(len(RANGES),10);self.assertEqual(len({r[1] for r in RANGES}),5)

    def test_fixed_blocks_partition_complete_clip(self):
        r=block_drafts([dict(reference_time_s=t) for t in (1,5,9)],np.array([1,0,1]),12.)
        self.assertEqual([(s['start_s'],s['end_s']) for s in r],[(0,4),(4,8),(8,12)])
        self.assertTrue(all(not s['verified'] for s in r))

    def test_negative_is_not_other_foot_truth(self):
        r=block_drafts([dict(reference_time_s=1)],np.array([0]),4.)
        self.assertEqual(r[0]['suggested_label'],'unreviewed')

    def test_tie_and_empty_are_unreviewed(self):
        r=block_drafts([dict(reference_time_s=t) for t in (1,2)],np.array([0,1]),8.)
        self.assertTrue(all(s['suggested_label']=='unreviewed' for s in r))

    def test_no_short_tail_blocks(self):
        r=block_drafts([dict(reference_time_s=1)],np.array([1]),12.02)
        self.assertEqual(len(r),4);self.assertTrue(all(3<s['end_s']-s['start_s']<=4 for s in r))

    def test_duplicate_centers_refused(self):
        with self.assertRaises(ValueError):block_drafts([dict(reference_time_s=1)]*2,np.array([1,1]),4.)

    def test_bad_predictions_refused(self):
        with self.assertRaises(ValueError):block_drafts([dict(reference_time_s=1)],np.array([-100]),4.)


if __name__=='__main__':unittest.main()
