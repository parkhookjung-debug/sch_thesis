import copy
import unittest
from vicos_hard_packet import mask_only_ids


class HardPacketTests(unittest.TestCase):
    def reviews(self):
        point=dict(source_progress_sha256='source',excluded_images={'bad':'uncertain points'},
                   reviewer_kind='AI_developer_nonblind_exclusion_only_not_expert_GT',
                   coordinates_edited=False,independent_ground_truth=False)
        mask=copy.deepcopy(point); mask['excluded_images']['mask']='merged mask'
        return point,mask

    def test_only_mask_exclusions(self):
        a,b=self.reviews()
        self.assertEqual(mask_only_ids(a,b),['mask'])
        self.assertIn('bad',a['excluded_images'])

    def test_changed_source_rejected(self):
        a,b=self.reviews(); b['source_progress_sha256']='other'
        with self.assertRaises(ValueError): mask_only_ids(a,b)

    def test_lost_point_exclusion_rejected(self):
        a,b=self.reviews(); del b['excluded_images']['bad']
        with self.assertRaises(ValueError): mask_only_ids(a,b)

    def test_ground_truth_promotion_rejected(self):
        a,b=self.reviews(); b['independent_ground_truth']=True
        with self.assertRaises(ValueError): mask_only_ids(a,b)

    def test_coordinate_edit_rejected(self):
        a,b=self.reviews(); b['coordinates_edited']=True
        with self.assertRaises(ValueError): mask_only_ids(a,b)


if __name__=='__main__': unittest.main()
