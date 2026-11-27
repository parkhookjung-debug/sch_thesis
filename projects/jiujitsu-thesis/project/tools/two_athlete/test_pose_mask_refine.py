import unittest
import copy
import numpy as np
from pose_mask_refine import mask_diagnostics, select_prompts, validate_prompt_config, developer_prompts


class RefineTests(unittest.TestCase):
    def test_three_visible_in_image(self):
        xy=np.ones((23,2))*10
        xy[22]=[-1,10]
        result=select_prompts(xy,np.linspace(0,1,23),100,100)
        self.assertEqual(result['joint_indices'],[21,20,19])
        self.assertFalse(result['owner_verified'])

    def test_empty_prompts(self):
        result=select_prompts(np.full((23,2),-1),np.ones(23),100,100)
        self.assertEqual(result['xy'],[])

    def test_stable_ties(self):
        result=select_prompts(np.ones((23,2)),np.ones(23),100,100)
        self.assertEqual(result['joint_indices'],[0,1,2])

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            select_prompts(np.ones((23,2)),np.full(23,np.nan),100,100)

    def test_identical_masks_not_two_verified_people(self):
        result=mask_diagnostics(np.ones((2,10,10),dtype=np.uint8))
        self.assertEqual(result['pair_mask_iou'],1)
        self.assertFalse(result['identity_verified'])

    def test_empty_masks(self):
        self.assertIsNone(mask_diagnostics(np.zeros((2,10,10),dtype=np.uint8))['pair_mask_iou'])

    def test_not_binary(self):
        with self.assertRaises(ValueError):
            mask_diagnostics(np.full((2,10,10),2,dtype=np.uint8))


class DeveloperPromptTests(unittest.TestCase):
    def setUp(self):
        self.row = {'video_id':'test','frame':1,'points':{'A':[[1,2],[3,4],[5,6]],'B':[[7,8],[9,10],[11,12]]}}
        self.config = {'not_ground_truth':True,'annotator':'codex_visual_developer','frames':[self.row]}
        self.tasks = [{'video_id':'test','frame':1}]
        self.samples = [(None, {'width':20,'height':20})]

    def test_valid(self):
        validate_prompt_config(self.config,self.tasks,self.samples)

    def test_positive_only(self):
        result=developer_prompts(self.row,'positive')
        self.assertEqual(result[0]['xy'],self.row['points']['A'])
        self.assertEqual(result[1]['labels'],[1,1,1])
        self.assertFalse(result[0]['owner_verified'])

    def test_negative_is_other_target(self):
        original=copy.deepcopy(self.row)
        result=developer_prompts(self.row,'positive_negative')
        self.assertEqual(result[0]['xy'][3:],self.row['points']['B'])
        self.assertEqual(result[1]['xy'][3:],self.row['points']['A'])
        self.assertEqual(result[0]['labels'],[1,1,1,0,0,0])
        self.assertEqual(original,self.row)

    def test_reject_gt_claim(self):
        self.config['not_ground_truth']=False
        with self.assertRaises(ValueError):
            validate_prompt_config(self.config,self.tasks,self.samples)

    def test_reject_order(self):
        self.row['frame']=2
        with self.assertRaises(ValueError):
            validate_prompt_config(self.config,self.tasks,self.samples)

    def test_reject_invalid_points(self):
        for point in ([20,1],[-1,2],[float('nan'),2],[1,float('inf')],[1]):
            config=copy.deepcopy(self.config)
            config['frames'][0]['points']['A'][0]=point
            with self.subTest(point=point),self.assertRaises(ValueError):
                validate_prompt_config(config,self.tasks,self.samples)

    def test_reject_duplicates(self):
        self.row['points']['B'][0]=self.row['points']['A'][0]
        with self.assertRaises(ValueError):
            validate_prompt_config(self.config,self.tasks,self.samples)

    def test_reject_count(self):
        self.row['points']['A'].pop()
        with self.assertRaises(ValueError):
            validate_prompt_config(self.config,self.tasks,self.samples)

    def test_reject_missing_target(self):
        del self.row['points']['B']
        with self.assertRaises(ValueError):
            validate_prompt_config(self.config,self.tasks,self.samples)

    def test_reject_condition(self):
        with self.assertRaises(ValueError):
            developer_prompts(self.row,'unknown')


if __name__=='__main__':
    unittest.main()
