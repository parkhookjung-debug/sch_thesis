import unittest
import copy

from contact_pose_probe import automatic_pair
from contact_learning_audit import equal_state
import torch


class ContactProbeTests(unittest.TestCase):
    def person(self,x,span=20):
        points=[[x,20.] for _ in range(17)]
        points[5]=[x,30.];points[6]=[x+span,30.]
        return dict(xy=points,scores=[.9]*17,box=[x-5,0,x+span+5,100])

    def test_missing_upper_pair_withheld(self):
        for candidates in ([],[self.person(20)]):
            pair,_=automatic_pair(candidates,200,200)
            self.assertIsNone(pair)

    def test_pair_is_unverified_and_current(self):
        candidates=[self.person(20),self.person(80)]
        original=copy.deepcopy(candidates)
        pair,groups=automatic_pair(candidates,200,200)
        self.assertEqual(pair['representatives'],[0,1])
        self.assertEqual(candidates,original)
        self.assertTrue(all(g['identity_verified'] is False for g in groups['groups']))
        self.assertIn('not_verified',pair['selection'])

    def test_large_person_is_not_claimed_to_be_athlete(self):
        pair,groups=automatic_pair([self.person(10,10),self.person(50,25),self.person(110,20)],200,200)
        self.assertEqual(pair['representatives'],[1,2])
        self.assertIsNone(groups['selected_athlete_pair'])

    def test_bad_box_rejected(self):
        candidates=[self.person(20),self.person(80)]
        candidates[0]['box'][0]=float('nan')
        with self.assertRaises(ValueError): automatic_pair(candidates,200,200)

    def test_recursive_resume_state_comparison(self):
        a=dict(weights=torch.ones(3),optimizer=[dict(step=torch.tensor(2))])
        b=copy.deepcopy(a)
        self.assertTrue(equal_state(a,b))
        b['optimizer'][0]['step']+=1
        self.assertFalse(equal_state(a,b))


if __name__=='__main__':unittest.main()
