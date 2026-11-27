import copy
import unittest
import numpy as np

from heel_interaction_roi_v41 import region


def pair():
    people=[]
    for offset in (0,140):
        xy=np.array([[60+offset+i*3,60+i*6] for i in range(17)],dtype=float)
        people.append(dict(xy=xy.tolist(),scores=[.9]*17,detector_score=.8))
    people[0]['xy'][7]=[160,160]; people[0]['xy'][9]=[200,180]
    people[1]['xy'][13]=[230,220]; people[1]['xy'][15]=[220,180]
    return people


class RegionTests(unittest.TestCase):
    def test_hypothesis_not_semantic_truth(self):
        r=region(pair()); self.assertEqual(r['status'],'interaction_context_hypothesis')
        self.assertFalse(r['semantic_contact_verified']); self.assertFalse(r['physical_identity_verified'])

    def test_not_force_two(self):
        for people in ([],pair()[:1],pair()+[dict(xy=[[500,40]]*17,scores=[.9]*17,detector_score=.7)]):
            self.assertEqual(region(people)['status'],'full_scene_fallback')

    def test_low_confidence_not_contact(self):
        p=pair()
        for person in p: person['scores']=[.1]*17
        self.assertEqual(region(p)['status'],'full_scene_fallback')

    def test_far_apart_not_contact(self):
        p=pair(); p[0]['xy']=[[40,60]]*17; p[1]['xy']=[[590,300]]*17
        self.assertEqual(region(p)['status'],'full_scene_fallback')

    def test_upper_context_in_crop(self):
        p=pair(); p[0]['xy'][5]=[70,45]
        box=region(p)['bounds']; self.assertLessEqual(box[0],70); self.assertLessEqual(box[1],45)

    def test_unordered_players_same_crop(self):
        p=pair(); self.assertEqual(region(p)['bounds'],region(p[::-1])['bounds'])

    def test_no_mutation(self):
        p=pair(); before=copy.deepcopy(p); region(p); self.assertEqual(p,before)


if __name__=='__main__': unittest.main()
