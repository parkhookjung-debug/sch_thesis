import copy
import unittest
import numpy as np
from heel_hook_rgb_features_v1 import selected_indices,permutation,cosine_distance,l2_features,pose_window,official_crop_bounds


def inputs():
    window=dict(native_indices=list(range(32)),event_labels=None)
    rows=[dict(pose_reference='p') for _ in range(32)]
    people=[]
    for x in (180,420):
        xy=[[x,100] for _ in range(17)]
        xy[5],xy[6]=[x-10,100],[x+10,100]
        xy[11],xy[12]=[x-10,180],[x+10,180]
        people.append(dict(xy=xy,scores=[.9]*17,detector_score=.9))
    cache={'p':dict(people=people)}
    assoc={'p':dict(status='geometry_only_unverified',detection_order=[0,1],rows=[dict(actor_track='g0:T0')])}
    return window,rows,cache,assoc


class Tests(unittest.TestCase):
    def test_temporal_sampling(self):self.assertEqual(selected_indices(inputs()[0]),list(range(0,32,2)))
    def test_bad_window(self):
        for indices in (list(range(31)),[0]*32,list(range(-1,31))):
            with self.assertRaises(ValueError):selected_indices(dict(native_indices=indices,event_labels=None))
    def test_no_labels(self):
        w=inputs()[0];w['event_labels']=['heel_hook']
        with self.assertRaises(ValueError):selected_indices(w)
    def test_permutation(self):
        self.assertEqual(sorted(permutation()),list(range(16)))
        self.assertNotEqual(permutation(),list(range(16)))
        self.assertEqual(permutation(),permutation())
    def test_cosine(self):
        self.assertAlmostEqual(float(cosine_distance([1,0],[1,0])),0)
        self.assertAlmostEqual(float(cosine_distance([1,0],[0,1])),1)
    def test_bad_cosine(self):
        for b in ([0,0],[float('nan'),1],[1,2,3]):
            with self.assertRaises(ValueError):cosine_distance([1,0],b)
    def test_l2(self):self.assertAlmostEqual(float(np.linalg.norm(l2_features([[3,4]])[0])),1)
    def test_zero_l2(self):
        with self.assertRaises(ValueError):l2_features([[0,0]])
    def test_missing_pose_masked(self):
        w,rows,cache,assoc=inputs()
        for r in rows:r['pose_reference']=None
        result=pose_window(w,rows,cache,assoc)
        self.assertFalse(result['mask'].any());self.assertFalse(result['sequence'].any())
        self.assertEqual(result['vector'].shape,(137,))
        self.assertEqual(result['vector'][-1],0)
    def test_valid_shapes(self):
        result=pose_window(*inputs())
        self.assertEqual(result['sequence'].shape,(16,2,17,3))
        self.assertEqual(result['mask'].shape,(16,2,17))
        self.assertEqual(result['vector'].shape,(137,))
        self.assertEqual(result['quality']['associated_frames'],16)
        self.assertFalse(result['quality']['physical_identity_verified'])
    def test_partial_joints_not_filled(self):
        w,rows,cache,assoc=inputs();cache['p']['people'][0]['scores'][15]=0
        result=pose_window(w,rows,cache,assoc)
        self.assertFalse(result['mask'][:,0,15].any())
        self.assertTrue((result['sequence'][:,0,15]==0).all())
    def test_generation_reset(self):
        w,rows,cache,assoc=inputs();cache['q']=copy.deepcopy(cache['p']);assoc['q']=copy.deepcopy(assoc['p'])
        assoc['q']['rows'][0]['actor_track']='g1:T0';rows[30]['pose_reference']='q'
        result=pose_window(w,rows,cache,assoc)
        self.assertTrue(result['quality']['generation_reset']);self.assertFalse(result['mask'].any())
    def test_person_count_not_forced(self):
        w,rows,cache,assoc=inputs();assoc['p']['status']='unknown_person_count'
        self.assertFalse(pose_window(w,rows,cache,assoc)['mask'].any())
    def test_permuted_detections(self):
        a=pose_window(*inputs())
        w,rows,cache,assoc=inputs();cache['p']['people'].reverse();assoc['p']['detection_order']=[1,0]
        b=pose_window(w,rows,cache,assoc)
        np.testing.assert_array_equal(a['sequence'],b['sequence'])
    def test_crop_bounds(self):
        left,top,right,bottom=official_crop_bounds()
        self.assertTrue(0<left<right<640);self.assertTrue(0<top<bottom<360)
    def test_no_input_mutation(self):
        args=inputs();before=copy.deepcopy(args);pose_window(*args);self.assertEqual(args,before)


if __name__=='__main__':unittest.main()
