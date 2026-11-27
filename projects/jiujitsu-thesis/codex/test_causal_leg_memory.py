import copy
import unittest

import numpy as np

from causal_leg_memory import (descriptor,appearance_distance,candidates,clusters,
    LegMemory,PairSelector)


def sample():
    image=np.zeros((100,240,3),np.uint8);image[:,:,1]=140
    people=[];groups=[];rows=[]
    for index,x in enumerate((30,150)):
        xy=np.zeros((17,2));xy[5]=[x,10];xy[6]=[x+40,10];xy[0]=[x+20,5]
        xy[11]=[x+5,40];xy[12]=[x+35,40]
        xy[13]=[x+5,60];xy[14]=[x+35,60];xy[15]=[x+5,90];xy[16]=[x+35,90]
        person=dict(xy=xy.tolist(),scores=[.9]*17);people.append(person)
        groups.append(dict(representative_xy=person['xy'],representative_scores=person['scores'],source_indices=[index]))
        rows.append(dict(track_id=index+1,state='continued'))
    return image,people,groups,dict(rows=rows,expired_ids=[])


def identity_flow(previous,current,points,old_pts,pts):
    if not old_pts<pts:raise ValueError('Future query')
    return copy.deepcopy(points),False


class MemoryTests(unittest.TestCase):
    def test_descriptor_sum(self):
        image,p,g,u=sample();self.assertAlmostEqual(descriptor(image,[[10,20],[10,60]]).sum(),1)

    def test_descriptor_finite(self):
        image,p,g,u=sample();self.assertTrue(np.isfinite(descriptor(image,[[0,0],[239,99]])).all())

    def test_invalid_image(self):
        with self.assertRaises(ValueError):descriptor(np.zeros((10,10,3)),[[1,1],[2,2]])

    def test_outside(self):
        image,p,g,u=sample()
        with self.assertRaises(ValueError):descriptor(image,[[-1,0],[10,20]])

    def test_distance_identity(self):
        a=np.ones(128)/128;self.assertAlmostEqual(appearance_distance(a,a),0)

    def test_distance_disjoint(self):
        a=np.zeros(128);b=a.copy();a[0]=1;b[1]=1;self.assertEqual(appearance_distance(a,b),1)

    def test_bad_histogram(self):
        with self.assertRaises(ValueError):appearance_distance(np.zeros(128),np.zeros(128))

    def test_current_candidates(self):
        image,p,g,u=sample();pool=candidates(p,image);self.assertEqual(len(pool),4)
        self.assertEqual(pool[0]['xy'],[p[0]['xy'][13],p[0]['xy'][15]])

    def test_missing_joint(self):
        image,p,g,u=sample();p[0]['scores'][13]=.1;self.assertEqual(len(candidates(p,image)),3)

    def test_same_chain_cluster(self):
        image,p,g,u=sample();pool=candidates(p,image);pool.append(copy.deepcopy(pool[0]));self.assertIn([0,4],clusters(pool))

    def test_frame_output(self):
        image,p,g,u=sample();t=LegMemory('frame_group',identity_flow);r=t.step(candidates(p,image),g,u,[1,2],image,0,0)
        self.assertEqual(sum(d['xy'] is not None for d in r['decisions']),4)

    def test_confirmation(self):
        image,p,g,u=sample();t=LegMemory('flow_memory',identity_flow)
        for i in range(3):r=t.step(candidates(p,image),g,u,[1,2],image,i*.1,0)
        self.assertEqual(sum(d['xy'] is not None for d in r['decisions']),4)

    def test_bootstrap_withheld(self):
        image,p,g,u=sample();r=LegMemory('flow_memory',identity_flow).step(candidates(p,image),g,u,[1,2],image,0,0)
        self.assertFalse(any(d['xy'] is not None for d in r['decisions']))

    def test_absent_pair(self):
        image,p,g,u=sample();r=LegMemory('flow_memory',identity_flow).step(candidates(p,image),g,u,None,image,0,0)
        self.assertEqual(r['decisions'],[])

    def test_no_current_no_carried_points(self):
        image,p,g,u=sample();t=LegMemory('flow_memory',identity_flow)
        for i in range(3):t.step(candidates(p,image),g,u,[1,2],image,i*.1,0)
        r=t.step([],g,u,[1,2],image,.3,0);self.assertFalse(any(d['xy'] is not None for d in r['decisions']))

    def test_cut_reset(self):
        image,p,g,u=sample();t=LegMemory('flow_memory',identity_flow)
        for i in range(3):t.step(candidates(p,image),g,u,[1,2],image,i*.1,0)
        r=t.step(candidates(p,image),g,u,[1,2],image,.3,1)
        self.assertTrue(r['shot_reset']);self.assertFalse(any(d['xy'] is not None for d in r['decisions']))

    def test_gap_reset(self):
        image,p,g,u=sample();t=LegMemory('flow_memory',identity_flow)
        for i in range(3):t.step(candidates(p,image),g,u,[1,2],image,i*.1,0)
        r=t.step(candidates(p,image),g,u,[1,2],image,1,0);self.assertFalse(any(d['xy'] is not None for d in r['decisions']))

    def test_bad_pts(self):
        image,p,g,u=sample();t=LegMemory('flow_memory',identity_flow);t.step([],g,u,None,image,0,0)
        with self.assertRaises(ValueError):t.step([],g,u,None,image,0,0)

    def test_failed_flow(self):
        image,p,g,u=sample();t=LegMemory('flow_memory',lambda *args:({},False));t.step(candidates(p,image),g,u,[1,2],image,0,0)
        r=t.step(candidates(p,image),g,u,[1,2],image,.1,0);self.assertTrue(all(d['status']=='flow_unavailable' for d in r['decisions']))

    def test_upper_unavailable(self):
        image,p,g,u=sample();u['rows'][0]['state']='ambiguous_withheld';r=LegMemory('frame_group',identity_flow).step(candidates(p,image),g,u,[1,2],image,0,0)
        self.assertFalse(any(d['xy'] is not None for d in r['decisions'][:2]))

    def test_claims_false(self):
        image,p,g,u=sample();t=LegMemory('flow_appearance',identity_flow)
        for i in range(3):r=t.step(candidates(p,image),g,u,[1,2],image,i*.1,0)
        for d in r['decisions']:
            self.assertFalse(d['identity_verified']);self.assertFalse(d['measurement_eligible']);self.assertIsNone(d['hip']);self.assertIsNone(d['risk_warning']);self.assertIsNone(d['projected_knee_angle_deg'])

    def test_pair_frozen(self):
        image,p,g,u=sample();s=PairSelector();self.assertEqual(s.step(g,u,240,100,0),[1,2]);u['rows'][0]['track_id']=3
        self.assertEqual(s.step(g,u,240,100,0),[1,2])

    def test_pair_expiry_across_frames(self):
        image,p,g,u=sample();s=PairSelector();s.step(g,u,240,100,0)
        u['expired_ids']=[1];u['rows']=[dict(track_id=3,state='continued'),dict(track_id=2,state='continued')];s.step(g,u,240,100,0)
        u['expired_ids']=[2];u['rows'][1]['track_id']=4;self.assertEqual(s.step(g,u,240,100,0),[3,4])

    def test_pair_shot_reset(self):
        image,p,g,u=sample();s=PairSelector();s.step(g,u,240,100,0);u['rows'][0]['track_id']=3
        self.assertEqual(s.step(g,u,240,100,1),[2,3])

    def test_prefix_invariance(self):
        image,p,g,u=sample()
        def run(n):
            t=LegMemory('flow_appearance',identity_flow)
            return [t.step(candidates(p,image),g,u,[1,2],image,i*.1,0) for i in range(n)]
        self.assertEqual(run(5)[:3],run(3))


if __name__=='__main__':unittest.main()
