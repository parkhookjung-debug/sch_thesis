import unittest
import numpy as np
from lower_owner_evaluate_v16 import reference,owner_map,candidates,conditional,gated,evaluate,hit_matching


def pose(x):
    xy=np.full((17,2),[x,140.],float);xy[[5,6],1]=100;xy[[11,12],1]=180
    return dict(xy=xy.tolist(),scores=[.8]*17)


def ref(owner,x,kind='knee'):return dict(owner=owner,kind=kind,xy=[x,20.])
def pred(slot,x,kind='knee'):return dict(slot=slot,kind=kind,xy=[x,20.])


class EvaluationTests(unittest.TestCase):
    def test_owner_exact(self):self.assertEqual(owner_map([pose(100),pose(300)],{'A':[100,140],'B':[300,140]})['mapping'],{0:'A',1:'B'})
    def test_owner_reverse(self):self.assertEqual(owner_map([pose(300),pose(100)],{'A':[100,140],'B':[300,140]})['mapping'],{0:'B',1:'A'})
    def test_owner_single_anchor(self):self.assertIsNone(owner_map([pose(100),pose(300)],{'A':[100,140]})['mapping'])
    def test_owner_duplicate(self):self.assertIsNone(owner_map([pose(100),pose(100)],{'A':[100,140],'B':[300,140]})['mapping'])
    def test_owner_distant(self):self.assertIsNone(owner_map([pose(100),pose(300)],{'A':[100,250],'B':[300,250]})['mapping'])
    def test_owner_limit(self):self.assertIsNone(owner_map([pose(100),pose(300)],{'A':[100,195],'B':[300,195]},40)['mapping'])
    def test_pose_bad(self):
        with self.assertRaises(ValueError):candidates([pose(100)])
    def test_candidate_budget(self):self.assertEqual(len(candidates([pose(100),pose(300)])),8)
    def test_candidate_zero(self):
        p=pose(100);p['scores'][13]=0;self.assertEqual(len(candidates([p,pose(300)])),7)
    def test_candidate_outside(self):
        p=pose(100);p['xy'][13]=[640,30];self.assertEqual(len(candidates([p,pose(300)])),7)
    def test_matching_exact(self):self.assertEqual(len(hit_matching([ref('A',30)],[pred(0,30)],10)),1)
    def test_matching_missing(self):self.assertEqual(hit_matching([ref('A',30)],[],10),[])
    def test_matching_duplicate_capacity(self):self.assertEqual(len(hit_matching([ref('A',30),ref('A',32)],[pred(0,31)],10)),1)
    def test_radius(self):self.assertEqual(hit_matching([ref('A',30)],[pred(0,41)],10),[])
    def test_bad_radius(self):
        with self.assertRaises(ValueError):hit_matching([],[],0)
    def test_owner_miss_geometry_hit(self):
        g=[ref('A',30)];p=[pred(1,30)];mapping={0:'A',1:'B'}
        self.assertEqual(evaluate(g,p,mapping,10,False)['hits'],1);self.assertEqual(evaluate(g,p,mapping,10,True)['hits'],0)
    def test_kind_miss(self):self.assertEqual(evaluate([ref('A',30)],[pred(0,30,'ankle')],{0:'A'},10,True)['hits'],0)
    def test_unmapped_denominator(self):
        r=evaluate([ref('A',30)],[pred(0,30)],None,10,True)
        self.assertEqual(r['reference_points'],1);self.assertEqual(r['hits'],0)
    def test_gate_no_refinement(self):
        p=dict(pred(0,30),joint=13);r=gated([p],[dict(slot=0,joint=13,status='single_region',selected_image_xy=[100,100])])
        self.assertEqual(r,[p]);self.assertIsNot(r[0],p)
    def test_gate_reject(self):self.assertEqual(gated([dict(pred(0,30),joint=13)],[dict(slot=0,joint=13,status='multimodal',selected_image_xy=None)]),[])
    def test_gt_uncertain_excluded(self):
        p={'identity':'identifiable','points':{'torso':dict(state='visible',xy=[1,1]),'knee_1':dict(state='owner_uncertain',xy=None),'ankle_1':dict(state='visible',xy=[2,2])}}
        r=reference({'athletes':{'A':p,'B':p}});self.assertEqual(len(r['points']),2)
    def test_no_gt_driven_owner_from_legs(self):
        m=owner_map([pose(100),pose(300)],{'A':[100,140],'B':[300,140]})['mapping']
        self.assertEqual(evaluate([ref('A',30)],[pred(1,30)],m,10,True)['hits'],0)
    def test_removal_not_increase_hits(self):
        g=[ref('A',30),ref('A',40)];p=[pred(0,32),pred(0,35)]
        self.assertLessEqual(len(hit_matching(g,p[:1],10)),len(hit_matching(g,p,10)))
    def test_optimal_cardinality(self):
        g=[ref('A',0),ref('A',10)];p=[pred(0,9),pred(0,-9)]
        self.assertEqual(len(hit_matching(g,p,10)),2)


if __name__=='__main__':unittest.main()
