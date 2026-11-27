"""Synthetic descriptor/path contracts, not BJJ accuracy or hidden-joint truth."""
import copy
import unittest
import numpy as np
import heel_dense_owner_v68 as d


class DenseOwnerContracts(unittest.TestCase):
    def setUp(self):
        self.f=np.zeros((36,64,768),np.float32); self.f[:,:32,0]=1; self.f[:,32:,1]=1
        self.people=[]
        for offset in (0,300):
            xy=np.zeros((17,2)); score=np.zeros(17)
            for j,p in {5:(60,60),6:(140,60),11:(60,160),12:(140,160)}.items(): xy[j]=np.asarray(p)+[offset,0]; score[j]=.9
            self.people.append(dict(xy=xy.tolist(),scores=score.tolist(),box_xyxy=[40+offset,30,180+offset,300]))
        self.points=[dict(slot=1,joint=13,kind='knee',xy=[100,210],raw_response=.9),
                     dict(slot=0,joint=14,kind='knee',xy=[400,210],raw_response=.9)]

    def test_patch_mapping(self): self.assertEqual(d.cell([639,359]),2303); self.assertEqual(d.cell([0,0]),0)
    def test_outside_patch_unknown(self): self.assertIsNone(d.cell([-1,0])); self.assertIsNone(d.cell([640,0]))
    def test_nonfinite_patch_unknown(self): self.assertIsNone(d.cell([np.nan,0]))
    def test_auto_seeds_without_answers(self):
        seed=d.seeds(self.people); self.assertTrue(all(len(s)>=3 for s in seed)); self.assertFalse(set(seed[0])&set(seed[1]))
    def test_single_person_not_forced(self): self.assertIsNone(d.seeds(self.people[:1]))
    def test_missing_upper_unknown(self):
        p=copy.deepcopy(self.people); p[0]['scores'][5]=.2; self.assertIsNone(d.seeds(p))
    def test_shared_seeds_unknown(self): self.assertIsNone(d.seeds([self.people[0],copy.deepcopy(self.people[0])]))
    def test_prototype_shape_and_norm(self):
        p=d.prototypes(self.f,d.seeds(self.people)); self.assertEqual(p.shape,(2,768)); np.testing.assert_allclose(np.linalg.norm(p,axis=1),1)
    def test_bad_feature_shape_rejected(self):
        with self.assertRaises(ValueError): d.prototypes(self.f[:20],d.seeds(self.people))
    def test_no_seed_no_prototype(self): self.assertIsNone(d.prototypes(self.f,None))
    def test_bridge_swap(self):
        p=d.prototypes(self.f,d.seeds(self.people)); self.assertEqual(d.bridge(p,p[::-1])['mapping'],[1,0])
    def test_ambiguous_bridge_abstains(self):
        p=d.prototypes(self.f,d.seeds(self.people)); self.assertIsNone(d.bridge(p,np.stack([p[0],p[0]]))['mapping'])
    def test_history_missing_fallback(self):
        p=d.prototypes(self.f,d.seeds(self.people)); h,r=d.history_prototypes(p,[None]); np.testing.assert_array_equal(h,p); self.assertIsNone(r[0]['mapping'])
    def test_history_exchange_alignment(self):
        p=d.prototypes(self.f,d.seeds(self.people)); h,r=d.history_prototypes(p,[p[::-1]]); np.testing.assert_array_equal(h,p)
    def test_bbox_union_contains_gap(self): self.assertTrue(d.allowed_cells(self.people)[d.cell([250,200])])
    def test_bad_box_rejected(self):
        p=copy.deepcopy(self.people); p[0]['box_xyxy']=[100,0,50,100]
        with self.assertRaises(ValueError): d.allowed_cells(p)
    def test_prototype_corrects_wrong_slot(self):
        p=d.prototypes(self.f,d.seeds(self.people)); owners,_=d.propose(self.points,self.f,p); self.assertEqual(owners,[0,1])
    def test_graph_finite_path_and_own_seed(self):
        s=d.seeds(self.people); p=d.prototypes(self.f,s); costs=d.graph_costs(self.f,self.people,s,p)
        self.assertEqual(costs.shape,(2,2304)); self.assertEqual(costs[0,s[0][0]],0)
        self.assertTrue(np.isfinite(costs[:,d.cell([100,210])]).all())
    def test_rival_seed_is_barrier(self):
        s=d.seeds(self.people); p=d.prototypes(self.f,s); costs=d.graph_costs(self.f,self.people,s,p)
        self.assertTrue(np.isinf(costs[0,s[1]]).all())
    def test_geometry_control(self):
        s=d.seeds(self.people); p=d.prototypes(self.f,s); costs=d.graph_costs(self.f,self.people,s,p,True)
        owners,_=d.propose(self.points,self.f,p,costs); self.assertEqual(owners,[0,1])
    def test_graph_no_seed_unknown(self):
        costs=d.graph_costs(self.f,self.people,None,None); self.assertTrue(np.isinf(costs).all())
    def test_no_coordinates_changed(self):
        result,_=d.infer_owners(self.people,self.points,self.f,[])
        for points in result['methods'].values():
            self.assertEqual([(p['xy'],p['joint'],p['kind'],p['raw_response']) for p in points],[(p['xy'],p['joint'],p['kind'],p['raw_response']) for p in self.points])
    def test_slot_exchange_symmetry(self):
        a,_=d.infer_owners(self.people,self.points,self.f,[])
        b,_=d.infer_owners(self.people[::-1],self.points,self.f,[])
        self.assertEqual([p['slot'] for p in a['methods']['prototype_current']],[1-p['slot'] for p in b['methods']['prototype_current']])
    def test_not_identity_or_measurement_truth(self):
        self.assertFalse(d.SETTINGS['persistent_athlete_ids']); self.assertFalse(d.SETTINGS['measurement_eligible']); self.assertEqual(d.SETTINGS['training_steps'],0)


if __name__=='__main__': unittest.main()
