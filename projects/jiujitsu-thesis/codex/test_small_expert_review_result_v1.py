"""Synthetic verification of the report arithmetic; not research reference labels."""
import copy
import unittest
from test_small_expert_review_v1 import fixture
from small_expert_review_result_v1 import brute_matches,summarize,verify_metrics,markdown
from small_expert_review_v1 import references,evaluate


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.p,self.r,self.pred=fixture()
        for m in ('PMPose_no_mask','cross_model','cross_model_temporal'):
            self.p['methods'].append(m)
            for d in self.pred.values():d['conditions'][m]=copy.deepcopy(d['conditions']['RTMO'])
        self.loaded={s:dict(review=r,revision='SYNTHETIC_QA',validation=dict(reviewed=30,visible=30)) for s,r in zip(('1','2'),self.r)}
    def test_empty_group(self):self.assertEqual(brute_matches([],[]),[])
    def test_rectangular_one_reference(self):
        self.assertEqual(brute_matches([dict(xy=[100,100]),dict(xy=[0,0])],[('a',[1,0])]),[1.])
    def test_rectangular_one_prediction(self):
        self.assertEqual(brute_matches([dict(xy=[0,0])],[('a',[100,100]),('b',[0,2])]),[2.])
    def test_swapped_points(self):
        self.assertEqual(sum(brute_matches([dict(xy=[10,0]),dict(xy=[0,0])],[('a',[0,0]),('b',[10,0])])),0.)
    def test_verify_perfect(self):
        result=summarize(self.p,self.loaded,self.pred)
        self.assertEqual(result['same_matched_reference_points']['points'],24)
        self.assertTrue(result['independent_arithmetic_check']);self.assertFalse(result['real_independence_verified'])
    def test_missing_candidates(self):
        self.pred['new_002']['conditions']['cross_model_temporal']=[]
        result=summarize(self.p,self.loaded,self.pred)
        self.assertEqual(result['fixed_evaluation']['metrics']['cross_model_temporal']['missing_points'],8)
        self.assertEqual(result['same_matched_reference_points']['points'],16)
    def test_owner_failure(self):
        self.pred['new_002']['target_noses']=[[250,80],[250,80]]
        result=summarize(self.p,self.loaded,self.pred)
        self.assertEqual(result['fixed_evaluation']['metrics']['RTMO']['missing_points'],8)
    def test_wrong_metrics_detected(self):
        ref=references(self.p,*self.r);e=evaluate(self.p,*self.r,self.pred);e['metrics']['RTMO']['hits_at_10px']-=1
        with self.assertRaises(ValueError):verify_metrics(self.p,ref,self.pred,e)
    def test_wrong_error_sum_detected(self):
        ref=references(self.p,*self.r);e=evaluate(self.p,*self.r,self.pred);e['metrics']['RTMO']['matched_error_sum_px']+=1
        with self.assertRaises(ValueError):verify_metrics(self.p,ref,self.pred,e)
    def test_report_denominator_not_hardcoded(self):
        result=summarize(self.p,self.loaded,self.pred);text=markdown(result)
        self.assertIn('24/24',text);self.assertNotIn('/19',text)
    def test_noneligible_no_result(self):
        self.r[1]['prediction_exposure']='yes'
        with self.assertRaises(ValueError):summarize(self.p,self.loaded,self.pred)


if __name__=='__main__':unittest.main()
