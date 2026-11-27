import copy
import unittest

import numpy as np

from heel_ablation_diagnostic_v40 import diagnose,report
from heel_binary_core_v36 import metrics


def fixture():
    m=metrics(np.array([0]*16+[1]*56),np.ones(72,dtype=np.int64))
    return dict(summaries=[dict(seed=seed,arm=arm,condition='add_new_BJJ_and_Sambo',
        primary=dict(windows=copy.deepcopy(m)),
        secondary_new_BJJ=dict(windows=dict(specificity=0.)),
        per_group=[dict(primary=dict(windows=dict(balanced_accuracy=.5))) for _ in range(2)])
        for seed in (2701,2702,2703) for arm in ('single_frame','temporal_mean')])


class DiagnosticTests(unittest.TestCase):
    def test_all_positive_detected_despite_high_accuracy(self):
        result=fixture(); self.assertGreater(result['summaries'][0]['primary']['windows']['accuracy'],.75)
        audit=diagnose(result); self.assertTrue(audit['all_combined_models_collapsed'])
        self.assertTrue(all(r['identical_to_always_positive_baseline'] for r in audit['rows']))

    def test_nonconstant_not_misreported_as_collapsed(self):
        result=fixture(); result['summaries'][0]['primary']['windows']=metrics(np.array([0,1]),np.array([0,1]))
        self.assertFalse(diagnose(result)['all_combined_models_collapsed'])

    def test_macro_group_score_separate(self):
        result=fixture(); result['summaries'][0]['per_group'][0]['primary']['windows']['balanced_accuracy']=.3
        r=diagnose(result)['rows'][0]
        self.assertAlmostEqual(r['macro_source_group_balanced_accuracy'],.4)
        self.assertEqual(r['pooled_balanced_accuracy'],.5)

    def test_no_mutation_or_promotion(self):
        result=fixture(); before=copy.deepcopy(result); audit=diagnose(result)
        self.assertEqual(before,result); self.assertFalse(audit['model_promotion_performed'])
        self.assertEqual(audit['optimizer_steps'],0)

    def test_missing_paired_runs_refused(self):
        result=fixture(); result['summaries'].pop()
        with self.assertRaises(ValueError): diagnose(result)

    def test_unknown_group_metric_refused(self):
        result=fixture(); result['summaries'][0]['per_group'][0]['primary']['windows']['balanced_accuracy']=None
        with self.assertRaises(ValueError): diagnose(result)


if __name__=='__main__': unittest.main()
