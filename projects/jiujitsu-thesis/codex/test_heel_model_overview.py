import unittest
import numpy as np
from heel_model_overview import aggregate, selected_cases


class OverviewContracts(unittest.TestCase):
    def test_mean_of_metrics_not_seed_pooling(self):
        rows = []
        for seed,value in ((2701,.4),(2702,.5),(2703,.6)):
            scope = dict(windows=dict(balanced_accuracy=value,positive_recall=value,specificity=value,accuracy=value),
                         group_macro_balanced_accuracy=value,constant_both_class_groups=0)
            rows.append(dict(seed=seed,condition='x',scopes={k:scope for k in ('old216','new350','all566')}))
        self.assertAlmostEqual(aggregate(rows,'x')['all566']['balanced'],.5)

    def test_missing_seed_rejected(self):
        with self.assertRaises(ValueError): aggregate([], 'x')

    def test_old_schema_constant_count_excludes_one_class(self):
        scope=dict(windows=dict(balanced_accuracy=.5,positive_recall=.5,specificity=.5,accuracy=.5),group_macro_balanced_accuracy=.5)
        groups=[dict(cohort='old216',diagnostic=dict(constant_known_output=True,positive_centers=2,negative_centers=2)),
                dict(cohort='new350',diagnostic=dict(constant_known_output=True,positive_centers=0,negative_centers=2))]
        rows=[dict(seed=s,condition='x',groups=groups,scopes={k:scope for k in ('old216','new350','all566')}) for s in (2701,2702,2703)]
        result=aggregate(rows,'x')
        self.assertEqual(result['all566']['constant_groups'],1)
        self.assertEqual(result['new350']['constant_groups'],0)

    def test_case_outcomes_both_success_and_failure(self):
        y=np.asarray([1,0,0,1]); pred=np.asarray([1,0,1,0]); units=[dict(cohort='new350')]*4
        cases=selected_cases(y,pred,units,np.ones(4,bool))
        self.assertEqual([r['outcome'] for r in cases],['TP','TN','FP','FN'])
        self.assertEqual([r['index'] for r in cases],[0,1,2,3])

    def test_selection_does_not_choose_by_score(self):
        cases=selected_cases(np.ones(5,int),np.ones(5,int),[dict(cohort='new350')]*5,np.ones(5,bool))
        self.assertEqual(cases[0]['index'],2)


if __name__ == '__main__': unittest.main()
