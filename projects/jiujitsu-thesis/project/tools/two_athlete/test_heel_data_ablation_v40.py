import copy
import unittest

import numpy as np

from heel_data_ablation_v40 import schedule, SETTINGS
from heel_balanced_repeat_v37 import class_weights


def fixture():
    rows=[]; y=[]
    for origin,domain,group in [('old','BJJ','a'),('old','BJJ','b'),
                              ('new','BJJ','a'),('new','Sambo_auxiliary','c')]:
        for label in [0,1]:
            rows.append(dict(origin=origin,domain=domain,source_group=group)); y.append(label)
    return rows,np.array(y)


class AblationTests(unittest.TestCase):
    def test_old_scope_identical_across_conditions(self):
        folds=schedule(*fixture())
        self.assertEqual(folds[0]['held_primary'],[0,1])
        self.assertEqual(folds[1]['held_primary'],[2,3])
        self.assertEqual(len(folds),2)

    def test_new_same_players_never_in_train(self):
        rows,y=fixture()
        for f in schedule(rows,y):
            for train in f['training'].values():
                self.assertFalse(any(rows[i]['source_group']==f['group'] for i in train))

    def test_unchanged_condition_reuses_baseline(self):
        f=schedule(*fixture())[0]
        self.assertTrue(f['baseline_reusable']['add_new_BJJ'])
        self.assertFalse(f['baseline_reusable']['add_new_BJJ_and_Sambo'])

    def test_new_data_actually_added_in_other_fold(self):
        f=schedule(*fixture())[1]
        self.assertEqual(f['training']['add_new_BJJ'],[0,1,4,5])
        self.assertEqual(f['training']['add_new_BJJ_and_Sambo'],[0,1,4,5,6,7])

    def test_auxiliary_never_in_evaluation(self):
        rows,y=fixture()
        for f in schedule(rows,y):
            self.assertTrue(all(rows[i]['domain']=='BJJ' for i in f['held_primary']+f['held_secondary']))

    def test_unknown_not_in_training(self):
        rows,y=fixture(); y[4]=-100
        f=schedule(rows,y)[1]
        self.assertNotIn(4,f['training']['add_new_BJJ'])

    def test_class_weights_training_only(self):
        rows,y=fixture(); f=schedule(rows,y)[1]
        tr=f['training']['add_new_BJJ_and_Sambo']; w=class_weights(y[tr])
        changed=y.copy(); changed[f['held_primary']]=1
        np.testing.assert_array_equal(w,class_weights(changed[tr]))

    def test_missing_class_refuses_training(self):
        rows,y=fixture(); y[:]=1
        with self.assertRaisesRegex(ValueError,'Both training'): schedule(rows,y)

    def test_invalid_domain_refused(self):
        rows,y=fixture(); rows[0]['domain']='unknown'
        with self.assertRaises(ValueError): schedule(rows,y)

    def test_fixed_primary_groups(self):
        rows,y=fixture(); rows[0]['source_group']='third'
        with self.assertRaisesRegex(ValueError,'two frozen'): schedule(rows,y)

    def test_no_mutation(self):
        rows,y=fixture(); before=copy.deepcopy(rows); previous=y.copy(); schedule(rows,y)
        self.assertEqual(rows,before); np.testing.assert_array_equal(y,previous)

    def test_no_independence_or_clinical_claim(self):
        self.assertFalse(SETTINGS['independent_test'])
        self.assertIsNone(SETTINGS['clinical_results'])
        self.assertEqual(SETTINGS['steps'],100)


if __name__=='__main__': unittest.main()
