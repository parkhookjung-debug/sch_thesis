import copy
import unittest

import numpy as np

from heel_contrast_ablation_v43 import schedule, PROTOCOL


def fixture():
    units = []
    y = []
    for group, origin in [('a','existing'),('b','existing'),('c','contrast')]:
        for label in (0,1):
            units.append(dict(source_group=group, origin=origin, domain='BJJ'))
            y.append(label)
    for _ in range(2):
        units.append(dict(source_group='aux',origin='contrast',domain='Sambo_auxiliary'))
        y.append(0)
    return units, np.asarray(y)


class ContrastAblationTests(unittest.TestCase):
    def test_three_folds_all_conditions_same_held(self):
        rows = schedule(*fixture())
        self.assertEqual(len(rows),3)
        self.assertTrue(all(len(f['held'])==2 for f in rows))
        self.assertTrue(all(len(f['training'])==3 for f in rows))

    def test_no_group_overlap_including_aux(self):
        units,y = fixture()
        units[-1]['source_group']='a'
        for f in schedule(units,y):
            for tr in f['training'].values():
                self.assertFalse(set(tr)&set(f['held']))
                self.assertTrue(all(units[i]['source_group']!=f['group'] for i in tr))

    def test_aux_not_evaluated(self):
        units,y = fixture()
        self.assertTrue(all(units[i]['domain']=='BJJ' for f in schedule(units,y) for i in f['held']))

    def test_cobrinha_held_identical_training_without_aux(self):
        f = next(f for f in schedule(*fixture()) if f['group']=='c')
        self.assertEqual(f['training']['existing_BJJ'], f['training']['add_contrast_BJJ'])
        self.assertEqual(len(f['training']['add_contrast_BJJ_and_aux_negative']),6)

    def test_old_held_gets_contrast_BJJ(self):
        f = next(f for f in schedule(*fixture()) if f['group']=='a')
        self.assertEqual(len(f['training']['existing_BJJ']),2)
        self.assertEqual(len(f['training']['add_contrast_BJJ']),4)

    def test_unknown_not_training_negative(self):
        units,y = fixture()
        y[-1]=-100
        self.assertTrue(all(7 not in tr for f in schedule(units,y) for tr in f['training'].values()))

    def test_missing_training_class_rejected(self):
        units,y = fixture()
        y[:4]=0
        with self.assertRaises(ValueError): schedule(units,y)

    def test_wrong_group_count_rejected(self):
        units,y = fixture()
        units[4]['source_group']='b'; units[5]['source_group']='b'
        with self.assertRaises(ValueError): schedule(units,y)

    def test_bad_domain_rejected(self):
        units,y = fixture()
        units[0]['domain']='unknown'
        with self.assertRaises(ValueError): schedule(units,y)

    def test_auxiliary_positive_cannot_be_called_negative(self):
        units,y = fixture(); y[-1]=1
        with self.assertRaises(ValueError): schedule(units,y)

    def test_no_mutation(self):
        units,y = fixture(); before=copy.deepcopy(units)
        schedule(units,y)
        self.assertEqual(units,before)

    def test_no_selection_or_clinical_claim(self):
        self.assertFalse(PROTOCOL['model_selection'])
        self.assertFalse(PROTOCOL['threshold_tuning'])
        self.assertFalse(PROTOCOL['promoted_model'])
        self.assertIsNone(PROTOCOL['clinical_results'])


if __name__=='__main__': unittest.main()
