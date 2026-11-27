import copy
import unittest

from heel_contrast_center_fix_v41 import unique_centers
from heel_contrast_refinement_v41 import split_drafts


class ClockTests(unittest.TestCase):
    def test_exact_native_alias_keeps_end_support(self):
        units=[dict(key='grid',reference_time_s=7.34,start_s=6.72,end_s=8.),
               dict(key='end',reference_time_s=7.34,start_s=6.728,end_s=8.008)]
        rows,p,aliases=unique_centers(units,[0,1])
        self.assertEqual(rows[0]['key'],'end');self.assertEqual(p.tolist(),[1]);self.assertEqual(len(aliases),1)

    def test_distinct_centers_never_merged_by_tolerance(self):
        units=[dict(key=str(i),reference_time_s=t,start_s=0.,end_s=2.) for i,t in enumerate([.64,.641])]
        self.assertEqual(len(unique_centers(units,[0,1])[0]),2)

    def test_unique_center_order_and_no_mutation(self):
        units=[dict(key=str(i),reference_time_s=t,start_s=0.,end_s=2.) for i,t in enumerate([1.2,.64])]
        old=copy.deepcopy(units);rows,_,_=unique_centers(units,[0,1])
        self.assertEqual(rows[0]['reference_time_s'],.64);self.assertEqual(units,old)

    def test_wrong_clock_inputs_rejected(self):
        with self.assertRaises(ValueError):unique_centers([dict(reference_time_s=float('nan'))],[0])
        with self.assertRaises(ValueError):unique_centers([], [0])

    def test_split_exact_partition(self):
        rows=split_drafts([dict(id='a',start_s=0.,end_s=8.008,suggested_label='unreviewed',provenance='model')])
        self.assertEqual(rows[0]['start_s'],0.);self.assertEqual(rows[-1]['end_s'],8.008)
        self.assertTrue(all(r['end_s']-r['start_s']<=4. for r in rows))
        self.assertTrue(all(r['end_s']-r['start_s']>2. for r in rows))
        self.assertTrue(all(a['end_s']==b['start_s'] for a,b in zip(rows,rows[1:])))

    def test_split_does_not_create_human_truth(self):
        rows=split_drafts([dict(id='a',start_s=0.,end_s=9.,suggested_label='heel_control_visible',provenance='model')])
        self.assertTrue(all(r['verified'] is False for r in rows))
        self.assertTrue(all(r['suggested_label']=='heel_control_visible' for r in rows))

    def test_split_names_unique(self):
        rows=split_drafts([dict(id='a',start_s=0.,end_s=5.,provenance='model'),
                           dict(id='b',start_s=5.,end_s=9.,provenance='model')])
        self.assertEqual(len(rows),len({r['id'] for r in rows}))

    def test_bad_split_limit_rejected(self):
        with self.assertRaises(ValueError):split_drafts([],0.)


if __name__=='__main__':unittest.main()
