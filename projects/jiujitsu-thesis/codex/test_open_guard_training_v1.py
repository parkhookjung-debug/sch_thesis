import copy
import unittest
from pathlib import Path
import open_guard_training_v1 as exp
from open_guard_acquire_v1 import select
from recovery_probe import read


class SelectionTests(unittest.TestCase):
    def rows(self):return [dict(image=p+f'{n:05d}',position=position,pose1=[],pose2=[]) for p in ('00','01','02') for position in ('open_guard1','open_guard2') for n in ((100,500,900) if position.endswith('1') else (250,650,1050))]
    def test_six_frames(self):self.assertEqual(len(select(self.rows(),[])),6)
    def test_no_confidence_selection(self):
        rows=self.rows();before=[r['image'] for r in select(rows,[])]
        for r in rows:r['pose1']=[[99,0,0]]
        self.assertEqual(before,[r['image'] for r in select(rows,[])])
    def test_temporal_exclusion(self):self.assertNotIn('0000500',[r['image'] for r in select(self.rows(),['0000500'])])
    def test_empty_stratum_rejected(self):
        with self.assertRaises(ValueError):select([],[])


class ScheduleTests(unittest.TestCase):
    def test_eighty_updates(self):
        for arm in exp.ARMS:self.assertEqual(len(exp.input_order(arm)),80)
    def test_matched_nonreplaced_old_rows(self):
        old=exp.input_order('control14');new=exp.input_order('expanded18')
        for step,(a,b) in enumerate(zip(old,new)):
            self.assertEqual(a,b) if step%4!=2 else self.assertGreaterEqual(b,28)
    def test_twenty_new_updates(self):self.assertEqual(sum(i>=28 for i in exp.input_order('expanded18')),20)
    def test_all_new_variants_covered(self):self.assertEqual({i for i in exp.input_order('expanded18') if i>=28},set(range(28,36)))
    def test_control_old_only(self):self.assertTrue(all(i<28 for i in exp.input_order('control14')))
    def test_deterministic(self):self.assertEqual(exp.input_order('expanded18'),exp.input_order('expanded18'))
    def test_invalid_arm(self):
        with self.assertRaises(ValueError):exp.input_order('fake')
    def test_labels_partial_not_GT(self):
        labels=read(Path(__file__).with_name('open_guard_labels_v1.json'))
        self.assertEqual(len(labels['frames']),4);self.assertEqual(len(labels['excluded']),2)
        self.assertFalse(labels['independent_ground_truth'])
        exp.base.prior.validate_labels(labels,[r['image_id'] for r in labels['frames']])


if __name__=='__main__':unittest.main()
