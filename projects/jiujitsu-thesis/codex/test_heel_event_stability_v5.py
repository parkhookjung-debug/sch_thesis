import unittest
import numpy as np
from heel_event_stability_v5 import select_windows, transform, statistics, prioritize


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.arange(2*8*10*3, dtype=np.uint8).reshape(2,8,10,3)

    def test_selection_even(self):
        rows = [dict(key=str(i),clip='a',start_s=i) for i in range(7)]
        self.assertEqual([r['key'] for r in select_windows(rows)], ['0','2','4','6'])

    def test_selection_duplicate(self):
        with self.assertRaises(ValueError):
            select_windows([dict(key='x',clip='a',start_s=0)]*4)

    def test_selection_short(self):
        with self.assertRaises(ValueError):
            select_windows([dict(key=str(i),clip='a',start_s=i) for i in range(3)])

    def test_selection_balanced(self):
        rows = [dict(key=f'{c}{i}',clip=c,start_s=i) for c in ('a','b') for i in range(8)]
        self.assertEqual(len(select_windows(rows)),8)

    def test_mirror_twice(self):
        np.testing.assert_array_equal(transform(transform(self.frames,'mirror'),'mirror'),self.frames)

    def test_no_input_mutation(self):
        old = self.frames.copy()
        for variant in ('mirror','brightness075','jpeg35'):
            transform(self.frames,variant)
        np.testing.assert_array_equal(old,self.frames)

    def test_brightness(self):
        self.assertEqual(transform(np.full((1,2,2,3),200,np.uint8),'brightness075')[0,0,0,0],150)

    def test_jpeg_deterministic(self):
        first = transform(self.frames,'jpeg35')
        np.testing.assert_array_equal(first,transform(self.frames,'jpeg35'))
        self.assertEqual(first.shape,self.frames.shape)

    def test_bad_transform(self):
        with self.assertRaises(ValueError):
            transform(self.frames,'rotate')

    def test_stats_not_accuracy(self):
        result = statistics([.49,.6],[.51,.6])
        self.assertEqual(result['threshold_crossings'],1)
        self.assertIsNone(result['event_accuracy'])

    def test_bad_stats(self):
        for value in (float('nan'),-1,2):
            with self.assertRaises(ValueError):
                statistics([.5],[value])

    def test_queue_no_labels(self):
        rows = [dict(key=str(i),case='a' if i<2 else 'b',diagnostic_priority=i) for i in range(3)]
        result = prioritize(rows)
        self.assertEqual([r['key'] for r in result],['2','1'])
        self.assertTrue(all(r['training_label'] is None and not r['ground_truth_approved'] for r in result))


if __name__ == '__main__':
    unittest.main()
