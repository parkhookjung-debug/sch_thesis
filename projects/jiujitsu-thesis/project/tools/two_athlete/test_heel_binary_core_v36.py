import unittest
import numpy as np

from heel_binary_core_v36 import folds, metrics, targets, interval_metrics, fit, window_schedule
from heel_semantic_v34 import blank


class BinaryTests(unittest.TestCase):
    def test_source_separation(self):
        units=[dict(source_group=g) for g in ('one','one','two','two')]
        for fold in folds(units,np.array([0,1,0,1])):
            self.assertTrue(set(fold['train']).isdisjoint(fold['held']))
            self.assertTrue(all(units[i]['source_group']!=fold['group'] for i in fold['train']))

    def test_one_class_training_rejected(self):
        units=[dict(source_group=g) for g in ('one','two')]
        with self.assertRaisesRegex(ValueError,'Both'):folds(units,np.array([1,1]))

    def test_unknown_not_negative(self):
        m=metrics([-100,0,1],[1,0,1])
        self.assertEqual(m['known_centers'],2)
        self.assertEqual(m['confusion'],[[1,0],[0,1]])

    def test_missing_class_is_not_perfect_balanced_accuracy(self):
        m=metrics([1,1],[1,1]);self.assertIsNone(m['balanced_accuracy'])
        self.assertIsNone(m['specificity'])

    def test_invalid_predictions_rejected(self):
        with self.assertRaises(ValueError):metrics([0,1],[0,2])

    def test_semantic_clock_and_unknown_alignment(self):
        packet=dict(packet_id='fixture',clips=[dict(id='c',duration_s=2.,draft_segments=[
            dict(id='a',start_s=0.,end_s=1.),dict(id='b',start_s=1.,end_s=2.)])])
        review=blank(packet,'1');review['submitted']=True;review['reviewer_name']='QA_UNIT_ONLY'
        review['clips']['c']['scene']='two_target_athletes'
        for s,label in zip(review['clips']['c']['segments'],('heel_control_visible','unassessable')):
            s.update(label=label,reviewed=True,evidence=['heel_control','leg_control'] if label=='heel_control_visible' else [])
        result=targets(packet,review,[dict(clip='c',reference_time_s=.5),dict(clip='c',reference_time_s=1.5)])
        self.assertEqual(result.tolist(),[1,-100])

    def test_interval_tail_not_silently_filled(self):
        clip=dict(id='c',duration_s=2.)
        review=dict(clips={'c':dict(segments=[dict(start_s=0.,end_s=2.,label='heel_control_visible')])})
        units=[dict(reference_time_s=.64,start_s=0.,end_s=1.28)]
        result=interval_metrics(clip,review,units,[1])
        self.assertAlmostEqual(result['metrics']['duration_counts']['fn_s'],.72)
        self.assertEqual(result['predictions'][-1]['end_s'],1.28)

    def test_same_initial_weights_and_real_binary_head(self):
        x=np.eye(4,512,dtype=np.float32);y=np.array([0,1,0,1])
        a=fit(x,y,x,2701);b=fit(x*.9,y,x*.9,2701)
        self.assertEqual(a['initial_sha256'],b['initial_sha256'])
        self.assertEqual(a['parameters'],1026);self.assertEqual(a['optimizer_steps'],100)
        self.assertLess(a['final_loss'],a['initial_loss'])
        self.assertTrue(np.isin(a['predictions'],[0,1]).all())

    def test_end_context_samples_short_final_state(self):
        times=np.arange(0.,17.2,.02).tolist();rows=window_schedule(times,17.2)
        self.assertAlmostEqual(rows[-1]['end_s'],17.2)
        self.assertGreater(times[rows[-1]['native_indices'][8]],16.5)
        self.assertEqual(len(rows[-1]['native_indices']),16)

    def test_aligned_end_context_not_duplicated(self):
        times=np.arange(0.,2.56,.02).tolist();rows=window_schedule(times,2.56)
        self.assertEqual(sum(abs(r['start_s']-1.28)<1e-6 for r in rows),1)


if __name__=='__main__':unittest.main()
