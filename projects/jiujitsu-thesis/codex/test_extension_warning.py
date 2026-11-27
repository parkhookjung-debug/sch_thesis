import unittest
import numpy as np
from extension_warning import ExtensionWarning, WarningConfig, projected_knee_angle, event_metrics, latest_frame_schedule


def skeleton(degrees):
    xy = np.ones((17, 2))*100
    xy[11], xy[13] = [100, 50], [100, 100]
    r = np.radians(degrees)
    xy[15] = [100+50*np.sin(r), 100-50*np.cos(r)]
    return xy, np.ones(17)


class WarningTests(unittest.TestCase):
    def test_angles(self):
        for angle in (20, 90, 150, 170, 180):
            xy, s = skeleton(angle)
            self.assertAlmostEqual(projected_knee_angle(xy,s,'left',640,360),angle)

    def test_unsigned_angle_cannot_identify_hyperextension(self):
        a,s = skeleton(170)
        b,_ = skeleton(190)
        self.assertAlmostEqual(projected_knee_angle(a,s,'left',640,360), projected_knee_angle(b,s,'left',640,360))

    def test_low_confidence(self):
        xy,s=skeleton(175);s[13]=.1
        self.assertIsNone(projected_knee_angle(xy,s,'left',640,360))

    def test_missing_degenerate_and_outside(self):
        for p in ([100,100],[-1,20],[float('nan'),30]):
            xy,s=skeleton(175);xy[15]=p
            self.assertIsNone(projected_knee_angle(xy,s,'left',640,360))

    def test_unknown_is_not_safe(self):
        e=ExtensionWarning()
        r=e.step(time_s=0,angle_deg=180,key=1,eligible=False)
        self.assertEqual(r['state'],'unknown');self.assertFalse(r['event'])
        self.assertIsNone(r['angle_deg'])

    def test_stale_frame_withheld(self):
        r=ExtensionWarning().step(time_s=0,angle_deg=175,key=1,eligible=True,frame_age_s=.3)
        self.assertIn('stale_frame',r['reasons']);self.assertEqual(r['state'],'unknown')

    def test_dwell_suppresses_one_frame_spike(self):
        e=ExtensionWarning()
        for t,a in [(0,120),(.1,176),(.2,120)]:
            self.assertFalse(e.step(time_s=t,angle_deg=a,key=1,eligible=True)['event'])

    def test_sustained_threshold(self):
        e=ExtensionWarning()
        a=e.step(time_s=0,angle_deg=175,key=1,eligible=True)
        b=e.step(time_s=.1,angle_deg=175,key=1,eligible=True)
        c=e.step(time_s=.2,angle_deg=175,key=1,eligible=True)
        self.assertFalse(a['event']);self.assertTrue(b['event']);self.assertFalse(c['event'])

    def test_predictive_cue_precedes_static_in_synthetic_sequence(self):
        engines=[ExtensionWarning(WarningConfig(predictive=x)) for x in (False,True)]
        first=[None,None]
        for t in np.arange(0,1,.05):
            for i,e in enumerate(engines):
                r=e.step(time_s=float(t),angle_deg=min(180.,155+25*t),key=1,eligible=True)
                if r['event'] and first[i] is None:first[i]=t
        self.assertLess(first[1],first[0]);self.assertLess(first[1],.6)

    def test_gap_resets_dwell(self):
        e=ExtensionWarning();e.step(time_s=0,angle_deg=175,key=1,eligible=True)
        self.assertFalse(e.step(time_s=.3,angle_deg=175,key=1,eligible=True)['event'])

    def test_identity_switch_resets(self):
        e=ExtensionWarning();e.step(time_s=0,angle_deg=175,key=1,eligible=True)
        r=e.step(time_s=.1,angle_deg=175,key=2,eligible=True)
        self.assertTrue(r['reset']);self.assertFalse(r['event'])

    def test_abstention_clears_history(self):
        e=ExtensionWarning()
        e.step(time_s=0,angle_deg=175,key=1,eligible=True)
        e.step(time_s=.1,angle_deg=None,key=1,eligible=False)
        self.assertFalse(e.step(time_s=.2,angle_deg=175,key=1,eligible=True)['event'])

    def test_hysteresis_no_duplicate_alerts(self):
        e=ExtensionWarning()
        out=[e.step(time_s=i*.1,angle_deg=a,key=1,eligible=True) for i,a in enumerate([175,175,168,175,175])]
        self.assertEqual(sum(r['event'] for r in out),1)

    def test_no_future_dependence(self):
        prefix=[155,160,165,168]
        def run(tail):
            e=ExtensionWarning()
            return [e.step(time_s=i*.1,angle_deg=a,key=1,eligible=True) for i,a in enumerate(prefix+tail)]
        self.assertEqual(run([180,180])[:4],run([20,20])[:4])

    def test_bad_times(self):
        e=ExtensionWarning();e.step(time_s=0,angle_deg=120,key=1,eligible=True)
        with self.assertRaises(ValueError):e.step(time_s=0,angle_deg=120,key=1,eligible=True)
        with self.assertRaises(ValueError):ExtensionWarning().step(time_s=0,angle_deg=120,key=1,eligible=True,frame_age_s=-1)

    def test_config_validation(self):
        with self.assertRaises(ValueError):WarningConfig(review_angle_deg=190)
        with self.assertRaises(ValueError):WarningConfig(horizon_s=0)

    def test_no_reference_no_accuracy(self):
        self.assertIsNone(event_metrics([.5],[1],2,False)['event_recall'])
        self.assertIsNone(event_metrics([.5],[1],2,'unreviewed')['event_recall'])

    def test_early_late_missed_events(self):
        r=event_metrics([1.7,5.1,9.9],[2,5,8],10,True)
        self.assertAlmostEqual(r['event_recall'],2/3)
        self.assertAlmostEqual(r['early_event_recall'],1/3)
        self.assertEqual(r['missed_events'],1)
        self.assertAlmostEqual(r['false_alerts_per_min'],6.)
        self.assertLess(r['lead_times_s'][1],0)

    def test_latency_can_erase_early_warning(self):
        capture=event_metrics([1.9],[2],3,True)
        emission=event_metrics([2.1],[2],3,True)
        self.assertEqual(capture['early_event_recall'],1)
        self.assertEqual(emission['early_event_recall'],0)

    def test_zero_events_not_perfect_recall(self):
        r=event_metrics([],[],10,True)
        self.assertIsNone(r['event_recall']);self.assertEqual(r['false_alerts_per_min'],0)

    def test_duplicate_alert_penalty(self):
        self.assertGreater(event_metrics([1.5,1.6],[2],3,True)['false_alerts_per_min'],0)

    def test_invalid_event_support(self):
        with self.assertRaises(ValueError):event_metrics([], [2,2.5],4,True)
        with self.assertRaises(ValueError):event_metrics([5],[],4,True)
        for bad in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):event_metrics([],[],4,True,prewindow_s=bad)
            with self.assertRaises(ValueError):event_metrics([],[],4,True,latewindow_s=bad)

    def test_latest_only_queue(self):
        rows=latest_frame_schedule([0,.1,.2,.3,.4],[.25]*5)
        self.assertEqual([r['index'] for r in rows],[0,2,4])
        self.assertEqual(sum(r['dropped_before'] for r in rows),2)

    def test_queue_fast_and_empty(self):
        self.assertEqual(latest_frame_schedule([],[]),[])
        self.assertEqual([r['index'] for r in latest_frame_schedule([0,1,2],[.1]*3)],[0,1,2])

    def test_invalid_queue(self):
        with self.assertRaises(ValueError):latest_frame_schedule([1,0],[.1,.1])


if __name__ == '__main__':unittest.main()
