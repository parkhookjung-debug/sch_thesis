import unittest
from heel_hook_event_candidates_v2 import proposals,analysis_status


def sample(t,flag=True,actor='g0:T0',side='left'):
    return dict(task=dict(time_s=t),variant=dict(rows=[dict(actor_track=actor,target_track='g0:T1',
                side_unverified=side,pair_relational_temporal=flag)]))


class Tests(unittest.TestCase):
    def test_continuous_support(self):
        result=proposals([sample(0),sample(.24),sample(.48,False)],1)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['end_s'],.48)
        self.assertEqual(result[0]['support_samples'],2)

    def test_gap_splits(self):
        result=proposals([sample(0),sample(1)],2)
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]['end_s'],.35)

    def test_unknown_breaks(self):
        result=proposals([sample(0),sample(.24,None),sample(.48)],1)
        self.assertEqual(len(result),2)

    def test_generation_breaks(self):
        self.assertEqual(len(proposals([sample(0),sample(.24,actor='g1:T0')],1)),2)

    def test_different_side_not_joined(self):
        self.assertEqual(len(proposals([sample(0),sample(.24,side='right')],1)),2)

    def test_no_promoted_events(self):
        r=proposals([sample(0)],1)[0]
        self.assertIsNone(r['event_label'])
        self.assertIsNone(r['confidence'])
        self.assertFalse(r['clinical_warning'])

    def test_never_creates_tap(self):
        protocol=dict(task='visual_events',default_workflow='automatic',events={'visual_tap':{},'heel_hook_grip_visible':{}})
        result=analysis_status(proposals([sample(0)],1),protocol)
        self.assertEqual(result['detected_events'],[])
        self.assertEqual(result['notifications'],[])
        self.assertFalse(result['no_events_is_negative'])
        self.assertFalse(result['needs_user_frame_labels'])

    def test_empty(self):
        self.assertEqual(proposals([],1),[])

    def test_invalid_times(self):
        for rows in ([sample(-1)],[sample(1)],[sample(float('nan'))],[sample(.1),sample(.1)]):
            with self.assertRaises(ValueError):proposals(rows,1)

    def test_invalid_flag(self):
        with self.assertRaises(ValueError):proposals([sample(0,flag=1)],1)

    def test_duration_limit(self):
        self.assertEqual(proposals([sample(.9)],1)[0]['end_s'],1)

    def test_duplicate_role_side(self):
        row=sample(0);row['variant']['rows']*=2
        with self.assertRaises(ValueError):proposals([row],1)


if __name__=='__main__':unittest.main()
