import json
import unittest
from heel_event_temporal_v7 import CandidateStream,MODES,process


def rows(scores):
    return [dict(available_s=i*.32,score=s) for i,s in enumerate(scores)]


class TemporalTests(unittest.TestCase):
    def test_short_spike_not_confirmed(self):
        self.assertFalse(any(r['candidate_active'] for r in process(rows([.1,.9,.1]),'confirm_hysteresis','s')['timeline']))

    def test_confirm_delay(self):
        result=process(rows([.1,.9,.9,.9,.9]),'confirm_hysteresis','s')
        self.assertEqual([r['candidate_active'] for r in result['timeline']],[False,False,False,True,True])
        self.assertAlmostEqual(result['episodes'][0]['confirmation_delay_s'],.64)
        self.assertAlmostEqual(result['episodes'][0]['start_available_s'],.96)

    def test_short_negative_dip_not_release(self):
        result=process(rows([.9,.9,.9,.1,.9]),'confirm_hysteresis','s')
        self.assertTrue(result['timeline'][-1]['candidate_active'])
        self.assertEqual(len(result['episodes']),1)

    def test_release_delay(self):
        result=process(rows([.9,.9,.9,.1,.1,.1]),'confirm_hysteresis','s')
        self.assertFalse(result['timeline'][-1]['candidate_active'])
        self.assertFalse(result['episodes'][0]['right_censored'])

    def test_band_does_not_enter(self):
        self.assertFalse(any(r['candidate_active'] for r in process(rows([.4]*6),'confirm_hysteresis','s')['timeline']))

    def test_band_does_not_exit(self):
        self.assertTrue(process(rows([.9]*3+[.4]*5),'confirm_hysteresis','s')['timeline'][-1]['candidate_active'])

    def test_missing_resets(self):
        result=process(rows([.9,.9,.9,None,.9,.9]),'confirm_hysteresis','s')
        self.assertFalse(result['timeline'][-1]['candidate_active'])
        self.assertEqual(result['episodes'][0]['end_reason'],'missing_observation')

    def test_gap_resets(self):
        stream=CandidateStream('confirm_hysteresis','s')
        for r in rows([.9]*3):stream.step(**dict(t=r['available_s'],score=r['score']))
        self.assertFalse(stream.step(2,.9)['candidate_active'])
        self.assertEqual(stream.episodes[0]['end_available_s'],.64)

    def test_no_future_dependence(self):
        for mode in MODES:
            prefix=rows([.1,.9,.9])
            first=process(prefix,mode,'s')['timeline']
            second=process(prefix+[dict(available_s=.96,score=.1)],mode,'s')['timeline']
            self.assertEqual(first,second[:len(first)])

    def test_resume_all_prefixes(self):
        data=rows([.1,.9,.9,.9,.4,.1,None,.9,.9,.9,.1,.1,.1])
        for mode in MODES:
            baseline=process(data,mode,'s')
            for cut in range(len(data)+1):
                stream=CandidateStream(mode,'s')
                left=[stream.step(r['available_s'],r['score']) for r in data[:cut]]
                stream=CandidateStream.restore(json.loads(json.dumps(stream.snapshot())),'s')
                actual=left+[stream.step(r['available_s'],r['score']) for r in data[cut:]]
                self.assertEqual(actual,baseline['timeline']);self.assertEqual(stream.finish(),baseline['episodes'])

    def test_state_cross_stream_rejected(self):
        with self.assertRaises(ValueError):CandidateStream.restore(CandidateStream('raw','a').snapshot(),'b')

    def test_negative_time(self):
        with self.assertRaises(ValueError):CandidateStream('raw','s').step(-1,.5)

    def test_duplicate_time(self):
        stream=CandidateStream('raw','s');stream.step(0,.5)
        with self.assertRaises(ValueError):stream.step(0,.6)

    def test_nan_score(self):
        with self.assertRaises(ValueError):CandidateStream('raw','s').step(0,float('nan'))

    def test_bool_score(self):
        with self.assertRaises(ValueError):CandidateStream('raw','s').step(0,True)

    def test_no_notifications(self):
        result=process(rows([.9]*6),'confirm_hysteresis','s')
        self.assertEqual(result['notifications'],[]);self.assertIsNone(result['injury_probability'])
        self.assertTrue(all(not e['verified_event'] for e in result['episodes']))

    def test_right_censored(self):
        self.assertTrue(process(rows([.9]*5),'raw','s')['episodes'][0]['right_censored'])

    def test_confirm_first_block_is_left_censored(self):
        self.assertTrue(process(rows([.9]*5),'confirm_hysteresis','s')['episodes'][0]['left_censored'])

    def test_later_entry_not_left_censored(self):
        self.assertFalse(process(rows([.1,.9,.9,.9]),'confirm_hysteresis','s')['episodes'][0]['left_censored'])

    def test_config_change_rejected(self):
        snapshot=CandidateStream('raw','s').snapshot();snapshot['settings']['on_dwell_s']=0
        with self.assertRaises(ValueError):CandidateStream.restore(snapshot,'s')

    def test_ema_first_score(self):
        self.assertEqual(CandidateStream('ema','s').step(1,.3)['filtered_score'],.3)

    def test_verified_state_rejected(self):
        stream=CandidateStream('raw','s');stream.step(0,.9);stream.step(.32,.1)
        state=stream.snapshot();state['episodes'][0]['verified_event']=True
        with self.assertRaises(ValueError):CandidateStream.restore(state,'s')

    def test_future_episode_rejected(self):
        stream=CandidateStream('raw','s');stream.step(0,.9);stream.step(.32,.1)
        state=stream.snapshot();state['episodes'][0]['end_available_s']=1
        with self.assertRaises(ValueError):CandidateStream.restore(state,'s')

    def test_ema_uses_elapsed_time(self):
        stream=CandidateStream('ema','s');stream.step(0,0)
        self.assertAlmostEqual(stream.step(.32,1)['filtered_score'],1-__import__('math').exp(-1))


if __name__=='__main__':unittest.main()
