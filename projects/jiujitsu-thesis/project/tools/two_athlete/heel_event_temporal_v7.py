"""Causal score postprocessing; scene-level candidates, never confirmed grips/alerts."""
import copy
import math

MODES = ('raw','ema','confirm_hysteresis')
SETTINGS = dict(on_threshold=.5,off_threshold=.35,on_dwell_s=.64,off_dwell_s=.64,
                ema_tau_s=.32,max_gap_s=.65,parameters_calibrated=False,
                athlete_association=False,production_alerts_allowed=False)


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


class CandidateStream:
    def __init__(self,mode,stream_id):
        if mode not in MODES or not isinstance(stream_id,str) or not stream_id:
            raise ValueError('Known mode and nonempty stream ID required')
        self.mode=mode;self.stream_id=stream_id
        self.last_t=None;self.ema=None;self.on_since=None;self.off_since=None
        self.block_start_t=None
        self.active=False;self.current=None;self.episodes=[]

    def close(self,t,reason,censored):
        if self.current is not None:
            self.episodes.append(dict(**self.current,end_available_s=t,end_reason=reason,
                                      right_censored=censored,verified_event=False))
        self.active=False;self.current=None;self.on_since=None;self.off_since=None;self.ema=None

    def step(self,t,score):
        if not finite(t) or t<0 or (self.last_t is not None and t<=self.last_t):
            raise ValueError('Strictly increasing finite nonnegative availability time required')
        if score is not None and (not finite(score) or not 0<=score<=1):
            raise ValueError('Finite score0..1 or explicit missing None required')
        previous=self.last_t;reset=None
        if previous is not None and t-previous>SETTINGS['max_gap_s']+1e-9:
            self.close(previous,'timestamp_gap',True);self.block_start_t=None;reset='timestamp_gap'
        if score is None:
            self.close(t,'missing_observation',True);self.block_start_t=None;self.last_t=t
            return dict(available_s=t,candidate_active=False,score=None,filtered_score=None,
                        reset_reason='missing_observation',notifications=[],verified_event=False)
        previous_active=self.active
        if self.block_start_t is None:self.block_start_t=t
        filtered=score
        if self.mode=='ema':
            alpha=1. if self.ema is None else 1-math.exp(-(t-previous)/SETTINGS['ema_tau_s'])
            self.ema=score if self.ema is None else self.ema+alpha*(score-self.ema)
            filtered=self.ema;self.active=filtered>=SETTINGS['on_threshold']
        elif self.mode=='raw':
            self.active=score>=SETTINGS['on_threshold']
        elif not self.active:
            if score>=SETTINGS['on_threshold']:
                if self.on_since is None:self.on_since=t
                if t-self.on_since>=SETTINGS['on_dwell_s']-1e-9:self.active=True
            else:self.on_since=None
        else:
            if score<=SETTINGS['off_threshold']:
                if self.off_since is None:self.off_since=t
                if t-self.off_since>=SETTINGS['off_dwell_s']-1e-9:self.active=False
            else:self.off_since=None
        if self.active and not previous_active:
            evidence=self.on_since if self.mode=='confirm_hysteresis' else t
            self.current=dict(start_available_s=t,first_support_available_s=evidence,
                              confirmation_delay_s=t-evidence,left_censored=evidence==self.block_start_t,
                              scope='scene_level_no_athlete_or_joint_association')
            self.on_since=None;self.off_since=None
        elif previous_active and not self.active:
            # Do not clear the EMA state on an ordinary score transition.
            saved_ema=self.ema
            self.close(t,'score_policy_exit',False);self.ema=saved_ema
        self.last_t=t
        return dict(available_s=t,score=score,filtered_score=filtered,candidate_active=self.active,
                    reset_reason=reset,verified_event=False,notifications=[])

    def finish(self):
        if self.active:self.close(self.last_t,'end_of_observation',True)
        return copy.deepcopy(self.episodes)

    def snapshot(self):
        return copy.deepcopy(dict(schema=7,mode=self.mode,stream_id=self.stream_id,settings=SETTINGS,
               last_t=self.last_t,ema=self.ema,on_since=self.on_since,off_since=self.off_since,
               block_start_t=self.block_start_t,
               active=self.active,current=self.current,episodes=self.episodes))

    @classmethod
    def restore(cls,snapshot,stream_id):
        fields={'schema','mode','stream_id','settings','last_t','ema','on_since','off_since','active','current','episodes','block_start_t'}
        if (not isinstance(snapshot,dict) or set(snapshot)!=fields or snapshot['schema']!=7
                or snapshot['settings']!=SETTINGS or snapshot['stream_id']!=stream_id):
            raise ValueError('Wrong state/configuration/stream')
        result=cls(snapshot['mode'],stream_id)
        for name in ('last_t','ema','on_since','off_since','block_start_t'):
            v=snapshot[name]
            if v is not None and (not finite(v) or v<0):raise ValueError('Invalid saved numeric state')
        if snapshot['ema'] is not None and snapshot['ema']>1:raise ValueError('Invalid saved EMA')
        if type(snapshot['active']) is not bool or snapshot['active']!=(snapshot['current'] is not None):
            raise ValueError('Invalid saved active state')
        if not isinstance(snapshot['episodes'],list):raise ValueError('Invalid episode state')
        for name in ('on_since','off_since','block_start_t'):
            v=snapshot[name]
            if v is not None and (snapshot['last_t'] is None or v>snapshot['last_t']):raise ValueError('Saved support beyond current time')
        for episode in [*snapshot['episodes'],*([snapshot['current']] if snapshot['current'] is not None else [])]:
            base={'start_available_s','first_support_available_s','confirmation_delay_s','left_censored','scope'}
            completed={'end_available_s','end_reason','right_censored','verified_event'}
            expected=base if episode is snapshot['current'] else base|completed
            if (not isinstance(episode,dict) or not finite(episode.get('start_available_s'))
                    or not finite(episode.get('first_support_available_s'))
                    or not 0<=episode['first_support_available_s']<=episode['start_available_s']
                    or snapshot['last_t'] is None or episode['start_available_s']>snapshot['last_t']):
                raise ValueError('Invalid saved episode')
            if (set(episode)!=expected or type(episode['left_censored']) is not bool
                    or episode['scope']!='scene_level_no_athlete_or_joint_association'
                    or not finite(episode['confirmation_delay_s'])
                    or abs(episode['confirmation_delay_s']-(episode['start_available_s']-episode['first_support_available_s']))>1e-9):
                raise ValueError('Saved episode metadata changed')
            if expected!=base and (episode['verified_event'] is not False
                    or type(episode['right_censored']) is not bool
                    or not finite(episode['end_available_s'])
                    or not episode['start_available_s']<=episode['end_available_s']<=snapshot['last_t']
                    or episode['end_reason'] not in ('timestamp_gap','missing_observation','score_policy_exit','end_of_observation')):
                raise ValueError('Completed episode is not a verified event or future interval')
        for name in ('last_t','ema','on_since','off_since','active','current','episodes','block_start_t'):
            setattr(result,name,copy.deepcopy(snapshot[name]))
        return result


def process(rows,mode,stream_id):
    stream=CandidateStream(mode,stream_id)
    timeline=[stream.step(r['available_s'],r['score']) for r in rows]
    return dict(timeline=timeline,episodes=stream.finish(),notifications=[],injury_probability=None,
                event_accuracy=None,scope='unvalidated_scene_level_candidate')


def toggles(timeline):
    return sum(a['candidate_active']!=b['candidate_active'] for a,b in zip(timeline,timeline[1:]))
