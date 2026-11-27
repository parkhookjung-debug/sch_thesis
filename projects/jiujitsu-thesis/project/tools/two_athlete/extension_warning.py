"""Causal projected-knee extension review cues, NOT injury/hyperextension diagnosis."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class WarningConfig:
    review_angle_deg: float = 170.
    release_angle_deg: float = 165.
    horizon_s: float = .25
    min_extension_speed_deg_s: float = 20.
    history_s: float = .35
    max_gap_s: float = .25
    max_age_s: float = .25
    dwell_s: float = .10
    predictive: bool = True

    def __post_init__(self):
        values = [v for v in vars(self).values() if not isinstance(v, bool)]
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Nonfinite configuration')
        if not 0 < self.release_angle_deg < self.review_angle_deg <= 180:
            raise ValueError('Invalid angle thresholds')
        if any(getattr(self, k) <= 0 for k in ('horizon_s', 'history_s', 'max_gap_s', 'max_age_s')):
            raise ValueError('Time windows must be positive')
        if self.dwell_s < 0 or self.min_extension_speed_deg_s < 0:
            raise ValueError('Invalid dwell/speed')


def projected_knee_angle(xy, scores, side, width, height, score_threshold=.3):
    """Unsigned image-plane angle: 180 means projected straight, not hyperextension."""
    if side not in ('left', 'right'):
        raise ValueError('Unknown anatomical side')
    xy, scores = np.asarray(xy, float), np.asarray(scores, float)
    if xy.shape != (17, 2) or scores.shape != (17,) or width <= 0 or height <= 0:
        raise ValueError('Invalid COCO17 image contract')
    indices = [11, 13, 15] if side == 'left' else [12, 14, 16]
    p, s = xy[indices], scores[indices]
    if not np.isfinite(p).all() or not np.isfinite(s).all() or (s < score_threshold).any():
        return None
    if (p < 0).any() or (p[:, 0] >= width).any() or (p[:, 1] >= height).any():
        return None
    a, b = p[0]-p[1], p[2]-p[1]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if min(na, nb) < 4.:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b)/(na*nb), -1., 1.))))


class ExtensionWarning:
    def __init__(self, config=None):
        self.config = config or WarningConfig()
        self.history = deque()
        self.key = None
        self.last_time = None
        self.pending_since = None
        self.active = False

    def clear(self):
        self.history.clear()
        self.pending_since = None
        self.active = False

    def step(self, *, time_s, angle_deg, key, eligible, frame_age_s=0., reasons=()):
        if not math.isfinite(time_s) or (self.last_time is not None and time_s <= self.last_time):
            raise ValueError('Strictly increasing source timestamps required')
        if not math.isfinite(frame_age_s) or frame_age_s < 0:
            raise ValueError('Invalid frame age')
        cfg = self.config
        reset = key != self.key or (self.last_time is not None and time_s-self.last_time > cfg.max_gap_s)
        if reset:
            self.clear()
        self.key, self.last_time = key, time_s
        out = dict(state='unknown', angle_deg=None, angular_speed_deg_s=None, forecast_deg=None,
                   event=False, source_time_s=time_s, emitted_time_s=time_s+frame_age_s,
                   frame_age_s=frame_age_s, reset=reset, reasons=list(reasons),
                   clinical_threshold_validated=False, injury_probability=None,
                   hyperextension_determined=False)
        if frame_age_s > cfg.max_age_s:
            out['reasons'].append('stale_frame')
            self.clear()
            return out
        if not eligible or key is None or angle_deg is None or not math.isfinite(angle_deg) or not 0 <= angle_deg <= 180:
            out['reasons'].append('unusable_observation')
            self.clear()
            return out
        self.history.append((time_s, angle_deg))
        while self.history and time_s-self.history[0][0] > cfg.history_s+1e-9:
            self.history.popleft()
        speed = None
        if len(self.history) >= 3:
            t, a = np.asarray(self.history).T
            t = t-t.mean()
            speed = float(np.dot(t, a-a.mean())/np.dot(t, t))
        forecast = None if speed is None else min(180., max(0., angle_deg+cfg.horizon_s*speed))
        near = angle_deg >= cfg.review_angle_deg
        approaching = (cfg.predictive and speed is not None and speed >= cfg.min_extension_speed_deg_s
                       and angle_deg >= cfg.release_angle_deg and forecast >= cfg.review_angle_deg)
        out.update(angle_deg=angle_deg, angular_speed_deg_s=speed, forecast_deg=forecast)
        if near or approaching:
            if self.pending_since is None:
                self.pending_since = time_s
            if time_s-self.pending_since+1e-9 >= cfg.dwell_s:
                out['event'] = not self.active
                self.active = True
        else:
            self.pending_since = None
            if angle_deg < cfg.release_angle_deg:
                self.active = False
        out['state'] = 'extension_review_cue' if self.active else ('pending' if self.pending_since is not None else 'observed_no_cue')
        return out


def latest_frame_schedule(arrivals_s, durations_s):
    """Deterministic single-worker replay with a one-slot latest-frame buffer."""
    arrivals, durations = np.asarray(arrivals_s, float), np.asarray(durations_s, float)
    if arrivals.ndim != 1 or arrivals.shape != durations.shape or not np.isfinite(arrivals).all() or not np.isfinite(durations).all():
        raise ValueError('Invalid schedule arrays')
    if (np.diff(arrivals) <= 0).any() or (durations < 0).any():
        raise ValueError('Nonmonotone arrivals/negative processing time')
    rows, next_index, worker_free = [], 0, float(arrivals[0]) if len(arrivals) else 0.
    while next_index < len(arrivals):
        start = max(worker_free, float(arrivals[next_index]))
        index = max(next_index, int(np.searchsorted(arrivals, start, side='right'))-1)
        end = start+float(durations[index])
        rows.append(dict(index=index, start_s=start, end_s=end, age_s=end-float(arrivals[index]),
                         dropped_before=index-next_index))
        worker_free, next_index = end, index+1
    return rows


def event_metrics(alerts_s, events_s, duration_s, fully_annotated, prewindow_s=1., latewindow_s=.5):
    """Match alerts to reference concern onsets; late detections are NOT early successes."""
    if fully_annotated is not True:
        return dict(status='unavailable_without_complete_independent_reference', event_recall=None,
                    early_event_recall=None, false_alerts_per_min=None, lead_times_s=None)
    a, e = sorted(map(float, alerts_s)), sorted(map(float, events_s))
    if (not all(math.isfinite(x) for x in (duration_s, prewindow_s, latewindow_s))
            or duration_s <= 0 or prewindow_s <= 0 or latewindow_s < 0):
        raise ValueError('Invalid evaluation interval')
    if any(not math.isfinite(x) or not 0 <= x <= duration_s for x in a+e):
        raise ValueError('Out-of-range times')
    # Avoid ambiguous overlapping event windows; expert episodes must be consolidated first.
    if any(y-x <= prewindow_s+latewindow_s for x, y in zip(e, e[1:])):
        raise ValueError('Overlapping reference windows')
    used, leads = set(), []
    for onset in e:
        choices = [i for i, alert in enumerate(a) if i not in used and onset-prewindow_s <= alert <= onset+latewindow_s]
        if choices:
            i = choices[0]
            used.add(i)
            leads.append(onset-a[i])
    return dict(status='evaluated', event_count=len(e), matched_events=len(leads),
                event_recall=len(leads)/len(e) if e else None,
                early_event_recall=sum(x > 0 for x in leads)/len(e) if e else None,
                false_alerts_per_min=(len(a)-len(used))/(duration_s/60),
                lead_times_s=leads, missed_events=len(e)-len(leads))
