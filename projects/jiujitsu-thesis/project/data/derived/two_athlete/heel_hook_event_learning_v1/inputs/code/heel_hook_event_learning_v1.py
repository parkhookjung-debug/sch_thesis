"""Partial event targets, split checks and evaluation gates; no generated GT."""
import numpy as np

EVENTS = ('heel_hook_entry', 'heel_hook_grip_visible', 'visual_tap', 'release_or_stoppage')


def targets(times, duration, intervals):
    times = np.asarray(times, float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not np.isfinite(duration) or duration <= 0:
        raise ValueError('Finite increasing event timeline required')
    if np.any(times < 0) or np.any(times >= duration):
        raise ValueError('Target timestamps outside clip')
    values = np.zeros((len(times), 4), np.float32)
    mask = np.zeros((len(times), 4), bool)
    claimed = np.zeros((len(times), 4), bool)
    records = []
    for record in intervals:
        if record.get('event') not in EVENTS or record.get('state') not in ('positive', 'negative', 'unknown'):
            raise ValueError('Explicit event/state required; setup labels are not grip labels')
        start, end = record['start_s'], record['end_s']
        if not np.isfinite([start, end]).all() or not 0 <= start < end <= duration:
            raise ValueError('Invalid interval bounds')
        event = EVENTS.index(record['event'])
        for old in records:
            if old['event'] == record['event'] and min(end, old['end_s']) > max(start, old['start_s']):
                raise ValueError('Overlapping contradictory/duplicate annotations')
        records.append(record)
        selected = (times >= start) & (times < end)
        if record['state'] != 'unknown':
            if record.get('label_origin') != 'human_event_verified' or record.get('adjudicated') is not True:
                raise ValueError('Provisional setup/pseudo targets cannot become independent event labels')
            values[selected, event] = record['state'] == 'positive'
            mask[selected, event] = True
        claimed[selected, event] = True
    missed = [r for r in records if r['state'] == 'positive' and not np.any((times >= r['start_s']) & (times < r['end_s']))]
    return dict(values=values, mask=mask, unsampled_positive_events=missed,
                target_definition='event state at window center; not window-overlap presence',
                unannotated_is_negative=False)


def counts(values, mask):
    values, mask = np.asarray(values), np.asarray(mask)
    if values.ndim != 2 or values.shape[1] != 4 or values.shape != mask.shape or mask.dtype != bool:
        raise ValueError('Four masked targets required')
    if not np.isfinite(values).all() or np.any(~np.isin(values, (0, 1))):
        raise ValueError('Binary placeholders/observed targets required')
    return {event: dict(positive=int(np.count_nonzero(mask[:, i] & (values[:, i] == 1))),
                        negative=int(np.count_nonzero(mask[:, i] & (values[:, i] == 0))),
                        unknown=int(np.count_nonzero(~mask[:, i]))) for i, event in enumerate(EVENTS)}


def validate_split(rows):
    owners = {}
    for row in rows:
        split = row.get('split')
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Explicit train/validation/test assignment required')
        groups = row.get('connected_groups')
        if not isinstance(groups, list) or not groups or any(not isinstance(g, str) or not g for g in groups):
            raise ValueError('Bout/source/athlete/repost connected group metadata required')
        for group in groups:
            if group in owners and owners[group] != split:
                raise ValueError('Connected source/athlete/repost leakage')
            owners[group] = split
        if split == 'test' and row.get('development_used') is not False:
            raise ValueError('Previously developed video cannot be a new held-out test')
    return owners


def blockers(rows, class_counts, by_split=None):
    reasons = []
    if not rows or not {'train', 'validation'} <= {r.get('split') for r in rows}:
        reasons.append('independent_train_validation_assignment_missing')
    else:
        try:
            validate_split(rows)
        except ValueError as error:
            reasons.append(str(error))
    for row in rows:
        if row.get('training_permission_verified') is not True or not row.get('usage_reference'):
            reasons.append('training_usage_unverified:' + row['clip'])
        if row.get('event_reference_approved') is not True:
            reasons.append('event_reference_not_approved:' + row['clip'])
    supported = [e for e in EVENTS if class_counts[e]['positive'] and class_counts[e]['negative']]
    if not supported:
        reasons.append('no_event_with_verified_positive_and_negative_supervision')
    if by_split is None or not any(all(by_split.get(split, {}).get(event, {}).get(state, 0) > 0
                                      for split in ('train', 'validation') for state in ('positive', 'negative'))
                                   for event in supported):
        reasons.append('positive_and_negative_support_in_both_train_and_validation_missing')
    return dict(ready=not reasons, blockers=reasons, potentially_supported_events=supported,
                clinical_warning=False)


def interval_iou(a, b):
    for interval in (a, b):
        if len(interval) != 2 or not np.isfinite(interval).all() or interval[0] >= interval[1]:
            raise ValueError('Nonempty finite intervals required')
    intersection = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    return intersection / (max(a[1], b[1]) - min(a[0], b[0]))


def event_metrics(predictions, references, observed_minutes, threshold=.5):
    # This numeric kernel is exercised by procedural fixtures, not by current BJJ GT.
    from scipy.optimize import linear_sum_assignment
    if not np.isfinite(threshold) or not 0 < threshold <= 1 or not np.isfinite(observed_minutes) or observed_minutes <= 0:
        raise ValueError('Explicit positive observed duration / tIoU threshold required')
    if references is None:
        return dict(status='not_evaluable_without_reference', precision=None, recall=None, f1=None,
                    false_events_per_observed_minute=None)
    for row in [*predictions, *references]:
        if row['event'] not in EVENTS:
            raise ValueError('Unsupported event label')
        interval_iou((row['start_s'], row['end_s']), (row['start_s'], row['end_s']))
    tp = 0
    for event in EVENTS:
        predicted = [p for p in predictions if p['event'] == event]
        expected = [r for r in references if r['event'] == event]
        if not predicted or not expected:
            continue
        iou = np.array([[interval_iou((p['start_s'], p['end_s']), (r['start_s'], r['end_s']))
                         for r in expected] for p in predicted])
        cost = np.where(iou >= threshold, -(1 + iou / (min(iou.shape) + 1)), 0.)
        pi, ri = linear_sum_assignment(cost)
        tp += int(np.count_nonzero(iou[pi, ri] >= threshold))
    if any(p['event'] not in EVENTS for p in [*predictions, *references]):
        raise ValueError('Unsupported event label')
    fp, fn = len(predictions) - tp, len(references) - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    boundary = None
    return dict(status='numeric_matching_kernel_only', tp=tp, fp=fp, fn=fn,
                precision=precision, recall=recall, f1=f1,
                false_events_per_observed_minute=fp / observed_minutes,
                boundary_error=boundary, reference_count=len(references))


def safe_notifications(probabilities, calibrated=False, event_model_trained=False):
    array = np.asarray(probabilities)
    if array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError('Four finite probability channels required')
    if not calibrated or not event_model_trained:
        return dict(status='abstain_untrained_or_uncalibrated', notifications=[], injury_probability=None)
    raise ValueError('No clinically validated deployment/notification policy exists in this baseline')
