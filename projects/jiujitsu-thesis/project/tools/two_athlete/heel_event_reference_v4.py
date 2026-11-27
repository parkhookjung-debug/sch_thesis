"""Human clip reference validation; unknowns and QA never become event ground truth."""
import math

GRIP = ('heel_grip_visible', 'other_foot_control', 'no_grip_visible', 'unassessable')
TAP = ('visual_tap', 'no_visual_tap', 'unassessable')
PROFILE_FIELDS = {'schema', 'packet_id', 'reviewer_slot', 'reviewer_name', 'expert_confirmed',
                  'independent_review_confirmed', 'prediction_exposure', 'annotation_source',
                  'qa_fixture', 'submitted', 'clips'}
ROW_FIELDS = {'grip_label', 'heel_evidence', 'leg_evidence', 'grip_interval', 'tap_label', 'tap_times', 'notes'}


def blank(packet, slot, qa=False):
    if slot not in ('1', '2'):
        raise ValueError('Known reviewer slot required')
    return dict(schema=4, packet_id=packet['packet_id'], reviewer_slot=slot, reviewer_name='',
                expert_confirmed=False, independent_review_confirmed=False, prediction_exposure='unreviewed',
                annotation_source='human_self_reported', qa_fixture=qa, submitted=False,
                clips={c['id']: dict(grip_label=None, heel_evidence=False, leg_evidence=False,
                       grip_interval=None, tap_label=None, tap_times=[], notes='') for c in packet['clips']})


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate(review, packet, slot, allow_qa=False):
    expected = blank(packet, slot)
    if not isinstance(review, dict) or set(review) != PROFILE_FIELDS:
        raise ValueError('Unexpected review fields')
    for field in ('schema', 'packet_id', 'reviewer_slot', 'annotation_source'):
        if type(review[field]) != type(expected[field]) or review[field] != expected[field]:
            raise ValueError('Review provenance changed')
    for field in ('expert_confirmed', 'independent_review_confirmed', 'qa_fixture', 'submitted'):
        if type(review[field]) is not bool:
            raise ValueError('Boolean confirmations required')
    if review['qa_fixture'] and not allow_qa:
        raise ValueError('Scripted QA answers are not human reference data')
    if not isinstance(review['reviewer_name'], str) or len(review['reviewer_name']) > 100:
        raise ValueError('Invalid reviewer name')
    if review['prediction_exposure'] not in ('unreviewed', 'no', 'yes', 'uncertain'):
        raise ValueError('Invalid prediction exposure')
    if not isinstance(review['clips'], dict) or set(review['clips']) != set(expected['clips']):
        raise ValueError('Review must identify exactly the packet cases')
    complete = 0
    for clip in packet['clips']:
        row = review['clips'][clip['id']]
        if not isinstance(row, dict) or set(row) != ROW_FIELDS:
            raise ValueError('Unexpected case fields')
        if row['grip_label'] not in (*GRIP, None) or row['tap_label'] not in (*TAP, None):
            raise ValueError('Unknown event label')
        if type(row['heel_evidence']) is not bool or type(row['leg_evidence']) is not bool:
            raise ValueError('Boolean visible evidence required')
        if not isinstance(row['notes'], str) or len(row['notes']) > 1000:
            raise ValueError('Invalid case note')
        if row['grip_label'] == 'heel_grip_visible':
            if not row['heel_evidence'] or not row['leg_evidence']:
                raise ValueError('Visible heel grip requires heel and leg-control evidence')
        elif row['heel_evidence'] or row['leg_evidence'] or row['grip_interval'] is not None:
            raise ValueError('Nonpositive grip cannot carry a positive grip interval/evidence')
        interval = row['grip_interval']
        if interval is not None:
            if (not isinstance(interval, dict) or set(interval) != {'start_s','end_s','onset_censored','offset_censored'}
                    or not number(interval['start_s']) or not number(interval['end_s'])
                    or not 0 <= interval['start_s'] < interval['end_s'] <= clip['duration_s']
                    or type(interval['onset_censored']) is not bool or type(interval['offset_censored']) is not bool):
                raise ValueError('Invalid optional grip interval')
        if not isinstance(row['tap_times'], list) or len(row['tap_times']) > 10:
            raise ValueError('Invalid optional tap times')
        if any(not number(t) or not 0 <= t <= clip['duration_s'] for t in row['tap_times']):
            raise ValueError('Tap time beyond clip')
        if row['tap_times'] and row['tap_label'] != 'visual_tap':
            raise ValueError('Tap times require a visible tap label')
        if row['grip_label'] is not None and row['tap_label'] is not None:
            complete += 1
    if review['submitted'] and (complete != len(packet['clips']) or not review['reviewer_name'].strip()
                               or not review['expert_confirmed'] or not review['independent_review_confirmed']
                               or review['prediction_exposure'] == 'unreviewed'):
        raise ValueError('Submission requires all case labels and reviewer declarations')
    return dict(completed_cases=complete, total_cases=len(packet['clips']),
                submitted=review['submitted'], ground_truth_approved=False,
                credentials_independently_verified=False)


def agreement(packet, first, second):
    for slot, review in (('1', first), ('2', second)):
        validate(review, packet, slot)
    result = dict(status='awaiting_two_human_reviews', consensus=[], disagreements=[],
                  independent_ground_truth=False, credentials_independently_verified=False,
                  temporal_event_accuracy=None, injury_probability=None)
    if not first['submitted'] or not second['submitted']:
        return result
    if first['reviewer_name'].strip().casefold() == second['reviewer_name'].strip().casefold():
        result['status'] = 'distinct_reviewers_required'
        return result
    if any(r['prediction_exposure'] != 'no' for r in (first, second)):
        result['status'] = 'prediction_exposed_not_blind_reference'
        return result
    for clip in packet['clips']:
        ident = clip['id']
        left, right = first['clips'][ident], second['clips'][ident]
        for event, field in (('grip', 'grip_label'), ('tap', 'tap_label')):
            if left[field] != right[field]:
                result['disagreements'].append(dict(case=ident, event=event))
            else:
                result['consensus'].append(dict(case=ident, event=event, label=left[field],
                    assessable=left[field] != 'unassessable', temporal_boundary_approved=False))
    result['status'] = 'provisional_clip_reference_not_adjudicated'
    result['agreed_assessable_grip_cases'] = sum(r['event'] == 'grip' and r['assessable'] for r in result['consensus'])
    return result


def descriptive_comparison(reference, predictions):
    if reference['status'] != 'provisional_clip_reference_not_adjudicated':
        return dict(status='reference_pending', metrics=None, independent_accuracy=None)
    rows = [r for r in reference['consensus'] if r['event'] == 'grip' and r['assessable']]
    truth = {r['case']: r['label'] == 'heel_grip_visible' for r in rows}
    if not truth or len(set(truth.values())) < 2:
        return dict(status='both_consensus_classes_required', metrics=None, independent_accuracy=None)
    models = {}
    for arm, scores in predictions.items():
        if not set(truth) <= set(scores):
            raise ValueError('Missing frozen candidate scores')
        tp = fp = tn = fn = 0
        for key, positive in truth.items():
            score = scores[key]
            if not number(score) or not 0 <= score <= 1:
                raise ValueError('Finite frozen scores required')
            predicted = score >= .5
            tp += int(predicted and positive)
            fp += int(predicted and not positive)
            tn += int(not predicted and not positive)
            fn += int(not predicted and positive)
        models[arm] = dict(tp=tp, fp=fp, tn=tn, fn=fn, threshold=.5,
                          precision=tp/(tp+fp) if tp+fp else None,
                          recall=tp/(tp+fn) if tp+fn else None,
                          f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
    return dict(status='descriptive_development_comparison_not_independent_accuracy',
                metrics=models, agreed_assessable_cases=len(truth), independent_accuracy=None,
                operating_alerts_allowed=False, temporal_metrics=None)
