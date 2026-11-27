"""Existing weak-model scores vs fixed temporal smoothing, without retraining."""
import argparse
from pathlib import Path
import numpy as np

from heel_comparison_core_v30 import prediction_intervals, aggregate_clips
from heel_comparison_v30 import ANSWERS
from heel_interval_v26 import validate, reference_export
from heel_interval_metrics_v26 import measure
from heel_setup_geometry_probe_v1 import read, sha, write

SCORE_PATH = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/heel_event_reference_v4/private_predictions/coarse_uniform_windows.json')
PROTOCOL = dict(schema='heel-inference-ablation-v30', threshold=.5, smoothing_radius=1,
    scope='fixed weak-model postprocessing ablation, NOT single-frame vs temporal-classifier training',
    prediction_clock='adopted actual center-frame PTS', future_context=True,
    probability_calibrated=False, independent_test=False, training_steps=0)


def transform_scores(units, scores, radius):
    by_key = {s['key']: s for s in scores}
    if len(by_key) != len(scores) or set(by_key) != {u['key'] for u in units} or radius not in (0, 1):
        raise ValueError('Exact unique score/window mapping required')
    result = np.empty(len(units), np.float64)
    for clip in sorted({u['clip'] for u in units}):
        indices = sorted([i for i, u in enumerate(units) if u['clip'] == clip], key=lambda i: units[i]['reference_time_s'])
        values = []
        for i in indices:
            score = by_key[units[i]['key']]
            value = score['weak_grip_score']
            if score['case'] != clip or type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid existing weak-model score')
            values.append(value)
        for position, i in enumerate(indices):
            result[i] = np.mean(values[max(0, position-radius):position+radius+1])
    return result


def compare(prepared, output):
    seal = read(prepared / 'input_seal.json')
    if any(sha(prepared / n) != h for n, h in seal['files'].items()):
        raise ValueError('Prepared comparison inputs changed')
    packet = read(prepared / 'packet.json'); units = read(prepared / 'units.json'); scores = read(SCORE_PATH)
    packet_hash = sha(prepared / 'packet.json'); units_hash = sha(prepared / 'units.json'); score_hash = sha(SCORE_PATH)
    methods = []
    for arm, radius in (('weak_raw', 0), ('weak_temporal_mean3', 1)):
        values = transform_scores(units, scores, radius); predictions = np.where(values >= .5, 1, 2)
        clips = []
        for clip in packet['clips']:
            chosen = [i for i, u in enumerate(units) if u['clip'] == clip['id']]
            intervals = prediction_intervals([units[i] for i in chosen], predictions[chosen].tolist(), clip['duration_s'])
            positives = [r for r in intervals if r['label'] == 'heel_control_visible']
            clips.append(dict(id=clip['id'], duration_s=clip['duration_s'], predictions=intervals,
                predicted_control_intervals=len(positives), predicted_control_s=sum(r['end_s']-r['start_s'] for r in positives)))
        methods.append(dict(arm=arm, radius=radius, positive_windows=int((predictions == 1).sum()), clips=clips))
    output.mkdir(parents=True, exist_ok=True)
    preview = dict(schema='heel-inference-preview-v30', protocol=PROTOCOL, methods=methods,
        packet_sha256=packet_hash, units_sha256=units_hash, score_sha256=score_hash,
        code_sha256=sha(Path(__file__)), core_sha256=sha(Path(__file__).with_name('heel_comparison_core_v30.py')),
        new_model_calls=0, training_steps=0, metric_accuracy=None, clinical_results=None,
        predicted_coverage_is_not_accuracy=True)
    write(output / 'preview.json', preview)
    head = ANSWERS / 'reviewer_1/head.json'; before = sha(head); revision = read(head)['revision']
    if not isinstance(revision, str) or len(revision) != 64 or any(x not in '0123456789abcdef' for x in revision):
        raise ValueError('Invalid human revision')
    path = ANSWERS / 'reviewer_1/revisions' / (revision + '.json')
    access = read(ANSWERS / 'access.json')
    if sha(path) != revision or access['qa'] is not False or access['packet_id'] != packet['packet_id']:
        raise ValueError('Real human store required')
    review = read(path)['review']; status = validate(review, packet, '1', False)
    if sha(head) != before or sha(SCORE_PATH) != score_hash:
        raise ValueError('Human review or scores changed during snapshot; retry')
    result = dict(schema='heel-inference-evaluation-v30', revision=revision, review_status=status,
        annotation_source='single_reviewer_model_assisted_development', independent_test=False,
        preview_sha256=sha(output / 'preview.json'), actual_performance=None,
        training_steps=0, clinical_results=None)
    if review['submitted']:
        references = {r['id']: r for r in reference_export(packet, review)['rows']}; outcomes = []
        for method in methods:
            evaluated = []
            for clip in method['clips']:
                ref = references[clip['id']]
                if ref['scene'] != 'two_target_athletes':
                    continue
                evaluated.append(dict(clip=clip['id'], duration_s=clip['duration_s'],
                    metrics=measure(ref['segments'], clip['predictions'], clip['duration_s'], .5)))
            outcomes.append(dict(arm=method['arm'], aggregate=aggregate_clips(evaluated), clips=evaluated))
        result['actual_performance'] = outcomes
        result['status'] = 'development_only_not_independent_paper_result'
    else:
        result['status'] = 'waiting_for_submitted_human_reference'
    folder = output / 'human_evaluation' / revision; folder.mkdir(parents=True, exist_ok=True)
    write(folder / 'evaluation.json', result)
    write(folder / 'human_snapshot.json', dict(packet=packet, review=review))
    print(dict(status=result['status'], methods=[dict(arm=m['arm'], positive_windows=m['positive_windows'],
        candidate_intervals=sum(c['predicted_control_intervals'] for c in m['clips'])) for m in methods],
        candidate_counts_are_not_accuracy=True, human_confirmed_segments=sum(n for k,n in status['counts'].items() if k!='unreviewed')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args(); compare(a.prepared, a.output)
